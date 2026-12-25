"""Trains a small character-level transformer on Tiny Shakespeare in JAX.

With --mesh the compiler adds collectives over part of the devices: the layers
reduce over TP and the gradients over DP.
"""

import contextlib
import pathlib
import sys

import common
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

p = common.parser(batch=32)
p.add_argument("--dim", type=int, default=256)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--mesh", help="split the batch and the MLPs over DPxTP devices, as in 2x2")
args = p.parse_args()
SEQ, HEADS = 128, 4

text = (pathlib.Path(args.data) / "shakespeare.txt").read_bytes()
data = np.frombuffer(text, dtype=np.uint8).astype(np.int32)
print(jax.devices(), flush=True)


def init(key):
    d = args.dim
    keys = iter(jax.random.split(key, 8 * args.layers + 4))
    w = lambda a, b: jax.random.normal(next(keys), (a, b)) * 0.02
    blocks = [
        {"qkv": w(d, 3 * d), "out": w(d, d), "up": w(d, 4 * d), "down": w(4 * d, d),
         "s1": jnp.ones(d), "s2": jnp.ones(d)}
        for _ in range(args.layers)
    ]
    return {"tok": w(256, d), "pos": w(SEQ, d), "blocks": blocks}


def norm(x, scale):
    x = x - x.mean(-1, keepdims=True)
    return x * scale / jnp.sqrt((x**2).mean(-1, keepdims=True) + 1e-5)


def forward(params, ids):
    b, t = ids.shape
    x = params["tok"][ids] + params["pos"][:t]
    mask = jnp.tril(jnp.ones((t, t), bool))
    for blk in params["blocks"]:
        q, k, v = jnp.split(norm(x, blk["s1"]) @ blk["qkv"], 3, -1)
        q, k, v = (a.reshape(b, t, HEADS, -1).transpose(0, 2, 1, 3) for a in (q, k, v))
        att = q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(q.shape[-1])
        att = jax.nn.softmax(jnp.where(mask, att, -1e9), -1)
        x = x + (att @ v).transpose(0, 2, 1, 3).reshape(b, t, -1) @ blk["out"]
        x = x + jax.nn.gelu(norm(x, blk["s2"]) @ blk["up"]) @ blk["down"]
    return x @ params["tok"].T


@jax.jit
def train(params, x, y):
    def loss_fn(p):
        logp = jax.nn.log_softmax(forward(p, x))
        return -jnp.take_along_axis(logp, y[..., None], -1).mean()

    loss, grads = jax.value_and_grad(loss_fn)(params)
    return jax.tree.map(lambda p, g: p - 0.05 * g, params, grads), loss


def place(value, *spec):
    if not args.mesh:
        return jnp.asarray(value)
    dp, tp = map(int, args.mesh.split("x"))
    devices = np.array(jax.devices()[: dp * tp]).reshape(dp, tp)
    mesh = Mesh(devices, ("dp", "tp"))
    return jax.device_put(value, NamedSharding(mesh, PartitionSpec(*spec)))


params = jax.tree.map(place, init(jax.random.PRNGKey(0)))
for blk in params["blocks"]:
    blk["up"], blk["down"] = place(blk["up"], None, "tp"), place(blk["down"], "tp")
rng = np.random.default_rng(0)


def one_step(i):
    global params
    starts = rng.integers(0, len(data) - SEQ - 1, args.batch)
    x = place(np.stack([data[s : s + SEQ] for s in starts]), "dp")
    y = place(np.stack([data[s + 1 : s + SEQ + 1] for s in starts]), "dp")
    params, loss = train(params, x, y)
    loss.block_until_ready()


def mark(i, on):
    return jax.profiler.StepTraceAnnotation("step", step_num=i) if on else contextlib.nullcontext()


common.run_steps(args, one_step, mark=mark)
if args.fail is not None:
    sys.exit(args.fail)
