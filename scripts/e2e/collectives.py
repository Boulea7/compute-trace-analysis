"""Calls PyTorch's coalesced, all-to-all and gather collectives with known sizes.

Each step makes one call of each kind with float32 tensors of the sizes below,
so a trace's byte counts can be checked. Needs PyTorch 2.14 or later on GPUs.
On 2.14 and 2.15, TORCH_DIST_USE_NCCL2=0 or 1 picks the legacy or nccl2 group.
The h/ reference traces came from

  torchrun --standalone --nproc_per_node 4 --no-python \
    bash rank.sh kineto <out> collectives.py --mark-steps
"""

import common
import torch
from torch import distributed as dist

AG_INPUTS = (1000, 3000)
RS_OUTPUTS = (500, 1500)
A2A_ELEMS = 4096
A2AV_UNIT = 100
GATHER_ELEMS = 2048

p = common.parser(steps=3)
args = p.parse_args()
rank, world, device = common.ddp()
pg = dist.distributed_c10d._get_default_group()
backend = type(pg._get_backend(device)).__name__
print(f"torch {torch.__version__} backend {backend} world {world}", flush=True)


def full(n, value=1.0):
    return torch.full((n,), float(value), device=device)


def one_step(i):
    with dist._coalescing_manager(device=device):
        for n in AG_INPUTS:
            dist.all_gather_single(full(n * world), full(n, rank))
    with dist._coalescing_manager(device=device):
        for n in RS_OUTPUTS:
            dist.reduce_scatter_single(full(n), full(n * world, rank))
    dist.all_to_all_single(full(A2A_ELEMS), full(A2A_ELEMS, rank))
    splits = [(rank + j + 1) * A2AV_UNIT for j in range(world)]
    dist.all_to_all_single(
        full(sum(splits)), full(sum(splits), rank), splits, splits
    )
    out = full(GATHER_ELEMS * world) if rank == 0 else None
    dist.gather_single(full(GATHER_ELEMS, rank), out, dst=0)
    torch.cuda.synchronize(device)


common.run_steps(args, one_step)
common.finish(args)
