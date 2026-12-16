"""Fine-tunes pretrained GPT-2 on Tiny Shakespeare; DDP under torchrun."""

import pathlib

import common
import torch
import transformers

p = common.parser(batch=4)
p.add_argument("--seq", type=int, default=128)
args = p.parse_args()
rank, world, device = common.ddp()

torch.manual_seed(0)
data = pathlib.Path(args.data)
tokenizer = transformers.GPT2TokenizerFast.from_pretrained(data / "gpt2")
ids = torch.tensor(tokenizer((data / "shakespeare.txt").read_text()[:600_000]).input_ids)
model = transformers.GPT2LMHeadModel.from_pretrained(data / "gpt2").to(device)
model.train()
if world > 1:
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        find_unused_parameters=False,
    )
opt = torch.optim.AdamW(model.parameters(), lr=5e-5)


def one_step(i):
    starts = [((i * world + rank) * args.batch + j) * args.seq for j in range(args.batch)]
    x = torch.stack([ids[s : s + args.seq] for s in starts]).to(device)
    opt.zero_grad()
    model(input_ids=x, labels=x, use_cache=False).loss.backward()
    opt.step()


common.run_steps(args, one_step)
common.finish(args)
