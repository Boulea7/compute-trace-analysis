"""Two-rank pipeline: rank 0 computes and sends, rank 1 receives and computes.

Each step sends one float32 tensor of --mib MiB from rank 0 to rank 1 with
dist.send and dist.recv (tag 7), so a trace's point-to-point bytes can be
checked. Uses NCCL on GPUs, else gloo. The j/p2p reference traces came from

  torchrun --standalone --nproc_per_node 2 --no-python \
    bash rank.sh chakra <out> p2p.py --steps 4 --mib 16
"""

import argparse
import os

import torch
from torch import distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--mib", type=int, default=16)
    args = parser.parse_args()
    if args.mib <= 0 or args.mib % 4:
        parser.error("--mib must be a positive multiple of 4")
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank()
    if cuda:
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    numel = args.mib * 1024 * 1024 // 4
    weight = torch.randn(1024, 1024, device=device)
    buf = torch.empty(numel, device=device)
    for _ in range(args.steps):
        if rank == 0:
            x = torch.randn(1024, 1024, device=device)
            for _ in range(20):
                x = torch.tanh(x @ weight)
            buf.copy_(x.flatten().repeat(numel // x.numel()))
            dist.send(buf, dst=1, tag=7)
        else:
            dist.recv(buf, src=0, tag=7)
            x = buf[: 1024 * 1024].view(1024, 1024)
            for _ in range(20):
                x = torch.tanh(x @ weight)
        if cuda:
            torch.cuda.synchronize()
    dist.barrier()
    total = args.steps * args.mib * 1024 * 1024
    print(f"rank {rank}: {args.steps} x {args.mib} MiB = {total} bytes")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
