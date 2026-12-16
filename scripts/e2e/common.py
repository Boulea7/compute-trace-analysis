"""Shared helpers for the profiled workloads: steps, DDP and the SDK mode."""

import argparse
import contextlib
import json
import os
import sys
import time


def parser(**defaults):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=defaults.get("steps", 6))
    p.add_argument("--batch", type=int, default=defaults.get("batch", 16))
    p.add_argument("--mark-steps", action="store_true", help="emit step ranges")
    p.add_argument("--sdk", help="profile from inside with cta.profile(<name>)")
    p.add_argument("--out", help="bundle directory for --sdk")
    p.add_argument("--fail", type=int, help="exit with this code after training")
    p.add_argument("--data", default=os.environ.get("E2E_DATA", "/tmp/e2e-data"))
    return p


def ddp():
    """Returns (rank, world, device); joins the process group under torchrun."""
    import torch

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{local}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        torch.distributed.init_process_group("nccl" if cuda else "gloo")
    return rank, world, device


@contextlib.contextmanager
def marked(step, mark):
    """Names one training step the way Kineto and nsys users do."""
    if not mark:
        yield
        return
    import torch

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.nvtx.range_push(f"step_{step}")
    with torch.profiler.record_function(f"ProfilerStep#{step}"):
        yield
    if cuda:
        torch.cuda.nvtx.range_pop()


def run_steps(args, one_step, mark=None):
    """Runs ``one_step(i)`` ``args.steps`` times, under the SDK if asked."""
    mark = marked if mark is None else mark
    t0 = time.time()
    if args.sdk:
        import cta

        options = json.loads(os.environ.get("E2E_SDK_OPTS", "{}"))
        with cta.profile(args.sdk, out_dir=args.out, keep_raw=True, options=options) as prof:
            for i in range(args.steps):
                with prof.step(i):
                    one_step(i)
    else:
        for i in range(args.steps):
            with mark(i, args.mark_steps):
                one_step(i)
    print(f"trained {args.steps} steps in {time.time() - t0:.1f}s", flush=True)


def finish(args):
    import torch

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    if args.fail is not None:
        sys.exit(args.fail)
