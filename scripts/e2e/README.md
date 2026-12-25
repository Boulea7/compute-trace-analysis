# End-to-end checks

These scripts run `cta profile` on real training and inference jobs, then check that each bundle analyzes to the same numbers as the raw trace it came from. The unit tests use synthetic traces, so run these after changing a profiler or an adapter.

Start with `run.sh`. On a machine with an NVIDIA GPU it runs `gpu.sh` in `<workdir>/gpu`, then `cpu.sh` in `<workdir>/cpu` with its workloads on the GPU. Without one it falls back to `cpu.sh` alone, and `gpu.sh` on its own prints a `SKIP` line and exits. Both suites share `<workdir>/data`.

```bash
scripts/e2e/run.sh /tmp/e2e                  # GPU suite then CPU suite on a GPU machine, else CPU suite
scripts/e2e/run.sh /tmp/e2e nsys chakra      # only some GPU groups, then the CPU suite
scripts/e2e/cpu.sh /tmp/e2e                  # cprofile, perf, kineto, chakra, jax, 2-process DDP
scripts/e2e/gpu.sh /tmp/e2e                  # every GPU group
scripts/e2e/gpu.sh /tmp/e2e nsys chakra      # only some groups
```

Each check prints one `PASS`, `FAIL` or `SKIP` line. Full output is in `<workdir>/logs`.

## What you need

- `cta`, `torch`, `torchvision` and `transformers` importable by `python`.
- For the GPU script, `nsys`, `ncu` and `trtexec` on `PATH`, or `TRTEXEC_PATH` set. A missing tool is skipped.
- Two GPUs for the DDP and sharded JAX cases. With four, the JAX mesh has two replica groups per axis. The CPU script splits the CPU into eight JAX devices for the same check.
- Network access on the first run, to download CIFAR-10, Tiny Shakespeare and GPT-2 into `<workdir>/data`.

Optional settings:

| Variable | Effect |
| --- | --- |
| `E2E_JAX_PYTHON` | interpreter with JAX and `cta`, if JAX lives in its own environment |
| `E2E_IMAGEGEN_PYTHON`, `E2E_IMAGEGEN_SCRIPT` | also profile an image generation script that takes `"prompt" --out file.png` |
| `E2E_DATA` | where the datasets are kept between runs |
| `E2E_PERF_SYSCTL=1` | `cpu.sh` may lower `kernel.perf_event_paranoid` with `sudo`, and restores it on exit |

## Notes

- `ncu` needs permission to read hardware counters. Many shared clusters deny it.
- `jtop` needs a Jetson. Neither script covers it beyond the error you get without one.
