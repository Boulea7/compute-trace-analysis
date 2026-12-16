# End-to-end checks

These scripts run `cta profile` on real training and inference jobs, then check that each bundle analyzes to the same numbers as the raw trace it came from. The unit tests use synthetic traces, so run these after changing a profiler or an adapter.

```bash
scripts/e2e/cpu.sh /tmp/e2e                  # cprofile, perf, kineto, chakra, jax, 2-process DDP
scripts/e2e/gpu.sh /tmp/e2e                  # every GPU group
scripts/e2e/gpu.sh /tmp/e2e nsys chakra      # only some groups
```

Each check prints one `PASS`, `FAIL` or `SKIP` line. Full output is in `<workdir>/logs`.

## What you need

- `cta`, `torch`, `torchvision` and `transformers` importable by `python`.
- For the GPU script, `nsys`, `ncu` and `trtexec` on `PATH`, or `TRTEXEC_PATH` set. A missing tool is skipped.
- Two GPUs for the DDP cases.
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
- A TensorRT bundle gets a `kernels` comparison that the raw `trtexec` files do not get, so `gpu.sh` leaves it out of that equivalence check.
- `jtop` needs a Jetson. Neither script covers it beyond the error you get without one.
