# CTA: compute-trace-analysis

CTA analyses and compares performance traces from distributed AI/HPC runs, GPU profilers, inference engines and edge power telemetry. It reads the trace formats below, caches them as Parquet, and compares two or more runs (latency, kernels, compute/communication overlap, critical path, network APIs, energy).

Supported inputs: Chakra `.et` / host `.json`, GOAL `.goal` / `.bin`, Nsight Systems (`.sqlite`, `.nsys-rep`), PyTorch Kineto (`.json`, `.json.gz`), Nsight Compute (`.csv`, `.ncu-rep`), TensorRT `trtexec` JSON, Jetson `jtop` JSON, and JAX/XProf (`.trace.json.gz`, `.xplane.pb`, `.pftrace`). Run `cta list` to see every registered trace format, comparison aspect, export format and plot kind, plugins included.

## Install

Linux or macOS with Python 3.12 or newer and a standard C compiler. Hot loops (DAG critical-path solver, interval nesting, GOAL text parser, Chakra/XPlane/Perfetto protobuf wire decoders, and streaming JSON event splitter) are compiled from Cython to pure C — no C++, CMake, Protobuf, or system library dependencies are required.

```bash
git clone https://github.com/cabhinaba3/compute-trace-analysis.git
cd compute-trace-analysis
pip install -e .
```

The default install keeps to the packages the command line and static Matplotlib plotting need (`polars`, `pyarrow`, `numpy`, `orjson`, `scipy`, `matplotlib`, `typer`, `rich`). Optional extras: `.[pandas]`, `.[ncu]` (for `.ncu-rep` binary reports), `.[jax]` (optional upstream `xprof`), `.[gpu]` (Polars CUDA GPU engine on Linux), `.[all]`, and `.[dev]` for contributing.

The build reads optional environment variables: `CTA_BUILD_JOBS` and `CTA_BUILD_DIR`. They are documented at the top of `hatch_build.py`.

## Use

Command line:

```bash
cta inspect path/to/trace                              # show what CTA found in a trace or directory
cta analyze path/to/trace --warmup-steps 2
cta compare baseline.json.gz candidate.json.gz --labels Baseline,Candidate --warmup-steps 1
cta compare a b --aspects network,kernels              # pick aspects; `cta list` shows them
cta compare a b --gate "mean_step_ms:+5%"              # exit code 2 if a metric regresses by more than 5%
cta verify-equivalence trace_a trace_b                 # check traffic/DAG equivalence across formats
cta plot path/to/trace --kind breakdown --format svg   # render static Matplotlib figures (PDF/SVG/PNG)
cta profile nsys --analyze -- python train.py          # run a vendor profiler with the flags CTA needs
```

Add `--out-dir DIR --export markdown,csv,json,pdf` to write reports, and `--format json` to print one. `cta --help` and `cta <command> --help` list everything else.

### Optional GPU Acceleration

`--accelerator auto|cpu|cuda` (also `AnalysisConfig.accelerator` and the `accelerator=` argument of `cta.analyze` and `cta.compare`) enables Polars' CUDA GPU engine (`pip install --extra-index-url=https://pypi.nvidia.com ".[gpu]"`) for large kernel-table aggregations on Linux. The CPU is always the fallback: if CUDA or `cudf-polars` is unavailable, CTA falls back cleanly with a warning.

Python:

```python
import cta

report = cta.compare("baseline.json.gz", "candidate.json.gz",
                     labels=["Baseline", "Candidate"], warmup_steps=1)
df = report.to_polars("kernels", table="by_family")
report.plot(kind="tornado", path="kernel_tornado.pdf")
```

`cta.analyze(path)` takes a single trace.

## Extending

Trace formats, aspects, plot kinds and export formats are plugins, and the built-in ones register the same way as yours. Decorate a class or function with `cta.register_adapter`, `cta.register_aspect`, `cta.register_plot` or `cta.register_writer`, and make the module importable through the `cta.plugins` entry-point group:

```toml
[project.entry-points."cta.plugins"]
my_format = "my_package.cta_format"
```

CTA imports the plugins the first time it looks up a format, aspect, plot kind or export format. `cta/plugins.py` documents the adapter and aspect interfaces, and `cta/table_schemas.py` the shapes of the tables that several adapters share.

## Layout

```
src/cta/
  api.py, engine.py       analyze/compare/inspect_trace, and the engine that runs the aspects
  models.py               trace artifacts, run bundles, trial groups, config, report
  plugins.py              the adapter and aspect registries and interfaces
  table_schemas.py        the tables several adapters write and many readers use
  gating.py, diagnosis.py regression gates and bottleneck regimes
  _fast/                  pure-C Cython hot-path kernels and fast Python readers
  ingest/                 trace discovery, manifests and the Parquet cache
  adapters/<format>/      one reader per trace format (Chakra, GOAL, Kineto, nsys, ncu, JAX, trtexec, jtop)
  analysis/               kernel-name alignment, intervals, step slicing, DAGs, statistics
  aspects/                device, distributed, edge and network comparisons
  export/                 Markdown, JSON, CSV and Matplotlib figures; the terminal view
  viz/                    the plot kind registry, data context, kinds and Matplotlib renderer
  profiling/              one runner per vendor profiler (cta profile)
  cli/commands/           one module per command
tests/unit/               laid out like src/cta; tests/integration runs the CLI end to end
```

## Contributing

Issues and pull requests are welcome at <https://github.com/cabhinaba3/compute-trace-analysis>.

Before pushing, run the same checks as CI:

```bash
./ci-local.sh          # ruff, ruff format, mypy and the full test suite
./ci-local.sh --fast   # lint, format and types only
./ci-local.sh --core   # also the clean-venv core-install job
./ci-local.sh --linux  # the test job in an ubuntu:24.04 container (needs Docker running)
./ci-local.sh --install-hook   # run it automatically before every git push
```

Add a test for a change in behaviour and a line under "Unreleased" in `CHANGELOG.md`. Cython kernels under `src/cta/_fast/` are compiled by `pip install`; rebuild with `pip install -e .` after changing `.pyx` files.

## License

GNU General Public License v2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
