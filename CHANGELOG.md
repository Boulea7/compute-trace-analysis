# Changelog

## Unreleased

- The Arrow string exporter now checks its offsets before handing them to Polars. Before, offsets that went backwards, started below zero or ran past the end of the bytes were passed through as they were, and Polars read outside the buffer and crashed. A `uint64` end above `INT64_MAX` wrapped round to a negative offset in the same way. These offsets now raise `ValueError`. Read-only NumPy arrays are accepted, and a failed export no longer leaks memory (#15).

- A sidecar's raw files are now staged next to the primary profiler's, not inside them. Before, a primary that searches its raw directory picked up the sidecar's files too, so `cta profile chakra --sidecar jtop` crashed when it read `jtop_samples.json` as a Chakra trace. With `--keep-raw` the sidecar's files still end up in `<out_dir>/raw/sidecar/` (#13).

- Kineto reads collectives from PyTorch 2.14 and later. On the legacy NCCL process group, a coalesced all-gather or reduce-scatter kernel is launched after its `record_param_comms` op has ended, so it had no sizes and counted 0 bytes; it now takes them from that op. The nccl2 backend, the default from PyTorch 2.15, names its calls `allGatherSingleImpl`, `reduceScatterSingleImpl`, `allToAllSingleImpl` and `all_to_all_v_single`; these now map to their base operations, so all-gather counts its output bytes. Adapter 2.10 refreshes cached results. `tests/real_traces.json` adds a 4-rank capture of these calls on both backends, made with `scripts/e2e/collectives.py` (#85).

- Kineto now groups PyTorch's coalesced all-gather and reduce-scatter, `all_to_allv` and `gather_single` with their base operations. Coalesced all-gather counts output bytes instead of input bytes. Adapter 2.9 refreshes cached results (#83).

- jtop interpolates missing timestamps between samples, treats unavailable sensor readings as zero and counts CPU cores that appear later in the trace. Adapter 1.4 refreshes cached results (#48).

- The Kineto JSON parser raises `MemoryError` when it runs out of memory while setting up a chunk. Before, it could call `free()` on uninitialised pointers and crash the process (#14).
- JSON reports now use `null` for NaN and infinite values, including Cohen's d when two groups have different means and zero variance. The in-memory statistics stay unchanged (#36).
- JAX XPlane and Nsight Systems keep launch times in integer nanoseconds. Rounding at step boundaries could drop JAX operations or put kernels in the wrong step. Kineto launch times also stay exact, so a kernel launched just after an operation ends no longer lands in that operation's scope. Adapters jax 2.1, kineto 2.8 and nsys 2.8 refresh cached results (#23).
- A rank in a file name now needs a `rank` or `.r` prefix, as in `trace_rank3.sqlite` or `trace.r3.json`. A bare number counts only in Chakra's `trace.3.et` form, up to 5 digits. Before, any digits between dots were read as a rank: PyTorch Profiler's default `worker0.<timestamp_ns>.pt.trace.json` gave a 19-digit rank and ingestion failed on the Int32 rank column, and `llama3.1.nsys-rep` became rank 1. A rank too large for Int32 now falls back to the file's position, as a name with no rank does. That position counts numbers by value, so `ddp.10.sqlite` comes after `ddp.9.sqlite`, as `nsys profile -o ddp.%q{RANK}` names them. Adapters nsys 2.7, kineto 2.7, chakra 1.4 and chakra_host 1.5 refresh cached results that kept a wrong rank (#10).
- Markdown tables escape pipes and replace line breaks with spaces in headers and cells. Network metrics such as `comm_time_ms|nccl` no longer shift the remaining columns (#37).
- Nsight Compute now scales prefixed counters correctly, handles incomplete CSV rows and null rule fields, and keeps findings linked to their kernels across files. Adapter 2.2 refreshes cached results (#20).
- `cta profile ncu --opt csv=true` now asks ncu for base units, as the report converter does. ncu used to write times and sizes with prefixes such as `us` and `Mbyte`.
- A directory holding an Nsight Compute report and its CSV exports, such as `gemm.ncu-rep` with `gemm_raw.csv` and `gemm_details.csv`, now has each kernel read once. Discovery skips the CSVs; before, roofline totals counted every kernel once per file.
- A metric that a group has no values for now has a null `delta_pct`, `<label>_delta_pct`, `delta` and `speedup`, instead of a change worked out from a mean of 0. A zero baseline under a non-zero candidate gets a null `delta_pct` as well; `speedup` is null when it would divide by that zero, and stays a real ratio otherwise (0 for a lower-is-better metric that goes from 0 to 50). Before, a zero baseline showed as no change and passed any gate, and a candidate without values counted as a 100% drop, which passed a latency gate. A gate on such a metric is now an error that names the metric, aspect, candidate and reason, unless `--allow-missing-gates` is set; the other candidates are still checked. A change of 0 to 0 is still 0%. NaN means and changes that overflow are null too, so JSON exports never hold `Infinity` from these columns (#60).
- Regression gates check what they say (#9):
  - A negative gate such as `throughput_per_s:-10%` used to pass a 20% throughput drop and fail a 20% gain. The sign of a gate is now ignored, and its size is how much worse the metric may get.
  - Gates take each metric's direction from the aspect that reports it, so a drop in `busbw_GBps|...`, `gpu_busy_pct`, `comm_overlap_pct`, `weighted_sm_pct`, `fusion_ratio_pct`, `mean_slack_us` and the other higher-is-better metrics now counts as a regression. Before, a 50% drop in any of them passed a `+5%` gate. This also flips `total_steps`, `world_size`, `unique_kernels`, `unique_functions`, `median_msg_kb`, `p95_msg_kb` and `max_msg_kb`, which their aspects declare higher-is-better.
  - With three or more groups no gate was checked, so `cta compare` exited 0 whatever the candidates did. Each candidate is now checked against the baseline, and `GateViolation.candidate` names the one that failed.
  - A gate on a metric whose change is null or NaN, or that only appears in a summary with no change column, is an error unless `--allow-missing-gates` is set. It used to count as no change. A NaN or infinite threshold is rejected.
  - Summaries made by `stats.compare_scalar_metrics` end in a `lower_is_better` column. It is in JSON and CSV exports and hidden in the terminal and Markdown. Custom aspects that build their own summaries can add it; without it the direction is guessed from the metric name, as before.
  - Group labels that would give two summary columns the same name, such as `a` next to `a_std` or a group called `metric`, are now an error. They used to overwrite one another silently.
- `cta compare` no longer compares the candidate with itself when two inputs have the same name, such as `baseline/run` and `candidate/run`, and `--labels` gives them different labels. `run_comparison` and manifests now reject groups that share an id (#8).
- GOAL text: a `/*` inside a `//` or `#` comment no longer hides the rest of the file, and a line may hold several block comments (#28).
- `energy`: energy per query is the whole run's energy divided by the whole run's query count. `--warmup-steps` and `--max-steps` used to cut the query count but not the energy, because the telemetry has no clock in common with the steps, so the result could be off by 10x or more. Peak power on a multi-device run is now the sum of each device's peak, so it can no longer be below average power. Energy is read from the counter's range, so a counter that starts above zero or samples out of time order no longer skew it (#18).

## 0.1.0 - 2026-12-16

### Trace adapters and ingestion
- Multi-format trace discovery, declarative YAML manifests (`compare --manifest`), and content-addressed Parquet caching with per-run in-memory table reuse (`cta.ingest`).
- Distributed graph adapters: Chakra-ET (`.et` protobuf shards and host execution trace JSON, including `STORAGE_NODE`, `DATA_OP_NODE`, and `pg_name` attributes; PyTorch host traces take message sizes and peers from their recorded arguments and count each collective or send once) and GOAL (`.goal` text and SPCL `.bin` binary schedules with per-node `cpu` and `nic` metadata).
- GPU timeline and kernel adapters:
  - PyTorch Profiler / Kineto (`.json`, `.json.gz`) with per-rank clocks, device IDs, launching-thread CPU scope and `ProfilerStep#N` attribution, `runtime_calls`, and NCCL `network_ops`; CPU-only traces keep their steps.
  - NVIDIA Nsight Systems (`.sqlite`, `.nsys-rep`) across multi-rank bundles and multi-GPU devices, ingesting kernels, memcpy/memset, CUDA runtime calls, NVTX step/scope ranges, OS runtime events, GPU metrics, and NCCL/MPI/UCX `network_ops`; a report holding several rank processes (`nsys profile -- torchrun`) is split into ranks, numbered by GPU, with kernel launches matched per process.
  - JAX / XProf (`.trace.json.gz`, `perfetto_trace.json.gz`, `.xplane.pb[.gz]`, `.pftrace[.gz]`) with `StepTraceAnnotation` step slicing, launching-thread correlation, HLO op scopes, and device/host runtime tables.
  - NVIDIA Nsight Compute (`.ncu-rep`, `.ncu-repz` via optional `[ncu]` extra, or `.csv` with unit-row parsing) extracting achieved FLOPs, DRAM traffic, roofline points, issue-stall shares, and guided-analysis `ncu_findings`.
- Edge and inference adapters: TensorRT `trtexec` timing/layer JSON and Jetson `jtop` power/energy telemetry. Timing exports get the kernel comparison (host-to-device, compute, device-to-host), as their `cta profile` bundles do.
- Canonical CTA Parquet `RunBundle` adapter (`cta`, `cta_profile.json` + `tables/*.parquet`) with raw-directory deduplication and full table-based cross-profiler / bundle-vs-raw interoperability in `cta.compare`.
- Wrapper profiler subsystem (`cta.profiling`) with CLI (`cta profile`) and Python SDK (`cta.profile`, `cta.profile_command`, `cta.register_profiler`, `cta.TraceRecorder`, `cta.ProfileResult`, `cta.ProfilerContext`), pluggable `PROFILERS` registry shown in `cta list`, optional `--sidecar` co-collection, `--keep-raw`, `--opt key=value`, `--arg` passthrough, and clean discard-on-failure semantics.
- Built-in wrapper profilers: `nsys`, `ncu`, `tensorrt` (`trtexec`/`trt`), `jtop` (sidecar/standalone), `kineto`, `jax`, `chakra`, `cprofile`, and `perf`.
- Consistent analysis filters across formats: `--ranks`, `--devices`, `--warmup-steps`, `--max-steps`, and `--scope-depth`.

### Analysis, aspects, and gating
- Core analysis library (`cta.analysis`): multi-rank execution-graph DAG critical-path and slack solver (`dag`), compute/communication overlap sweep-line and nested range lookup (`intervals`), kernel-name alignment (`alignment`), step slicing (`step_slicing`), collective/network bandwidth arithmetic (`network`), and statistical tests and trend estimators (`stats`).
- Built-in comparison aspects (`cta.aspects`): device (`latency`, `kernels`, `overlap`, `os_runtime`, `roofline`, `cpu`), distributed (`critical_path`, `collectives`, `rank_skew`, `traffic`, `schedule_equivalence`), `network`, and edge (`energy`, `layer_fusion`).
- Regression gates (`--gate METRIC:LIMIT`, `--allow-missing-gates`, exit code 2 on violation) and bottleneck-regime diagnostics (`cta.diagnosis`).

### CLI, Python SDK, plugins, and visualization
- CLI (`cta inspect`, `analyze`, `compare`, `verify-equivalence`, `plot`, `list`, `cache`, `cta --version`, `python -m cta`) and Python SDK (`cta.analyze`, `cta.compare`, `cta.inspect_trace`, `cta.verify_chakra_goal_equivalence`, `Report`).
- Lazy entry-point plugin registries (`cta.plugins` entry-point group) for trace adapters, comparison aspects, plot kinds, and exporters (`register_adapter`, `register_aspect`, `register_plot`, `register_writer`).
- Terminal Rich output plus Markdown, JSON, CSV, and static Matplotlib PDF/SVG/PNG figure exports (`[viz]` extra) covering 16 domain plot kinds (`breakdown`, `topk`/`tornado`, `traffic_delta`, `skew`, `roofline`, `scaling`, `timeline`, `overlap_timeline`, `step_trace`, `pareto`, `family_share`, `rank_heatmap`, `stalls`, `network_bandwidth`, `network_skew`, `network_size_sweep`).

### Packaging and development tooling
- Python 3.12 and 3.13 support on Linux and macOS with PEP 561 `py.typed` metadata, Hatch dynamic versioning, and Cython extension compilation (`hatch_build.py`).
- Local CI runner (`./ci-local.sh` with `--fast`, `--core`, `--linux`, and `--install-hook` for `.githooks/pre-push`) checked against `.github/workflows/ci.yml`.
