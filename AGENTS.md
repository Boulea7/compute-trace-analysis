# Notes for coding agents

CTA reads GPU profiler and distributed-run traces, caches them as Parquet and compares runs. The README covers install, use and the source layout. This file lists what an agent working in the repo also needs to know.

## Setup

```bash
pip install -e ".[dev]"
```

Python 3.12 or newer and a C compiler. The `.pyx` files under `src/cta/` are Cython and are compiled by the install, so run `pip install -e .` again after changing one. Each `.pyx` has a `.pyi` stub next to it; keep its signatures in step.

## Checks

Run these before you push. They are the same commands as `.github/workflows/ci.yml`:

```bash
./ci-local.sh          # ruff, ruff format, mypy and pytest
./ci-local.sh --fast   # ruff, ruff format and mypy only
./ci-local.sh --core   # also the core-install job (clean venv, no extras)
```

`tests/unit/test_ci_local.py` fails if `ci-local.sh` and `ci.yml` drift apart, so change both together.

## Code style

- Google Python Style Guide, 80 columns, Google docstrings. Ruff enforces most of it.
- Import modules, not names (`from cta import models`, not `from cta.models import Report`). `typing` and `collections.abc` are the exceptions. `tests/unit/test_code_style.py` checks this.
- mypy runs with `disallow_untyped_defs` over `src`, `tests` and `examples`, so every function needs annotations, tests included.
- Keep comments to a minimum: one line where the code is not obvious, none in tests. Test names say what they check. Put the reasoning in the PR description.

## Tests

- A change in behaviour needs a test. Unit tests are laid out like `src/cta`.
- Synthetic traces miss bugs that real captures catch. Always run `python scripts/fetch_real_traces.py` before testing. It downloads the public captures from the Hugging Face dataset into `tests/data_real/` (git-ignored) and checks them against `tests/real_traces.json`. Then run the full suite with `pytest -rs` and check that no test was skipped for missing captures. A pass with those tests skipped doesn't count.
- A new test that reads real captures must still skip when the files are missing, so the suite runs without them.
- `fetch_real_traces.py` only checks that the files match the manifest it is given. Before fetching on a branch that changes `tests/real_traces.json`, check the new dataset, revision and files, or fetch in a throwaway container. Some captures are parsed by code that trusts its input, such as `pstats`, which uses `marshal`.
- After changing a profiler or an adapter, run `scripts/e2e/run.sh`, on a GPU machine when you can. It runs the GPU suite and then the CPU suite with its workloads on the GPU, and falls back to the CPU suite when no NVIDIA GPU is visible. See `scripts/e2e/README.md`.

## Adapters

The Parquet cache key includes the adapter version. If a change alters what an adapter writes, bump the class's `version` attribute, which is the one that counts, and the `register_adapter(..., version=...)` decorator to match. Say so in the changelog entry.

## Changelog

Add a line under "Unreleased" in `CHANGELOG.md` for any change a user could notice. Say what was wrong before and what happens now, and end with the issue number, as in `(#14)`.

## Public text

The repo is public. Code, tests, fixtures, commit messages and PR text must not name the machines, clusters, hosts, users or projects a trace was captured on. Profiler output often embeds them (nsys records process environments, Kineto file names carry the hostname), so check a capture before adding it. In prose, say "a GPU node".

Never commit raw captures (`.nsys-rep`, `.sqlite`, `.ncu-rep`, `.xplane.pb` and the rest in `.gitignore`). Real traces go to the Hugging Face dataset, through the maintainer.

## Branches, commits and pull requests

- `main` only changes through pull requests. Don't push to it, force-push it or delete it. Repository admins can bypass this; nobody else can.
- Branch from the latest `main`. Use `fix/<slug>` for a bug fix and a short descriptive slug for anything else, such as `real-traces-from-hf`.
- Commit subjects are imperative and in sentence case, with no prefix or trailing full stop: `Join GPU metrics on typeId as well as metricId`. Explain why in the body.
- Commit with your GitHub noreply address if your email is private, or GitHub will refuse the push.
- PRs are merged with a merge commit or a rebase, never squashed, so each commit should stand on its own. To catch up with `main` after a review has started, merge it into your branch. Don't rebase and force-push.
- All five CI jobs must pass before a merge: `core-install` and `test` on Ubuntu and macOS with Python 3.12 and 3.13. `.github/rulesets/main.json` names these jobs, so if you rename a job or change the matrix in `ci.yml`, update the ruleset too. Otherwise PRs wait on a check that never runs.
- Agents merge a PR only when the maintainer asks them to.

## Pull request description

Every PR description says the following. `.github/pull_request_template.md` has these headings.

1. What changed and why, with the issue number.
2. Whether AI tools were used. If they were, name each tool and model (for example Claude Code with Claude Opus 5.5) and say what it did: wrote the code, wrote the tests, reviewed, or drafted the description. Be honest about this; it is not held against a PR.
3. How you tested it: the commands you ran and their results, including that the real-capture tests ran and passed rather than skipped.
4. The machine you tested on:
   - OS and version (`uname -srm`, plus `sw_vers -productVersion` on macOS or `/etc/os-release` on Linux)
   - CPU model (`lscpu | grep 'Model name'` on Linux, `sysctl -n machdep.cpu.brand_string` on macOS)
   - Python version (`python -VV`)
   - for GPU work, the GPU model and driver (`nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`), the CUDA version and the profiler versions (`nsys --version`, `ncu --version`)

Give hardware and software versions only. Leave out hostnames, user names and cluster names. `uname -a` prints the hostname, so don't paste it.
