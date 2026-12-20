#!/usr/bin/env bash
# End to end on GPUs when an NVIDIA GPU is visible, else on CPU.
# With a GPU: gpu.sh in <workdir>/gpu, then cpu.sh in <workdir>/cpu with its workloads on the GPU.
# usage: scripts/e2e/run.sh <workdir> [gpu.sh group...]
W=$(mkdir -p "${1:?usage: run.sh <workdir> [gpu.sh group...]}" && cd "$1" && pwd) || exit 1
shift
E=$(cd "$(dirname "$0")" && pwd)
export E2E_DATA=${E2E_DATA:-$W/data}
if command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
  echo "== $(nvidia-smi -L | grep -c '^GPU') GPU(s): gpu.sh, then cpu.sh on the GPU"
  bash "$E/gpu.sh" "$W/gpu" "$@"
else
  echo "== no NVIDIA GPU: falling back to cpu.sh"
fi
bash "$E/cpu.sh" "$W/cpu"
