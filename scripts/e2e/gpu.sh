#!/usr/bin/env bash
# GPU profilers end to end on real models.
# usage: scripts/e2e/gpu.sh <workdir> [group...]
# groups: base kineto chakra nsys ncu jax trt fail compare (default: all)
W=$(mkdir -p "${1:?usage: gpu.sh <workdir> [group...]}" && cd "$1" && pwd) || exit 1
shift
E=$(cd "$(dirname "$0")" && pwd)
if ! { command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q '^GPU'; }; then
  echo "SKIP gpu.sh: no NVIDIA GPU visible (scripts/e2e/run.sh falls back to cpu.sh)"
  exit 0
fi
source "$E/lib.sh"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
JAX_PYTHON=${E2E_JAX_PYTHON:-python}
TRTEXEC=${TRTEXEC_PATH:-$(command -v trtexec)}
GPUS=$(nvidia-smi -L | grep -c '^GPU')
RN=(python "$E/resnet.py" --arch resnet50 --size 224 --batch 64 --steps 6)
GP=(python "$E/gpt2.py" --batch 8 --seq 256 --steps 6)
JX=("$JAX_PYTHON" "$E/jax_lm.py" --steps 8)
TR=(torchrun --standalone --nproc_per_node 2)
# Optional image generation: an interpreter with diffusers and cta, and a script
# taking "prompt --out file.png". Both must be set.
ZI=()
if [ -n "${E2E_IMAGEGEN_PYTHON:-}" ] && [ -n "${E2E_IMAGEGEN_SCRIPT:-}" ]; then
  ZI=("$E2E_IMAGEGEN_PYTHON" "$E2E_IMAGEGEN_SCRIPT" "a lighthouse at dusk" --out "$W/image.png")
fi

two_gpus() { [ "$GPUS" -ge 2 ] || { echo "SKIP $1: needs 2 GPUs"; return 1; }; }
has() { command -v "$1" >/dev/null || { echo "SKIP $2: $1 not found"; return 1; }; }

g_base() {
  echo "== unprofiled baselines"
  run base-resnet 0 "${RN[@]}"
  run base-gpt2 0 "${GP[@]}"
  [ ${#ZI[@]} -gt 0 ] && run base-imagegen 0 "${ZI[@]}"
  two_gpus base-ddp && run base-ddp 0 "${TR[@]}" "${RN[@]:1}"
}

g_kineto() {
  echo "== kineto"
  bundle kineto-resnet kineto -- "${RN[@]}" --mark-steps
  bundle kineto-resnet32 kineto -- "${RN[@]}" --mark-steps --batch 32
  bundle kineto-gpt2 kineto -- "${GP[@]}" --mark-steps
  run sdk-kineto-gpt2 0 "${GP[@]}" --sdk kineto --out "$B/sdk-kineto-gpt2"
  E2E_SDK_OPTS='{"wait":1,"warmup":1,"active":2}' \
    run sdk-kineto-sched 0 "${RN[@]}" --sdk kineto --out "$B/sdk-kineto-sched"
  E2E_SDK_OPTS='{"wait":0,"warmup":1,"active":2,"repeat":2}' \
    run sdk-kineto-repeat 0 "${RN[@]}" --sdk kineto --out "$B/sdk-kineto-repeat"
  for n in kineto-resnet kineto-gpt2 sdk-kineto-gpt2; do look $n "kernels>0" "steps=6"; done
  look sdk-kineto-sched "kernels>0" "steps=2"
  look sdk-kineto-repeat "kernels>0" "steps=4" "kernels.rank=0"
  for n in kineto-resnet kineto-gpt2 sdk-kineto-gpt2 sdk-kineto-sched sdk-kineto-repeat; do equiv $n; done
  if [ ${#ZI[@]} -gt 0 ]; then
    bundle kineto-imagegen kineto -- "${ZI[@]}"
    look kineto-imagegen "kernels>0"
    equiv kineto-imagegen
  fi
  two_gpus ddp-kineto || return
  run ddp-kineto 0 "${TR[@]}" --no-python bash "$E/rank.sh" kineto "$B/ddp-kineto" "${RN[@]:1}" --mark-steps
  look ddp-kineto/rank0 "kernels.rank=0" "steps=6"
  look ddp-kineto/rank1 "kernels.rank=1" "steps=6"
  ddp_equiv ddp-kineto
}

g_chakra() {
  echo "== chakra"
  bundle chakra-resnet chakra -- "${RN[@]}"
  bundle chakra-gpt2 chakra -- "${GP[@]}"
  for n in chakra-resnet chakra-gpt2; do look $n "nodes>0"; equiv $n; done
  two_gpus ddp-chakra || return
  run ddp-chakra 0 "${TR[@]}" --no-python bash "$E/rank.sh" chakra "$B/ddp-chakra" "${RN[@]:1}"
  look ddp-chakra/rank0 "nodes.rank=0" "traffic>0"
  look ddp-chakra/rank1 "nodes.rank=1" "traffic>0"
  ddp_equiv ddp-chakra
}

g_nsys() {
  has nsys nsys || return
  echo "== nsys"
  bundle nsys-resnet nsys -- "${RN[@]}" --mark-steps
  bundle nsys-gpt2 nsys -- "${GP[@]}" --mark-steps
  bundle nsys-metrics nsys --opt gpu_metrics=all -- "${RN[@]}" --mark-steps
  bundle nsys-noexport nsys --opt export_sqlite=false -- "${RN[@]}" --mark-steps
  for n in nsys-resnet nsys-gpt2; do look $n "kernels>0" "steps=6" "osrt>0"; equiv $n; done
  look nsys-metrics "kernels>0" "gpu_metrics>0"
  look nsys-noexport "kernels>0" "steps=6"
  equiv nsys-metrics
  equiv nsys-noexport
  if [ ${#ZI[@]} -gt 0 ]; then
    bundle nsys-imagegen nsys -- "${ZI[@]}"
    look nsys-imagegen "kernels>0" "osrt>0"
    equiv nsys-imagegen
  fi
  two_gpus ddp-nsys || return
  # One report for both processes: they must come out as two ranks.
  bundle nsys-ddp nsys -- "${TR[@]}" "${RN[@]:1}" --mark-steps
  look nsys-ddp "kernels.rank=0,1" "steps.rank=0,1" "kernels.device=0,1" "steps=12"
  equiv nsys-ddp
  # One report per rank.
  run ddp-nsys-rank 0 "${TR[@]}" --no-python bash "$E/rank.sh" nsys "$B/ddp-nsys-rank" "${RN[@]:1}" --mark-steps
  look ddp-nsys-rank/rank0 "kernels.rank=0" "steps=6"
  look ddp-nsys-rank/rank1 "kernels.rank=1" "steps=6"
  cmpr cmp-nsys-one-vs-per-rank "$B/nsys-ddp" "$B/ddp-nsys-rank"
}

g_ncu() {
  has ncu ncu || return
  echo "== ncu (needs access to hardware counters)"
  bundle ncu-resnet ncu --opt launch_skip=300 --opt launch_count=12 -- "${RN[@]}" --steps 3
  bundle ncu-gpt2 ncu --opt launch_skip=200 --opt launch_count=8 -- "${GP[@]}" --steps 3
  bundle ncu-csv ncu --opt csv=true --opt set=basic --opt launch_count=10 -- "${RN[@]}" --steps 1
  look ncu-resnet "ncu_kernels=12"
  look ncu-gpt2 "ncu_kernels=8"
  look ncu-csv "ncu_kernels=10"
  for n in ncu-resnet ncu-gpt2 ncu-csv; do equiv $n; done
}

g_jax() {
  "$JAX_PYTHON" -c 'import jax, cta' >/dev/null 2>&1 || { echo "SKIP jax: $JAX_PYTHON cannot import jax and cta"; return; }
  echo "== jax"
  bundle jax-lm jax -- "${JX[@]}" --mark-steps
  run sdk-jax-lm 0 "${JX[@]}" --sdk jax --out "$B/sdk-jax-lm"
  for n in jax-lm sdk-jax-lm; do look $n "kernels>0" "steps=8"; equiv $n; done
  two_gpus jax-mesh || return
  local mesh=2x1  # One group; 2x2 has two per axis.
  [ "$GPUS" -ge 4 ] && mesh=2x2
  bundle jax-mesh jax -- "${JX[@]}" --mark-steps --mesh $mesh
  look jax-mesh "steps=8" "network_ops.group_size=2"
  equiv jax-mesh
}

g_trt() {
  [ -x "$TRTEXEC" ] || { echo "SKIP tensorrt: trtexec not found (set TRTEXEC_PATH)"; return; }
  echo "== tensorrt"
  export TRTEXEC_PATH=$TRTEXEC
  run onnx-fp32 0 python "$E/export_onnx.py" "$W/resnet50.onnx"
  run onnx-fp16 0 python "$E/export_onnx.py" "$W/resnet50-fp16.onnx" --fp16
  bundle trt-fp32 tensorrt -- --onnx="$W/resnet50.onnx"
  bundle trt-fp16 tensorrt -- --onnx="$W/resnet50-fp16.onnx"
  for n in trt-fp32 trt-fp16; do
    look $n "trt_profile>0" "trt_engine>0" "steps>0"
    equiv $n
  done
  cmpr cmp-fp32-vs-fp16 "$B/trt-fp32" "$B/trt-fp16"
}

g_fail() {
  echo "== failing targets keep their exit code and leave nothing"
  local p
  for p in kineto chakra nsys ncu; do
    { [ $p = nsys ] || [ $p = ncu ]; } && ! command -v $p >/dev/null && continue
    local extra=()
    [ $p = ncu ] && extra=(--opt launch_count=1)
    run fail-$p 7 python -m cta profile $p "${extra[@]}" -o "$B/fail-$p" -- "${RN[@]}" --steps 1 --fail 7
    nobundle fail-$p
  done
  if [ -x "$TRTEXEC" ]; then
    run fail-trt 1 env TRTEXEC_PATH="$TRTEXEC" python -m cta profile tensorrt -o "$B/fail-trt" -- --onnx=/nonexistent.onnx
    nobundle fail-trt
  fi
  if ! python -c 'import jtop' >/dev/null 2>&1; then
    run jtop-absent 2 python -m cta profile kineto --sidecar jtop -o "$B/jtop-absent" -- "${RN[@]}" --steps 1
  fi
}

g_compare() {
  echo "== compare (uses the kineto and nsys groups' bundles)"
  cmpr cmp-batch "$B/kineto-resnet" "$B/kineto-resnet32"
  if [ -d "$B/nsys-resnet" ]; then
    cmpr cmp-nsys-vs-kineto "$B/nsys-resnet" "$B/kineto-resnet"
    cmpr cmp-raw-vs-bundle "$B/nsys-resnet/raw" "$B/nsys-resnet"
  fi
}

need_data
[ $# -gt 0 ] || set -- base kineto chakra nsys ncu jax trt fail compare
for group in "$@"; do "g_$group"; done
summary
