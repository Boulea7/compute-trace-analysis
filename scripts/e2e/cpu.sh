#!/usr/bin/env bash
# CPU profilers end to end: cprofile, perf, kineto, chakra, jax and two-process DDP.
# usage: scripts/e2e/cpu.sh <workdir>
W=$(mkdir -p "${1:?usage: cpu.sh <workdir>}" && cd "$1" && pwd) || exit 1
E=$(cd "$(dirname "$0")" && pwd)
source "$E/lib.sh"
JAX_PYTHON=${E2E_JAX_PYTHON:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
RN=(python "$E/resnet.py")
GP=(python "$E/gpt2.py" --steps 3)
TR=(torchrun --standalone --nproc_per_node 2)
need_data

echo "== cprofile"
bundle cprof-resnet cprofile -- "${RN[@]}"
run sdk-cprof-gpt2 0 "${GP[@]}" --sdk cprofile --out "$B/sdk-cprof-gpt2"
look cprof-resnet "cpu_functions>0"
look sdk-cprof-gpt2 "cpu_functions>0" "steps=3"

echo "== perf"
perf_ok() { command -v perf >/dev/null && perf record -q -o /dev/null -- true >/dev/null 2>&1; }
if command -v perf >/dev/null && ! perf_ok; then
  # Without permission the capture must fail and leave nothing.
  if python -m cta profile perf -o "$B/perf-denied" -- "${RN[@]}" --steps 1 >"$L/perf-denied.log" 2>&1; then
    echo "FAIL perf-denied: succeeded without permission"
  else
    echo "PASS perf-denied: $(grep -m1 'error:' "$L/perf-denied.log")"
  fi
  nobundle perf-denied
  if [ "${E2E_PERF_SYSCTL:-0}" = 1 ]; then
    paranoid=$(sysctl -n kernel.perf_event_paranoid)
    sudo sysctl -q kernel.perf_event_paranoid=1
    trap 'sudo sysctl -q kernel.perf_event_paranoid=$paranoid' EXIT
  fi
fi
if perf_ok; then
  bundle perf-gpt2 perf -- python -X perf "$E/gpt2.py" --steps 3
  bundle perf-resnet perf --opt freq=199 --opt call_graph=dwarf -- "${RN[@]}" --steps 3
  look perf-gpt2 "cpu_functions>0"
  look perf-resnet "cpu_functions>0"
else
  echo "SKIP perf: not installed or not permitted (E2E_PERF_SYSCTL=1 lowers perf_event_paranoid with sudo)"
fi

echo "== kineto"
bundle kineto-resnet kineto -- "${RN[@]}" --mark-steps
bundle kineto-resnet32 kineto -- "${RN[@]}" --mark-steps --batch 32
bundle kineto-gpt2-plain kineto -- "${GP[@]}"
run sdk-kineto-gpt2 0 "${GP[@]}" --sdk kineto --out "$B/sdk-kineto-gpt2"
run kineto-schedule-refused 2 python -m cta profile kineto --opt active=2 -o "$B/kineto-refused" -- "${RN[@]}"
look kineto-resnet "steps=6"
look kineto-gpt2-plain
look sdk-kineto-gpt2 "steps=3"
for n in kineto-resnet kineto-gpt2-plain sdk-kineto-gpt2; do equiv $n; done

echo "== chakra"
bundle chakra-resnet chakra -- "${RN[@]}"
look chakra-resnet "nodes>0"
equiv chakra-resnet

if "$JAX_PYTHON" -c 'import jax, cta' >/dev/null 2>&1; then
  echo "== jax"
  JX=("$JAX_PYTHON" "$E/jax_lm.py")
  bundle jax-lm jax -- "${JX[@]}" --mark-steps
  run sdk-jax-lm 0 "${JX[@]}" --sdk jax --out "$B/sdk-jax-lm"
  # XLA can split the CPU into devices, so this needs no GPU, even on a GPU machine.
  JAX_PLATFORMS=cpu XLA_FLAGS="$XLA_FLAGS --xla_force_host_platform_device_count=8" \
    bundle jax-mesh jax -- "${JX[@]}" --mark-steps --mesh 4x2
  look jax-lm "steps=6"
  look sdk-jax-lm "steps=6"
  equiv jax-lm
  equiv sdk-jax-lm
  look jax-mesh "steps=6" "network_ops.group_size=2,4"
  equiv jax-mesh
  run fail-jax 7 python -m cta profile jax -o "$B/fail-jax" -- "${JX[@]}" --steps 1 --fail 7
  nobundle fail-jax
else
  echo "SKIP jax: $JAX_PYTHON cannot import jax and cta"
fi

echo "== failing targets keep their exit code and leave nothing"
profilers="cprofile kineto chakra"
perf_ok && profilers="$profilers perf"
for p in $profilers; do
  run fail-$p 7 python -m cta profile $p -o "$B/fail-$p" -- "${RN[@]}" --steps 1 --fail 7
  nobundle fail-$p
done
before=$(cksum "$B/kineto-resnet/cta_profile.json")
run overwrite-fail 7 python -m cta profile kineto -o "$B/kineto-resnet" --overwrite -- "${RN[@]}" --steps 1 --fail 7
if [ "$(cksum "$B/kineto-resnet/cta_profile.json")" = "$before" ]; then
  echo "PASS overwrite-kept"
else
  echo "FAIL overwrite-kept"
fi

echo "== compare"
cmpr cmp-batch "$B/kineto-resnet" "$B/kineto-resnet32"
cmpr cmp-raw-vs-bundle "$B/kineto-resnet/raw" "$B/kineto-resnet32"
run cmp-cpu-vs-kineto 2 python -m cta compare "$B/cprof-resnet" "$B/kineto-resnet" --cache-dir "$E2E_CACHE"

echo "== two processes (DDP over gloo)"
run ddp-kineto 0 "${TR[@]}" --no-python bash "$E/rank.sh" kineto "$B/ddp-kineto" "$E/resnet.py" --mark-steps --steps 3
look ddp-kineto/rank1 "steps.rank=1"
ddp_equiv ddp-kineto
run ddp-chakra 0 "${TR[@]}" --no-python bash "$E/rank.sh" chakra "$B/ddp-chakra" "$E/resnet.py" --steps 3
look ddp-chakra/rank0 "nodes.rank=0" "traffic>0"
look ddp-chakra/rank1 "nodes.rank=1" "traffic>0"
ddp_equiv ddp-chakra
run ddp-cprofile 0 python -m cta profile cprofile -o "$B/ddp-cprofile" -- \
  python -m torch.distributed.run --standalone --nproc_per_node 2 "$E/resnet.py" --steps 2
summary
