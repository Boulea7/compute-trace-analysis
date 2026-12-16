# Helpers shared by cpu.sh and gpu.sh. Needs E (this folder) and W (work folder).
# Every check prints one line starting with PASS, FAIL or SKIP.
B=$W/bundles
L=$W/logs
export E2E_DATA=${E2E_DATA:-$W/data}
export E2E_CACHE=${E2E_CACHE:-$W/cache}
rm -rf "$B" "$L" "$E2E_CACHE"
mkdir -p "$B" "$L" "$E2E_DATA"
cta() { python -m cta "$@"; }
# Caps a hung capture; macOS may have only gtimeout, or neither.
TIMEOUT=$(command -v timeout || command -v gtimeout)

_log() { echo "$L/${1//\//-}.$2"; }

_tail() { grep -vE '^\s*$' "$1" | tail -6 | tr '\n' ' ' | tail -c 500; }

# run <name> <expected-rc> <command...>
run() {
  local name=$1 want=$2 t0=$SECONDS rc
  shift 2
  ${TIMEOUT:+"$TIMEOUT" "${RUN_TIMEOUT:-900}"} "$@" >"$(_log "$name" log)" 2>&1
  rc=$?
  if [ "$rc" = "$want" ]; then
    echo "PASS run $name rc=$rc $((SECONDS - t0))s"
  else
    echo "FAIL run $name rc=$rc want=$want: $(_tail "$(_log "$name" log)")"
  fi
}

# bundle <name> <profiler> [cta options] -- <command...>: capture into $B/<name>
bundle() {
  local name=$1 profiler=$2
  shift 2
  run "$name" 0 python -m cta profile "$profiler" -o "$B/$name" --keep-raw "$@"
}

# nobundle <name>: a failed capture must leave nothing behind
nobundle() {
  if [ -e "$B/$1/cta_profile.json" ]; then echo "FAIL discard $1: bundle written"; else echo "PASS discard $1"; fi
}

# look <name> [expectation...]: inspect and analyze a bundle. Expectations are
# "table>N" or "table=N" (rows), or "table.column=a,b" (distinct values).
look() {
  local name=$1 dir=$B/$1
  shift
  [ -f "$dir/cta_profile.json" ] || { echo "FAIL look $name: no bundle"; return; }
  if ! cta inspect "$dir" >"$(_log "$name" inspect)" 2>&1; then
    echo "FAIL inspect $name: $(_tail "$(_log "$name" inspect)")"
    return
  fi
  if ! cta analyze "$dir" --cache-dir "$E2E_CACHE" >"$(_log "$name" analyze)" 2>&1; then
    echo "FAIL analyze $name: $(_tail "$(_log "$name" analyze)")"
    return
  fi
  python - "$dir" "$name" "$@" <<'PY'
import json, os, re, sys, warnings

import polars as pl

import cta

directory, name, expected = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(directory + "/cta_profile.json") as manifest:
    rows = {k: v["rows"] for k, v in json.load(manifest)["tables"].items()}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    report = cta.analyze(directory, cache_dir=os.environ["E2E_CACHE"])


def read(table):
    return pl.read_parquet(f"{directory}/tables/{table}.parquet")


facts, bad = [], []
if rows.get("steps"):
    facts.append(f"mean_step_ms={read('steps')['duration_ns'].mean() / 1e6:.1f}")
if rows.get("kernels"):
    kernels = read("kernels")
    facts.append(
        f"kernel_ms={kernels['duration_ns'].sum() / 1e6:.1f} "
        f"rank={sorted(kernels['rank'].unique())} dev={sorted(kernels['device'].unique())}"
    )
if any("cycle" in str(w.message) for w in caught):
    bad.append("execution graph has a cycle")
for want in expected:
    match = re.fullmatch(r"([a-z_]+)(?:\.([a-z]+))?([>=])(.+)", want)
    table, column, op, value = match.groups()
    if column:
        got = sorted(read(table)[column].unique()) if rows.get(table) else []
        ok = got == [int(v) for v in value.split(",")]
    else:
        got = rows.get(table, 0)
        ok = got > int(value) if op == ">" else got == int(value)
    if not ok:
        bad.append(f"want {want} got {got}")
tables = " ".join(f"{k}={v}" for k, v in rows.items())
problems = f"{'; '.join(bad)} | " if bad else ""
print(
    f"{'FAIL' if bad else 'PASS'} look {name}: {problems}{tables} "
    f"| aspects={','.join(report.aspects)} | {' '.join(facts)}"
)
PY
}

# equiv <name> [check_bundle.py options]: a bundle against its own raw trace
equiv() {
  local name=$1
  shift
  [ -f "$B/$name/cta_profile.json" ] && python "$E/check_bundle.py" "$name" "$B/$name" "$B/$name/raw" "$@"
}

# ddp_equiv <name>: merged per-rank bundles against the same ranks' raw traces
ddp_equiv() {
  rm -rf "$B/$1-raw" && mkdir -p "$B/$1-raw" && cp "$B/$1"/rank*/raw/* "$B/$1-raw/"
  python "$E/check_bundle.py" "$1" "$B/$1" "$B/$1-raw"
}

# cmpr <name> <a> <b>: cta compare must succeed
cmpr() {
  run "$1" 0 python -m cta compare "$2" "$3" --cache-dir "$E2E_CACHE"
}

need_data() {
  run prepare 0 python "$E/prepare.py" "$E2E_DATA"
}

summary() {
  echo "== done"
}
