#!/usr/bin/env bash
# G0 baseline gate matrix: run the available local tests, record evidence.
#
#   scripts/run_g0_gate.sh              # use already-built artifacts
#   scripts/run_g0_gate.sh --strict     # SKIP counts as failure
#
# No heavy builds are performed. Build the simulator/SoC/gem5 first with the
# scripts in docs/08; missing artifacts are recorded as SKIP with a reason.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
STRICT=0
[[ "${1:-}" == "--strict" ]] && STRICT=1
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/build/g0/$STAMP"
mkdir -p "$OUT/logs"
SIM="$ROOT/build/obj_dir/aurora_sim"
SOC="$ROOT/build/soc_obj/aurora_soc_sim"
FW="$ROOT/build/gpu-fw/gpu_fw.bin"
GEM5="${GEM5_OPT:-$ROOT/thirdparty/gem5/build/RISCV/gem5.opt}"
RESULTS="$OUT/results.tsv"
: > "$RESULTS"

record() { # name status seconds log
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$RESULTS"
  printf '%-28s %-6s %8ss  %s\n' "$1" "$2" "$3" "$4"
}
run_step() { # name need cmd...
  local name="$1" need="$2"; shift 2
  local log="$OUT/logs/$name.log" t0 t1 rc
  if [[ -n "$need" && ! -e "$need" ]]; then
    record "$name" SKIP 0 "missing $need"
    return 0
  fi
  t0=$(date +%s%N)
  ( "$@" ) >"$log" 2>&1
  rc=$?
  t1=$(date +%s%N)
  local secs=$(( (t1 - t0) / 1000000 ))
  if [[ $rc -eq 0 ]]; then record "$name" PASS "${secs}ms" "$log"
  else record "$name" FAIL "${secs}ms" "$log"; fi
}

run_step python_suite "" env PYTHONPATH="$ROOT/sw" python3 -m unittest discover -s "$ROOT/tests"
if [[ -d "$ROOT/build/vulkan" ]]; then
  run_step vulkan_ctest "" ctest --test-dir "$ROOT/build/vulkan" --output-on-failure
fi
if [[ -x "$SIM" && -f "$FW" ]]; then
  run_step mcu_test "" "$SIM" --gpu-fw "$FW" --mcu-test
fi
if [[ -x "$SIM" ]]; then
  run_step mma_wide "" python3 "$ROOT/tests/run_mma_f16_sim.py"
  run_step coalescer "" python3 "$ROOT/tests/run_coalesce_sim.py"
  run_step atomics "" python3 "$ROOT/tests/run_atomics_sim.py"
fi
if [[ -x "$SOC" ]]; then
  run_step soc_default "" "$SOC" --max-cycles 60000000
  run_step soc_ring "" "$SOC" --ring --max-cycles 60000000
  run_step soc_mmu "" "$SOC" --mmu --max-cycles 60000000
fi
if [[ -x "$GEM5" ]]; then
  GEM5_OPT="$GEM5" run_step gem5_smoke "" "$ROOT/thirdparty/aurora-gem5/tests/run_gem5.sh"
  GEM5_OPT="$GEM5" run_step gem5_arch_gate "" "$ROOT/thirdparty/aurora-gem5/tests/run_arch_gate.sh"
fi

python3 - "$RESULTS" "$OUT/manifest.json" "$STRICT" "$ROOT" <<'PY'
import json, os, subprocess, sys, datetime
results, out, strict, root = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4]
rows=[]
with open(results) as f:
    for line in f:
        n,s,t,l=line.rstrip("\n").split("\t")
        rows.append({"step":n,"status":s,"seconds":t,"log":l})
fails=[r for r in rows if r["status"]=="FAIL"]
skips=[r for r in rows if r["status"]=="SKIP"]
ok=not fails and (not strict or not skips)
def git(*a):
    try: return subprocess.check_output(["git","-C",root,*a],text=True).strip()
    except Exception: return ""
m={"schema":"aurora.g0.manifest.v1","generated":datetime.datetime.now().isoformat(timespec="seconds"),
   "git_head":git("rev-parse","HEAD"),"git_status":git("status","--porcelain"),
   "status":"PASS" if ok else "FAIL","strict":strict,"results":rows,
   "skipped":len(skips),"failed":len(fails),
   "note":"Partial V0/V1 baseline when artifacts are absent; full G0 requires a clean build on this SHA."}
open(out,"w").write(json.dumps(m,indent=2)+"\n")
print("\nmanifest:",out,"status:",m["status"],"failed:",len(fails),"skipped:",len(skips))
sys.exit(0 if ok else 1)
PY
