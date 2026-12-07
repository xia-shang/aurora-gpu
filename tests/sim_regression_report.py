#!/usr/bin/env python3
"""Render the simulator-regression result table as Markdown or JSON.

Usage: sim_regression_report.py RESULTS.tsv OUT.md|OUT.json TOTAL_SECONDS \
       FAILURES SKIPS SIM

The TSV is written by tests/run_all_sim.sh.  Kept separate so a partially
rerun or manually extended table can be re-rendered without rerunning tests.
"""

from __future__ import annotations

import json
import sys

EXCLUDED = [
    "tests/test_mma_model.py",
    "tests/run_mma_f16_sim.py",
    "tests/run_g5_mma_system.sh",
    "tests/programs/gemm_mma.s",
    "tests/programs/coopmat_gemm_f16.s",
    "tests/programs/coopmat_gemm_int8.s",
    "CTest llm_extensions, coopmat_lowering, demo_llm, demo_coopmat",
    "AURORA_MMA_SIM=1 build (build/obj_dir_mma)",
]

SLOW_NOTES = [
    "triangle-rtl",
    "cube-rtl",
    "vulkan-ctest-full",
    "soc-vecadd",
    "soc-mmu",
    "soc-ring",
    "soc-ring-multi",
    "soc-triangle32",
]


def load(results: str) -> list[dict]:
    rows = []
    with open(results, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 7:
                rows.append({
                    "name": p[0], "tier": p[1], "status": p[2],
                    "cycles": p[3], "seconds": int(p[4]), "log": p[5],
                    "note": p[6],
                })
    return rows


def main() -> int:
    if len(sys.argv) != 7:
        print(__doc__, file=sys.stderr)
        return 2
    results, report, total, failures, skips, sim = sys.argv[1:]
    rows = load(results)
    selected_slow = {r["name"] for r in rows if r["tier"] == "slow"}
    missing_slow = [n for n in SLOW_NOTES if n not in selected_slow]

    if report.endswith(".json"):
        with open(report, "w", encoding="utf-8") as fh:
            json.dump({
                "schema": "aurora.sim_regression.v1",
                "sim": sim,
                "total_seconds": int(total),
                "failures": int(failures),
                "skips": int(skips),
                "excluded": EXCLUDED,
                "results": rows,
            }, fh, indent=2)
            fh.write("\n")
    else:
        with open(report, "w", encoding="utf-8") as fh:
            fh.write("# Aurora simulator regression report\n\n")
            fh.write(f"- simulator: `{sim}`\n")
            fh.write(f"- wall time: {total} s\n")
            fh.write(f"- failures: {failures}, skips: {skips}\n\n")
            fh.write("| step | tier | status | cycles | seconds | log | note |\n")
            fh.write("|---|---|---|---|---|---|---|\n")
            for r in rows:
                fh.write(f"| {r['name']} | {r['tier']} | {r['status']} | "
                         f"{r['cycles']} | {r['seconds']} | "
                         f"`{r['log']}` | {r['note']} |\n")
            if missing_slow:
                fh.write("\n## Slow tier not selected in this run\n\n")
                fh.write("Run `tests/run_all_sim.sh --slow` for these:\n\n")
                for n in missing_slow:
                    fh.write(f"- {n}\n")
            fh.write("\n## Excluded (LLM/MMA, preserved on feature/llm-mma)\n\n")
            for e in EXCLUDED:
                fh.write(f"- {e}\n")
            if int(failures):
                fh.write("\n## Failing logs\n\n")
                for r in rows:
                    if r["status"] == "FAIL":
                        fh.write(f"- `{r['log']}`\n")
            fh.write("\n## Not covered\n\n")
            fh.write("- Waveform/FST capture: `--trace` is parsed but not wired.\n")
            fh.write("- Coverage (Verilator `--coverage`) is off.\n")
            fh.write("- Random ISA differential RTL-vs-emulator (only directed "
                     "kernels and the module/unit differentials run here).\n")
            fh.write("- AISA illegal-instruction/watchdog fault injection as a "
                     "dedicated RTL step.\n")
            fh.write("- 4-warp RTL configuration (`AURORA_WARPS=4`).\n")
            fh.write("- LLM/MMA/coopmat paths are out of scope on this branch.\n")
    print(f"wrote report {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
