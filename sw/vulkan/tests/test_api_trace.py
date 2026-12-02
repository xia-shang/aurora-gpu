#!/usr/bin/env python3
"""CTest driver for AURORA_VK_TRACE.

Runs the vecadd demo through the system Vulkan loader with tracing enabled,
validates the Chrome Trace Event JSON structure, then checks that the
summary tool reports a nonzero dispatch duration and timeline holes.
"""
import json
import os
import subprocess
import sys
import tempfile

REQUIRED_API = {
    "vkCreateInstance",
    "vkCreateDevice",
    "vkCreateBuffer",
    "vkBeginCommandBuffer",
    "vkEndCommandBuffer",
    "vkCmdBindPipeline",
    "vkCmdDispatch",
    "vkQueueSubmit",
    "vkWaitForFences",
}


def check(cond, msg):
    if not cond:
        raise SystemExit(f"FAIL: {msg}")


def main():
    if len(sys.argv) != 6:
        raise SystemExit("usage: test_api_trace.py DEMO SPV ICD TOOL OUTDIR")
    demo, spv, icd, tool, outdir = sys.argv[1:]
    os.makedirs(outdir, exist_ok=True)
    trace_path = os.path.join(outdir, "api_trace_vecadd.json")
    summary_path = os.path.join(outdir, "api_trace_vecadd_summary.json")
    html_path = os.path.join(outdir, "api_trace_vecadd.html")

    env = dict(os.environ)
    env["VK_ICD_FILENAMES"] = icd
    env["VK_LOADER_DEBUG"] = "error"
    env["AURORA_VK_TRACE"] = trace_path
    if os.path.exists(trace_path):
        os.unlink(trace_path)
    subprocess.run([demo, spv], env=env, check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    check(os.path.exists(trace_path), "the ICD did not write AURORA_VK_TRACE")

    with open(trace_path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    check(isinstance(doc, dict), "trace root is not an object")
    check(isinstance(doc.get("traceEvents"), list),
          "trace has no traceEvents array")
    events = [e for e in doc["traceEvents"] if e.get("ph") == "X"]
    check(events, "trace has no complete (ph=X) events")
    for i, e in enumerate(events):
        for key in ("name", "ts", "dur", "pid", "tid", "args"):
            check(key in e, f"event {i} lacks '{key}'")
        check(isinstance(e["ts"], (int, float)) and
              isinstance(e["dur"], (int, float)),
              f"event {i} has non-numeric ts/dur")
    names = {e["name"] for e in events}
    cat = {e.get("cat") for e in events}
    check("api" in cat, "no host API events (cat=api)")
    check("gpu" in cat, "no device events (cat=gpu)")
    missing = REQUIRED_API - names
    check(not missing, f"missing API events: {sorted(missing)}")
    check("Dispatch" in names, "no GPU Dispatch event")
    dispatch = next(e for e in events if e["name"] == "Dispatch")
    check(dispatch["dur"] > 0, "GPU dispatch duration is not positive")
    check("kernel" in dispatch["args"], "GPU Dispatch lacks a kernel name")
    check("gridX" in dispatch["args"] and "blockX" in dispatch["args"],
          "GPU Dispatch lacks grid/block arguments")

    # The summary tool must see the same batch/dispatch information.
    subprocess.run([sys.executable, tool, trace_path, "--json", summary_path,
                    "--html", html_path], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    check(summary["gpu_busy_us"] > 0,
          f"GPU busy time is {summary['gpu_busy_us']} us")
    check(summary["gaps_us"] > 0,
          f"summary reports no timeline gap ({summary['gaps_us']} us)")
    check(summary["per_kernel"] and
          summary["per_kernel"][0]["total_us"] > 0,
          "per-kernel totals are empty or zero")
    counts = summary["command_counts"]
    for required in ("vkCreateInstance", "vkCreateDevice", "vkCreateBuffer",
                     "vkCmdDispatch", "vkQueueSubmit", "vkWaitForFences"):
        check(counts.get(required, 0) > 0, f"summary counted no {required}")
    check(summary["gpu_span_counts"].get("Dispatch", 0) > 0,
          "summary counted no GPU dispatch spans")
    check(os.path.getsize(html_path) > 1000, "--html report is empty")
    with open(html_path, "r", encoding="utf-8") as f:
        page = f.read()
    check("<!doctype html>" in page and "</html>" in page,
          "--html report is not a complete HTML document")

    print(f"api_trace: PASS ({len(events)} events, "
          f"gpu_busy={summary['gpu_busy_us']:.1f} us, "
          f"gaps={summary['gaps_us']:.1f} us, "
          f"{len(summary['per_kernel'])} kernel(s))")


if __name__ == "__main__":
    main()
