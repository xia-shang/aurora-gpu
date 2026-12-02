#!/usr/bin/env python3
"""Summarise an Aurora Vulkan API trace (Chrome Trace Event JSON).

The ICD writes the trace when ``AURORA_VK_TRACE=<path.json>`` is set, e.g.

    AURORA_VK_TRACE=trace.json VK_ICD_FILENAMES=... ./aurora_vk_demo ...

Two timelines are recorded:

* category ``api``  -- every traced host-side Vulkan call, on the calling
  thread (``pid`` 1), and
* category ``gpu``  -- device work spans on a synthetic GPU timeline
  (``pid`` 2), including ``Dispatch`` / ``Draw`` and memory commands.

This tool reports total wall time, GPU busy time (union of dispatch/draw
spans), timeline holes ("queue bubbles"), per-kernel totals, the longest
dispatches and command counts.  ``--html`` writes a self-contained report
with an Nsight-Systems-like API/GPU timeline.
"""
import argparse
import html
import json
import sys
from collections import defaultdict

COMPUTE_NAMES = ("Dispatch", "Draw")


def fail(msg):
    print(f"aurora_api_trace: {msg}", file=sys.stderr)
    return 2


def load_events(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read trace '{path}': {e}") from e
    if not isinstance(doc, dict) or "traceEvents" not in doc:
        raise ValueError("not a Chrome trace: missing top-level 'traceEvents'")
    raw = doc["traceEvents"]
    if not isinstance(raw, list):
        raise ValueError("'traceEvents' is not a list")
    events = []
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            raise ValueError(f"traceEvents[{i}] is not an object")
        if e.get("ph") != "X":
            continue
        for key in ("name", "ts", "dur", "pid", "tid"):
            if key not in e:
                raise ValueError(f"traceEvents[{i}] is missing '{key}'")
        if not isinstance(e["ts"], (int, float)) or not isinstance(
                e["dur"], (int, float)):
            raise ValueError(f"traceEvents[{i}] has non-numeric ts/dur")
        args = e.get("args") if isinstance(e.get("args"), dict) else {}
        events.append({
            "name": str(e["name"]),
            "cat": str(e.get("cat", "")),
            "ts": float(e["ts"]),
            "dur": float(e["dur"]),
            "pid": int(e["pid"]),
            "tid": int(e["tid"]),
            "args": args,
        })
    if not events:
        raise ValueError("trace contains no complete ('ph':'X') events")
    return events


def union_length(intervals):
    """Total length of the union of [start, end) intervals."""
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    total += cur_e - cur_s
    return total


def complement(intervals, start, end):
    """Holes in `intervals` clipped to [start, end]."""
    holes = []
    cursor = start
    for s, e in sorted(intervals):
        s = max(s, start)
        e = min(e, end)
        if e <= cursor:
            continue
        if s > cursor:
            holes.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < end:
        holes.append((cursor, end))
    return [(s, e, e - s) for s, e in holes if e - s > 1e-9]


def summarise(events, top_n=10):
    starts = [e["ts"] for e in events]
    ends = [e["ts"] + e["dur"] for e in events]
    wall_start, wall_end = min(starts), max(ends)
    wall_us = wall_end - wall_start

    api = [e for e in events if e["cat"] == "api" or
           (e["pid"] == 1 and e["cat"] != "gpu")]
    gpu = [e for e in events if e["cat"] == "gpu"]
    compute = [e for e in gpu if e["name"] in COMPUTE_NAMES]

    api_time = union_length([(e["ts"], e["ts"] + e["dur"]) for e in api])
    gpu_busy = union_length([(e["ts"], e["ts"] + e["dur"]) for e in compute])
    gpu_all = union_length([(e["ts"], e["ts"] + e["dur"]) for e in gpu])

    holes = complement([(e["ts"], e["ts"] + e["dur"]) for e in events],
                       wall_start, wall_end)
    compute_start = min((e["ts"] for e in compute), default=wall_start)
    compute_end = max((e["ts"] + e["dur"] for e in compute), default=wall_start)
    queue_bubbles = complement(
        [(e["ts"], e["ts"] + e["dur"]) for e in compute],
        compute_start, compute_end) if compute else []

    # Group by (kernel, pipeline): the SPIR-V entry point is often just
    # "main", so distinct pipelines with the same entry name stay separate.
    dispatch_groups = {}
    for e in compute:
        if e["name"] != "Dispatch":
            continue
        kernel = str(e["args"].get("kernel", e["name"]))
        pipeline = e["args"].get("pipeline")
        key = (kernel, pipeline)
        d = dispatch_groups.setdefault(key, {
            "kernel": kernel, "pipeline": pipeline, "count": 0,
            "total_us": 0.0, "min_us": None, "max_us": 0.0,
        })
        d["count"] += 1
        d["total_us"] += e["dur"]
        d["min_us"] = e["dur"] if d["min_us"] is None else min(
            d["min_us"], e["dur"])
        d["max_us"] = max(d["max_us"], e["dur"])
    names = defaultdict(int)
    for (kernel, _pipeline) in dispatch_groups:
        names[kernel] += 1
    for (kernel, pipeline), d in dispatch_groups.items():
        if names[kernel] > 1 and pipeline is not None:
            d["kernel"] = f"{kernel}@0x{int(pipeline):x}"
        d["avg_us"] = d["total_us"] / d["count"] if d["count"] else 0.0
    kernels = sorted(dispatch_groups.values(), key=lambda d: d["total_us"],
                     reverse=True)

    longest = sorted(compute, key=lambda e: e["dur"], reverse=True)[:top_n]
    top_dispatches = []
    for e in longest:
        top_dispatches.append({
            "name": e["name"],
            "kernel": str(e["args"].get("kernel", e["name"])),
            "duration_us": e["dur"],
            "start_us": e["ts"] - wall_start,
            "grid": [e["args"].get("gridX"), e["args"].get("gridY"),
                     e["args"].get("gridZ")],
            "block": [e["args"].get("blockX"), e["args"].get("blockY"),
                      e["args"].get("blockZ")],
            "workgroups": e["args"].get("workgroups"),
            "pipeline": e["args"].get("pipeline"),
        })

    cmd_counts = defaultdict(int)
    for e in api:
        if e["name"].startswith("vk"):
            cmd_counts[e["name"]] += 1
    gpu_counts = defaultdict(int)
    for e in gpu:
        gpu_counts[e["name"]] += 1

    gaps = [{"start_us": s - wall_start, "end_us": e - wall_start,
             "duration_us": d} for s, e, d in holes]
    total_gap = sum(d for _, _, d in holes)
    largest_gap = max((d for _, _, d in holes), default=0.0)
    qb = [{"start_us": s - wall_start, "end_us": e - wall_start,
           "duration_us": d} for s, e, d in queue_bubbles]

    return {
        "event_count": len(events),
        "wall_time_us": wall_us,
        "api_time_us": api_time,
        "gpu_busy_us": gpu_busy,
        "gpu_all_us": gpu_all,
        "gpu_utilization": gpu_busy / wall_us if wall_us > 0 else 0.0,
        "gaps_us": total_gap,
        "gap_count": len(holes),
        "largest_gap_us": largest_gap,
        "gaps": sorted(gaps, key=lambda g: g["duration_us"],
                       reverse=True)[:top_n],
        "queue_bubble_us": sum(d for _, _, d in queue_bubbles),
        "queue_bubble_count": len(queue_bubbles),
        "queue_bubbles": sorted(qb, key=lambda g: g["duration_us"],
                                reverse=True)[:top_n],
        "compute_counts": dict(gpu_counts),
        "per_kernel": kernels,
        "top_dispatches": top_dispatches,
        "command_counts": dict(sorted(cmd_counts.items())),
        "gpu_span_counts": dict(sorted(gpu_counts.items())),
        "timeline": {
            "wall_start_us": wall_start,
            "wall_end_us": wall_end,
            "compute_start_us": compute_start,
            "compute_end_us": compute_end,
        },
    }


def print_summary(s, top_n):
    print("Aurora API trace summary")
    print(f"  events                 : {s['event_count']}")
    print(f"  total wall time        : {s['wall_time_us']:.1f} us")
    print(f"  API call time (union)  : {s['api_time_us']:.1f} us")
    print(f"  GPU busy (dispatch/draw): {s['gpu_busy_us']:.1f} us "
          f"({s['gpu_utilization'] * 100.0:.2f}% of wall)")
    print(f"  GPU spans (all)        : {s['gpu_all_us']:.1f} us")
    print(f"  timeline holes         : {s['gap_count']} gaps, "
          f"{s['gaps_us']:.1f} us total, largest {s['largest_gap_us']:.1f} us")
    print(f"  queue bubbles          : {s['queue_bubble_count']} bubbles, "
          f"{s['queue_bubble_us']:.1f} us total")
    if s["compute_counts"]:
        counts = ", ".join(f"{k}={v}" for k, v in s["compute_counts"].items())
        print(f"  device spans           : {counts}")
    if s["per_kernel"]:
        print("\nPer-kernel totals (Dispatch):")
        print(f"  {'kernel':<28} {'count':>6} {'total_us':>10} "
              f"{'avg_us':>10} {'max_us':>10}")
        for k in s["per_kernel"]:
            print(f"  {k['kernel']:<28} {k['count']:>6} "
                  f"{k['total_us']:>10.2f} {k['avg_us']:>10.2f} "
                  f"{k['max_us']:>10.2f}")
    if s["top_dispatches"]:
        print(f"\nTop-{min(top_n, len(s['top_dispatches']))} longest "
              "device spans:")
        for d in s["top_dispatches"]:
            grid = "x".join(str(x) for x in d["grid"] if x is not None) or "?"
            block = "x".join(str(x) for x in d["block"] if x is not None) or "?"
            print(f"  {d['name']:<10} {d['kernel']:<24} "
                  f"{d['duration_us']:>10.2f} us  grid {grid:<10} "
                  f"block {block}")
    if s["command_counts"]:
        print("\nCommand counts:")
        for name, count in s["command_counts"].items():
            print(f"  {name:<32} {count}")
    if s["gaps"]:
        print(f"\nLargest timeline holes (of {s['gap_count']}):")
        for g in s["gaps"]:
            print(f"  +{g['start_us']:>10.1f} us .. {g['end_us']:>10.1f} us  "
                  f"({g['duration_us']:.1f} us)")


def render_html(s, trace_path):
    wall = max(s["wall_time_us"], 1e-9)
    width = 1200
    rows = []
    for e in s["_all_events"]:
        x = (e["ts"] - s["timeline"]["wall_start_us"]) / wall * width
        w = max(e["dur"] / wall * width, 1.5)
        color = "#2f6fed" if e["cat"] == "api" else (
            "#f2994a" if e["name"] in COMPUTE_NAMES else "#9aa0a6")
        title = html.escape(
            f"{e['name']} ({e['cat']}) {e['dur']:.1f} us")
        if e["name"] in COMPUTE_NAMES:
            kernel = e["args"].get("kernel")
            if kernel:
                title += " kernel=" + str(kernel)
            grid = [e["args"].get("gridX"), e["args"].get("gridY"),
                    e["args"].get("gridZ")]
            if all(g is not None for g in grid):
                title += " grid=" + "x".join(str(g) for g in grid)
        rows.append(
            f'<rect x="{x:.2f}" y="0" width="{w:.2f}" height="18" '
            f'fill="{color}" opacity="0.85"><title>{title}</title></rect>')

    kernel_rows = "".join(
        f"<tr><td>{html.escape(k['kernel'])}</td><td>{k['count']}</td>"
        f"<td>{k['total_us']:.2f}</td><td>{k['avg_us']:.2f}</td>"
        f"<td>{k['max_us']:.2f}</td></tr>" for k in s["per_kernel"])
    dispatch_rows = "".join(
        f"<tr><td>{html.escape(d['name'])}</td>"
        f"<td>{html.escape(d['kernel'])}</td>"
        f"<td>{d['duration_us']:.2f}</td>"
        f"<td>{d['start_us']:.1f}</td>"
        f"<td>{html.escape(str(d['grid']))}</td>"
        f"<td>{html.escape(str(d['block']))}</td></tr>"
        for d in s["top_dispatches"])
    command_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"
        for k, v in s["command_counts"].items())
    gap_rows = "".join(
        f"<tr><td>{g['start_us']:.1f}</td><td>{g['end_us']:.1f}</td>"
        f"<td>{g['duration_us']:.1f}</td></tr>" for g in s["gaps"])
    data = {k: v for k, v in s.items() if not k.startswith("_")}
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Aurora Vulkan API trace</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; color: #202124; }}
h1 {{ font-size: 20px; }} h2 {{ font-size: 15px; margin-top: 28px; }}
table {{ border-collapse: collapse; font-size: 13px; }}
th, td {{ border: 1px solid #dadce0; padding: 4px 8px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 16px 0; }}
.card {{ border: 1px solid #dadce0; border-radius: 8px; padding: 10px 14px;
         min-width: 170px; }}
.card .v {{ font-size: 20px; font-weight: 600; }}
.card .k {{ font-size: 11px; color: #5f6368; text-transform: uppercase; }}
.timeline {{ border: 1px solid #dadce0; border-radius: 6px; overflow: hidden; }}
.legend span {{ margin-right: 16px; font-size: 12px; }}
.sw {{ display: inline-block; width: 10px; height: 10px; margin-right: 4px; }}
</style></head><body>
<h1>Aurora Vulkan API trace</h1>
<p style="font-size:12px;color:#5f6368">source: {html.escape(trace_path)}</p>
<div class="cards">
<div class="card"><div class="k">wall</div><div class="v">{s['wall_time_us']:.1f} us</div></div>
<div class="card"><div class="k">GPU busy</div><div class="v">{s['gpu_busy_us']:.1f} us</div></div>
<div class="card"><div class="k">utilization</div><div class="v">{s['gpu_utilization']*100:.1f}%</div></div>
<div class="card"><div class="k">gaps</div><div class="v">{s['gaps_us']:.1f} us</div></div>
<div class="card"><div class="k">queue bubbles</div><div class="v">{s['queue_bubble_us']:.1f} us</div></div>
</div>
<h2>Timeline</h2>
<div class="legend"><span><i class="sw" style="background:#2f6fed"></i>API</span>
<span><i class="sw" style="background:#f2994a"></i>dispatch/draw</span>
<span><i class="sw" style="background:#9aa0a6"></i>other device work</span></div>
<svg class="timeline" width="{width}" height="20" viewBox="0 0 {width} 20">{''.join(rows)}</svg>
<h2>Per-kernel totals</h2>
<table><tr><th>kernel</th><th>count</th><th>total us</th><th>avg us</th><th>max us</th></tr>{kernel_rows}</table>
<h2>Longest dispatches / draws</h2>
<table><tr><th>op</th><th>kernel</th><th>duration us</th><th>start us</th><th>grid</th><th>block</th></tr>{dispatch_rows}</table>
<h2>Timeline holes</h2>
<table><tr><th>start us</th><th>end us</th><th>duration us</th></tr>{gap_rows}</table>
<h2>Command counts</h2>
<table><tr><th>command</th><th>count</th></tr>{command_rows}</table>
<script>const summary = {json.dumps(data)}; // embedded for tooling</script>
</body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Summarise an Aurora Vulkan API trace.")
    ap.add_argument("trace", help="Chrome Trace Event JSON produced by the ICD")
    ap.add_argument("--top", type=int, default=10,
                    help="number of longest dispatches/gaps to list (default 10)")
    ap.add_argument("--json", metavar="PATH",
                    help="write the machine-readable summary to PATH")
    ap.add_argument("--html", metavar="PATH",
                    help="write a self-contained HTML report to PATH")
    args = ap.parse_args(argv)

    try:
        events = load_events(args.trace)
        summary = summarise(events, args.top)
    except ValueError as e:
        return fail(str(e))
    summary["_all_events"] = events

    print_summary(summary, args.top)
    if args.json:
        clean = {k: v for k, v in summary.items() if not k.startswith("_")}
        try:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(clean, f, indent=2, sort_keys=True)
                f.write("\n")
        except OSError as e:
            return fail(f"cannot write '{args.json}': {e}")
    if args.html:
        try:
            with open(args.html, "w", encoding="utf-8") as f:
                f.write(render_html(summary, args.trace))
        except OSError as e:
            return fail(f"cannot write '{args.html}': {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
