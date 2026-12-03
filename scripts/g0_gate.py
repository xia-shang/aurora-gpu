#!/usr/bin/env python3
"""Aurora G0.2 baseline gate driver.

This is the implementation behind ``scripts/run_g0_gate.sh``.  It runs the
bring-up gate matrix on the current revision, records everything needed to
reproduce the run, and writes ``build/g0/<timestamp>/manifest.json``.

The matrix is deliberately conservative:

* nothing is rebuilt unless ``--build`` is given (a tiny GPU-firmware rebuild
  for the MCU test is the one exception; it is cheap and documented in
  ``docs/15-g0-baseline.md``);
* every step has its own timeout and log file under ``build/g0/<timestamp>/``;
* a missing expected artifact is a SKIP with ``--allow-missing-heavy`` and a
  FAIL otherwise (``--strict`` also turns step-level SKIPs into failures);
* an artifact older than the last commit that touched its sources is recorded
  as *stale*.  A no-rebuild run on stale artifacts can still PASS individual
  rows, but the manifest is ``complete: false`` and the gap is stated.

The generated manifest is machine readable; the schema version below is bumped
when a field changes meaning.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "aurora-g0-manifest/1"

# Artifacts the gate knows how to use.  Paths are relative to --build-dir
# except for "gem5_opt", which lives in the source tree.
ARTIFACTS = {
    "sim": {"path": "obj_dir/aurora_sim", "sources": ["hw", "sim", "thirdparty/picorv32"]},
    "vulkan": {"path": "vulkan/CTestTestfile.cmake", "sources": ["sw/vulkan"]},
    "soc_sim": {"path": "soc_obj/aurora_soc_sim", "sources": ["hw", "tests/soc", "sw/soc"]},
    "soc_fw": {"path": "soc/soc_firmware.bin", "sources": ["sw/soc"]},
    "soc_ring": {"path": "soc/soc_ring.bin", "sources": ["sw/soc"]},
    "soc_mmu": {"path": "soc/soc_mmu.bin", "sources": ["sw/soc"]},
    "gpu_fw": {"path": "gpu-fw/gpu_fw.bin", "sources": ["sw/gpu-fw"]},
    "gem5_opt": {"path": None, "sources": ["thirdparty/gem5"]},
}


# ---------------------------------------------------------------------------
# small helpers


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def run(argv, cwd=ROOT, env=None, timeout=60) -> subprocess.CompletedProcess:
    """Run a short diagnostic command without a log file."""
    try:
        return subprocess.run(
            argv, cwd=str(cwd), env=env, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        class _Result:
            returncode = 127
            stdout = f"{type(exc).__name__}: {exc}"
        return _Result


def git(*args: str) -> str | None:
    p = run(["git", *args], timeout=30)
    return p.stdout.strip() if p.returncode == 0 else None


def first_line(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def which_tool(name: str, env: dict) -> str | None:
    return shutil.which(name, path=env.get("PATH"))


# ---------------------------------------------------------------------------
# environment / provenance


def tool_dirs() -> list[Path]:
    return [
        ROOT / ".tools" / "riscv" / "usr" / "bin",
        ROOT / ".tools" / "root" / "usr" / "bin",
        ROOT / ".tools" / "root" / "usr" / "share" / "verilator" / "bin",
        ROOT / ".tools" / "sbt" / "bin",
        ROOT / ".tools" / "bazel",
    ]


def base_env(build_dir: Path, out_dir: Path) -> dict:
    env = os.environ.copy()
    path = [str(p) for p in tool_dirs() if p.is_dir()]
    if path:
        env["PATH"] = ":".join(path + [env.get("PATH", "")])
    java_home = ROOT / ".tools" / "root" / "usr" / "lib" / "jvm" / "java-21-openjdk-amd64"
    if (java_home / "bin" / "java").exists():
        env["JAVA_HOME"] = str(java_home)
        env["PATH"] = f"{java_home / 'bin'}:{env['PATH']}"
    env["ROOT"] = str(ROOT)
    env["BUILD"] = str(build_dir)
    env["OUT"] = str(out_dir)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "sw"), str(ROOT / "tests"), env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
    env["G0_PYTHON"] = sys.executable
    env["JOBS"] = "2"
    env["AURORA_VMEM_KB"] = "28000000"
    for key, rel in (("SIM", "obj_dir/aurora_sim"),
                     ("SOC_SIM", "soc_obj/aurora_soc_sim"),
                     ("VULKAN_DIR", "vulkan"),
                     ("GPU_FW", "gpu-fw/gpu_fw.bin")):
        env[key] = str(build_dir / rel)
    env["GEM5_OPT"] = str(ROOT / "thirdparty/gem5/build/RISCV/gem5.opt")
    return env


def artifact_meta(build_dir: Path, key: str, commit_time: int | None, env: dict) -> dict:
    spec = ARTIFACTS[key]
    if key == "gem5_opt":
        path = ROOT / "thirdparty/gem5/build/RISCV/gem5.opt"
    else:
        path = build_dir / spec["path"]
    info = {
        "key": key,
        "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "exists": path.exists(),
        "size_bytes": None,
        "mtime_utc": None,
        "symlink": None,
        "resolved": None,
        "sha256": None,
        "stale": False,
        "stale_against": None,
    }
    if path.is_symlink():
        info["symlink"] = os.readlink(path)
        info["resolved"] = str(Path(os.path.realpath(path)))
    elif os.path.realpath(path) != str(path):
        # A parent directory can be a symlink (for example a worktree that
        # reuses the main checkout's build directory).
        info["resolved"] = os.path.realpath(path)
    if not path.exists():
        return info
    st = path.stat()
    info["size_bytes"] = st.st_size
    info["mtime_utc"] = iso(dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc))
    if st.st_size <= 64 * 1024 * 1024:
        try:
            info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            pass
    sources = spec["sources"]
    last = git("log", "-1", "--format=%H %ct", "--", *sources)
    if last:
        sha, cts = last.split()[:2]
        info["stale_against"] = {"sha": sha, "commit_mtime_utc": iso(
            dt.datetime.fromtimestamp(int(cts), dt.timezone.utc))}
        info["stale"] = st.st_mtime < int(cts)
    return info


def collect_tools(env: dict) -> dict:
    tools: dict[str, object] = {}

    def record(name, argv, parse=None, timeout=60, env_override=None):
        exe = which_tool(argv[0], env)
        entry = {"command": " ".join(argv), "path": exe}
        if not exe:
            entry["available"] = False
            tools[name] = entry
            return
        p = run([exe, *argv[1:]], env=env_override or env, timeout=timeout)
        entry["exit_code"] = p.returncode
        out = p.stdout
        entry["output"] = out.strip().splitlines()[:6]
        entry["version"] = parse(out) if parse else (first_line(out) if p.returncode == 0 else None)
        entry["available"] = p.returncode == 0
        tools[name] = entry

    record("java", ["java", "-version"], lambda s: next(
        (m.group(1) for m in re.finditer(r'version "([^"]+)"', s)), None))
    sbt_env = env.copy()
    sbt_home = ROOT / ".tools" / "home"
    try:
        sbt_home.mkdir(parents=True, exist_ok=True)
        sbt_env["HOME"] = str(sbt_home)
        sbt_env["COURSIER_CACHE"] = str(ROOT / ".tools" / "coursier")
        sbt_env["XDG_CACHE_HOME"] = str(ROOT / ".tools" / "cache")
        sbt_env["XDG_RUNTIME_DIR"] = str(ROOT / ".tools" / "run")
    except OSError:
        pass
    record("sbt", ["sbt", "--script-version"], lambda s: next(
        (m.group(1) for m in re.finditer(r"^\s*(\d+\.\d+\.\d+)\s*$", s, re.M)), None),
        timeout=180, env_override=sbt_env)
    record("verilator", ["verilator", "--version"], lambda s: first_line(s) or None)
    record("bazel", ["bazel", "version"], lambda s: next(
        (m.group(1) for m in re.finditer(r"Build label: (\S+)", s)), None), timeout=90)
    record("cmake", ["cmake", "--version"], lambda s: first_line(s) or None)
    record("gcc", ["gcc", "--version"], lambda s: first_line(s) or None)
    record("gxx", ["g++", "--version"], lambda s: first_line(s) or None)
    record("riscv_gcc", ["riscv64-unknown-elf-gcc", "--version"],
           lambda s: first_line(s) or None)

    # sbt may be unavailable but the pinned version is still knowable.
    props = ROOT / "hw/project/build.properties"
    if props.exists():
        m = re.search(r"sbt\.version\s*=\s*(\S+)", props.read_text())
        if m:
            tools.setdefault("sbt", {})["declared"] = m.group(1)
    bzl = ROOT / ".bazelversion"
    if bzl.exists() and not tools.get("bazel", {}).get("available"):
        tools.setdefault("bazel", {})["declared"] = bzl.read_text().strip()

    chisel = None
    build_sbt = ROOT / "hw/build.sbt"
    if build_sbt.exists():
        m = re.search(r'chiselVersion\s*=\s*"([^"]+)"', build_sbt.read_text())
        chisel = m.group(1) if m else None
    tools["chisel"] = {"declared": chisel}

    gem5 = ROOT / "thirdparty/gem5"
    if (gem5 / ".git").exists():
        tools["gem5"] = {"commit": git("-C", str(gem5), "rev-parse", "HEAD")}
    else:
        status = git("submodule", "status", "thirdparty/gem5")
        tools["gem5"] = {"commit": (status or "").strip().split()[
            0].lstrip("-+") or None, "checked_out": bool(status and not status.startswith("-"))}
    tools["python"] = {"version": platform.python_version(), "path": sys.executable}
    return tools


def collect_revision() -> dict:
    sha = git("rev-parse", "HEAD") or ""
    commit_time = int(git("log", "-1", "--format=%ct") or "0")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    dirty_lines = [line for line in (git("status", "--porcelain") or "").splitlines()]
    submodules = []
    for line in (git("submodule", "status", "--recursive") or "").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            prefix = line[0] if line[:1] in " +-U" else "?"
            submodules.append({"state": "ok" if prefix == " " else prefix,
                               "sha": parts[0].lstrip("+-U"),
                               "path": parts[1], "checked_out": prefix != "-"})
    describe = git("describe", "--always", "--dirty")
    return {
        "sha": sha,
        "short_sha": sha[:12],
        "branch": branch,
        "describe": describe,
        "dirty": bool(dirty_lines),
        "dirty_files": dirty_lines[:50],
        "head_commit_utc": iso(dt.datetime.fromtimestamp(commit_time, dt.timezone.utc)),
        "head_commit_ts": commit_time,
        "submodules": submodules,
    }


def collect_host() -> dict:
    os_release = {}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                os_release[k] = v.strip().strip('"')
    except OSError:
        pass
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ram_gib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gib = round(int(line.split()[1]) / (1024 * 1024), 2)
                break
    except OSError:
        pass
    return {
        "hostname": socket.gethostname(),
        "kernel": platform.release(),
        "os": os_release.get("PRETTY_NAME", platform.platform()),
        "cpu_model": cpu,
        "nproc": os.cpu_count(),
        "ram_gib": ram_gib,
    }


def collect_config() -> dict:
    def parse(path: Path, names: tuple[str, ...]) -> dict:
        out = {}
        try:
            text = path.read_text()
        except OSError:
            return out
        for name in names:
            m = re.search(rf"\b{name}\s*=\s*([A-Za-z0-9_.]+)", text)
            if m:
                value = m.group(1)
                out[name] = (value == "true") if value in ("true", "false") else (
                    int(value) if value.isdigit() else value)
        return out

    return {
        "gpu_sim": parse(ROOT / "hw/src/main/scala/aurora/Generator.scala",
                         ("numCU", "warpsPerCU", "useMMA", "useMmu")),
        "soc_sim": parse(ROOT / "hw/src/main/scala/aurora/SoCGen.scala",
                         ("numCU", "warpsPerCU", "useMMA", "useMmu")),
    }


# ---------------------------------------------------------------------------
# step machinery

class Step:
    def __init__(self, key, title, cmd, *, requires=(), tools=(),
                 timeout=600, kind="core", parse=(), collect=(), note=None,
                 skip_markers=()):
        self.key = key
        self.title = title
        self.cmd = cmd
        self.requires = list(requires)
        self.tools = list(tools)
        self.timeout = timeout
        self.kind = kind
        self.parse = list(parse)
        self.collect = list(collect)
        self.note = note
        self.skip_markers = list(skip_markers)


def parse_counts(spec, text: str) -> dict:
    counts = {}
    for name, pattern, conv in spec:
        m = re.search(pattern, text)
        if m:
            try:
                counts[name] = conv(m.group(1))
            except (TypeError, ValueError):
                counts[name] = m.group(1)
    return counts


def run_step(step: Step, ctx: dict) -> dict:
    env = ctx["env"]
    out_dir = ctx["out_dir"]
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{ctx['seq']:02d}-{step.key}.log"
    entry = {
        "id": step.key,
        "title": step.title,
        "kind": step.kind,
        "status": "SKIP",
        "command": step.cmd,
        "timeout_s": step.timeout,
        "started_utc": None,
        "finished_utc": None,
        "duration_s": None,
        "exit_code": None,
        "log": str(log_path.relative_to(out_dir)),
        "counts": {},
        "reason": None,
        "notes": [],
        "artifacts": [],
    }
    started = utc_now()
    entry["started_utc"] = iso(started)
    t0 = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"# step: {step.key}\n# command: {step.cmd}\n")
        log.write(f"# cwd: {ROOT}\n# timeout_s: {step.timeout}\n")
        log.write(f"# started: {entry['started_utc']}\n\n")
        log.flush()
        prefix = ""
        if step.kind == "build":
            prefix = ('ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true\n')
        proc = subprocess.Popen(
            ["bash", "-c", "set -o pipefail\n" + prefix + step.cmd],
            cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, text=True,
        )
        timed_out = False
        try:
            rc = proc.wait(timeout=step.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = proc.wait()
            log.write(f"\n[G0] TIMEOUT after {step.timeout}s; process group killed\n")
        duration = round(time.monotonic() - t0, 2)
        log.write(f"\n[G0] exit={rc} duration={duration}s\n")

    entry["duration_s"] = duration
    entry["finished_utc"] = iso(utc_now())
    entry["exit_code"] = rc
    text = log_path.read_text(errors="replace")[-2_000_000:]
    entry["counts"] = parse_counts(step.parse, text)
    if step.note:
        for name, pattern in step.note:
            m = re.search(pattern, text)
            if m:
                entry["notes"].append(f"{name}={m.group(1)}")

    # Copy referenced outputs into the run directory so the manifest is
    # self-contained even if build/ is cleaned later.
    artifact_dir = out_dir / "artifacts"
    for pattern in step.collect:
        for src in sorted(ROOT.glob(pattern)):
            if not src.is_file():
                continue
            artifact_dir.mkdir(parents=True, exist_ok=True)
            dst = artifact_dir / src.name
            try:
                shutil.copy2(src, dst)
                entry["artifacts"].append(str(dst.relative_to(out_dir)))
            except OSError:
                pass

    if timed_out:
        entry["status"] = "FAIL"
        entry["reason"] = f"timeout after {step.timeout}s"
    elif rc == 0:
        marker = next((m for m in step.skip_markers if m in text), None)
        if marker:
            entry["status"] = "SKIP"
            reason_lines = [line.strip() for line in text.splitlines()
                            if marker in line and "SKIP" in line.upper()]
            entry["reason"] = reason_lines[-1] if reason_lines else marker
        else:
            entry["status"] = "PASS"
    else:
        entry["status"] = "FAIL"
        entry["reason"] = f"exit code {rc}"
    return entry


def skip_entry(step: Step, ctx: dict, reason: str) -> dict:
    return {
        "id": step.key,
        "title": step.title,
        "kind": step.kind,
        "status": "SKIP",
        "command": step.cmd,
        "timeout_s": step.timeout,
        "started_utc": None,
        "finished_utc": None,
        "duration_s": None,
        "exit_code": None,
        "log": None,
        "counts": {},
        "reason": reason,
        "notes": [],
        "artifacts": [],
    }


# ---------------------------------------------------------------------------
# matrix definition


def build_steps(riscv_available: bool) -> list[Step]:
    py = '"$G0_PYTHON"'
    return [
        Step("build-gpu-fw", "Build the RV32I GPU firmware",
             '"$ROOT/scripts/build_gpu_fw.sh"',
             timeout=300, kind="build"),
        Step("build-rtl-sim", "Elaborate RTL + build the Verilator model (serial, 28 GB cap)",
             '"$ROOT/scripts/build_sim.sh"', timeout=5400, kind="build"),
        Step("build-soc", "Build the SoC Verilator model",
             '"$ROOT/scripts/build_soc.sh"', timeout=5400, kind="build"),
        Step("build-vulkan", "Configure and build the Vulkan ICD / CTest entries",
             'cmake -S sw/vulkan -B "$BUILD/vulkan" -DCMAKE_BUILD_TYPE=Release && '
             'cmake --build "$BUILD/vulkan" -j "${JOBS:-2}"',
             timeout=3600, kind="build"),
        # The gate steps below are *not* built unless --build was passed.
        Step("python-suite", "Python assembler/emulator/model suite",
             f'{py} -m unittest discover -s tests',
             timeout=900,
             parse=(("tests", r"Ran (\d+) tests", int),
                    ("skipped", r"OK \(skipped=(\d+)\)", int),
                    ("failures", r"failures=(\d+)", int),
                    ("errors", r"errors=(\d+)", int)),
             note=(("python_seconds", r"Ran \d+ tests in ([\d.]+)s"),)),
        Step("vulkan-ctest", "Vulkan ICD CTest suite",
             'ctest --test-dir "$BUILD/vulkan" --output-on-failure',
             requires=("vulkan",), tools=("ctest",), timeout=1800,
             parse=(("total", r"out of (\d+)\n", int),
                    ("percent_passed", r"(\d+)% tests passed", int),
                    ("failed", r"(\d+) tests failed out of", int),
                    ("secs", r"Total Test time \(real\) = ([\d.]+)", float))),
        Step("libaurora-unit", "libaurora mock unit tests",
             'make -C sw/libaurora test-unit',
             tools=("make", "gcc"), timeout=300,
             parse=(("checks", r"PASS \((\d+) checks\)", int),)),
        Step("libaurora-integration", "libaurora vecadd integration test",
             'make -C sw/libaurora test-integration SIM="$SIM"',
             requires=("sim",), tools=("make", "gcc"), timeout=900,
             parse=(("checks", r"PASS \((\d+) checks\)", int),
                    ("skipped", r"integration test skipped", int))),
        Step("rtl-vecadd", "RTL system smoke: vecadd",
             f'''set -e
{py} -m aurora_asm.assembler tests/programs/vecadd.s -o "$OUT/vecadd.hex" --bin "$OUT/vecadd.bin" --image "$OUT/vecadd.img"
"$SIM" --image "$OUT/vecadd.img" --grid 1 --block 32 --max-cycles 200000 --dump "$OUT/vecadd.out" --dump-addr 0x2000 --dump-size 128
{py} - "$OUT/vecadd.out" <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read()
if len(data) != 128:
    raise SystemExit(f"FAIL vecadd: dump {{len(data)}} != 128")
got = list(struct.unpack("<32I", data))
if got != list(range(32)):
    raise SystemExit(f"FAIL vecadd: C = {{got}}")
print("PASS vecadd: 32/32 words")
PY''',
             requires=("sim",), timeout=600,
             parse=(("words", r"PASS vecadd: (\d+)/32 words", int),
                    ("cycles", r"cycles=(\d+)", int))),
        Step("rtl-atomics", "RTL atomics differential (ATOM/ATOMS/RED/CAS)",
             f'{py} tests/run_atomics_sim.py --sim "$SIM"',
             requires=("sim",), timeout=900,
             parse=(("words", r"PASS atomic_sum: (\d+) words", int),
                    ("cycles", r"RTL cycles=(\d+)", int))),
        Step("rtl-coalesce", "RTL lane coalescer A/B test (7 kernels)",
             f'{py} tests/run_coalesce_sim.py --sim "$SIM"',
             requires=("sim",), timeout=1200,
             parse=(("kernels", r"PASS coalescer: (\d+) kernels", int),)),
        Step("rtl-mcu", "GPU MCU firmware system test (boot, CP, preemption, IRQ)",
             f'{py} tests/run_gpu_mcu_sim.py --sim "$SIM"' + (
                 '' if riscv_available else ' --skip-build'),
             requires=("sim",), timeout=900,
             parse=(("stages", r"PASS: GPU MCU firmware test \((\d+) stages\)", int),
                    ("cycles", r"mcu-test: (\d+) cycles", int)),
             skip_markers=("SKIP:",)),
        Step("rtl-triangle", "RTL graphics pipeline: triangle + depth/blend",
             f'{py} tests/graphics/run_triangle.py --max-cycles 500000',
             requires=("sim",), timeout=2400, kind="slow",
             parse=(("pixels", r"all (\d+) RGB pixels match", int),),
             collect=("build/triangle.png", "build/triangle_depth.png")),
        Step("rtl-cube", "RTL graphics pipeline: cube",
             f'{py} tests/graphics/run_cube.py --max-cycles 500000',
             requires=("sim",), timeout=2400, kind="slow",
             parse=(("pixels", r"all (\d+) RGB pixels match", int),),
             collect=("build/rtl_cube.png",)),
        Step("soc-default", "SoC RTL: CPU+GPU vecadd (MMU off, identity)",
             '"$SOC_SIM" --max-cycles 60000000 --firmware "$BUILD/soc/soc_firmware.bin"',
             requires=("soc_sim", "soc_fw"), timeout=900,
             parse=(("cycles", r"cycles=(\d+)", int),)),
        Step("soc-ring", "SoC RTL: CP ring vecadd",
             '"$SOC_SIM" --ring --max-cycles 60000000 --firmware "$BUILD/soc/soc_ring.bin"',
             requires=("soc_sim", "soc_ring"), timeout=900,
             parse=(("cycles", r"cycles=(\d+)", int),)),
        Step("soc-mmu", "SoC RTL: Sv39 MMU vecadd + fault test",
             '"$SOC_SIM" --mmu --max-cycles 60000000 --firmware "$BUILD/soc/soc_mmu.bin"',
             requires=("soc_sim", "soc_mmu"), timeout=900,
             parse=(("cycles", r"cycles=(\d+)", int),)),
        Step("gem5-arch-gate", "gem5 architecture gate L0 (9 golden vectors)",
             'OUTDIR="$OUT/gem5" "$ROOT/thirdparty/aurora-gem5/tests/run_arch_gate.sh"',
             requires=("gem5_opt",), tools=("riscv64-unknown-elf-gcc",), timeout=2400,
             parse=(("vectors", r"GATE PASS all \((\d+) vectors\)", int),)),
    ]


# ---------------------------------------------------------------------------
# main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Run the Aurora G0.2 gate matrix and write a manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--build", action="store_true",
                    help="rebuild the RTL sim, SoC sim, GPU firmware and Vulkan "
                         "ICD serially (JOBS=2, 28 GB virtual-memory cap) before "
                         "running the gates")
    ap.add_argument("--allow-missing-heavy", action="store_true",
                    help="missing artifacts/tools are SKIPs instead of failures")
    ap.add_argument("--strict", action="store_true",
                    help="any step-level SKIP fails the run (implies no missing "
                         "heavy artifacts and no --skip-slow)")
    ap.add_argument("--skip-slow", action="store_true",
                    help="skip the two RTL graphics demos (about 15 min each on "
                         "the current model)")
    ap.add_argument("--build-dir", default=str(ROOT / "build"),
                    help="directory containing the built artifacts")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default build/g0/<UTC timestamp>)")
    ap.add_argument("--only", default=None,
                    help="comma-separated step ids to run (build steps still run "
                         "only with --build)")
    args = ap.parse_args(argv)

    if args.strict:
        args.allow_missing_heavy = True  # strict decides the verdict instead
        args.skip_slow = False

    build_dir = Path(args.build_dir).resolve()
    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else build_dir / "g0" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    env = base_env(build_dir, out_dir)

    started = utc_now()
    revision = collect_revision()
    tools = collect_tools(env)
    host = collect_host()
    config = collect_config()

    # A GPU-firmware rebuild for the MCU test is cheap enough to do by default;
    # it is the only build the gate performs without --build.
    riscv = which_tool("riscv64-unknown-elf-gcc", env)
    if riscv:
        env["RISCV"] = str(Path(riscv).parent)

    artifacts = {
        key: artifact_meta(build_dir, key, revision["head_commit_ts"], env)
        for key in ARTIFACTS
    }

    steps = build_steps(riscv is not None)
    only = {s.strip() for s in args.only.split(",")} if args.only else None
    entries: list[dict] = []
    notes: list[str] = []
    seq = 0

    # --build: run the build steps first, serially, and record them.
    if args.build:
        if not (ROOT / ".tools").is_dir():
            print("error: --build needs the pinned toolchain under .tools/", file=sys.stderr)
        for step in [s for s in steps if s.kind == "build"]:
            if only and step.key not in only:
                continue
            seq += 1
            print(f"[g0] build: {step.title}", flush=True)
            entry = run_step(step, {"env": env, "out_dir": out_dir, "seq": seq})
            entries.append(entry)
            print(f"[g0]   {entry['status']} ({entry['duration_s']}s)", flush=True)
        # Refresh artifact metadata after the builds.
        artifacts = {
            key: artifact_meta(build_dir, key, revision["head_commit_ts"], env)
            for key in ARTIFACTS
        }

    gate_steps = [s for s in steps if s.kind != "build"]
    for step in gate_steps:
        if only and step.key not in only:
            entries.append(skip_entry(step, {"out_dir": out_dir}, "not selected by --only"))
            continue
        if step.kind == "slow" and args.skip_slow:
            entries.append(skip_entry(
                step, {}, "slow RTL graphics demo (~15 min each); rerun without --skip-slow"))
            continue
        missing = [k for k in step.requires if not artifacts[k]["exists"]]
        missing_tools = [t for t in step.tools if not which_tool(t, env)]
        if missing or missing_tools:
            detail = []
            for key in missing:
                detail.append(f"missing artifact {key} ({artifacts[key]['path']})")
            for tool in missing_tools:
                detail.append(f"missing tool {tool}")
            reason = "; ".join(detail)
            if args.allow_missing_heavy:
                entries.append(skip_entry(step, {}, reason))
                print(f"[g0] SKIP {step.key}: {reason}", flush=True)
            else:
                entry = skip_entry(step, {}, reason)
                entry["status"] = "FAIL"
                entries.append(entry)
                print(f"[g0] FAIL {step.key}: {reason}", flush=True)
            continue
        if step.kind == "slow":
            print(f"[g0] running {step.key} (this can take ~15 min)", flush=True)
        else:
            print(f"[g0] running {step.key}", flush=True)
        seq += 1
        entry = run_step(step, {"env": env, "out_dir": out_dir, "seq": seq})
        entries.append(entry)
        print(f"[g0]   {entry['status']} ({entry['duration_s']}s"
              + (f", {entry['reason']})" if entry["reason"] else ")"), flush=True)

    if args.strict:
        for entry in entries:
            if entry["status"] == "SKIP":
                entry["status"] = "FAIL"
                entry["reason"] = "strict: " + (entry["reason"] or "step skipped")

    passed = sum(1 for e in entries if e["status"] == "PASS")
    failed = sum(1 for e in entries if e["status"] == "FAIL")
    skipped = sum(1 for e in entries if e["status"] == "SKIP")
    verdict = "PASS" if failed == 0 else "FAIL"

    # Completion means a full matrix on fresh artifacts: no skips, no failures
    # and no used artifact that predates the sources it was built from.
    status_by_id = {entry["id"]: entry["status"] for entry in entries}
    used = {key for step in gate_steps
            for key in step.requires
            if status_by_id.get(step.key) in ("PASS", "FAIL")}
    stale_used = [artifacts[k] for k in used if artifacts[k]["stale"]]
    complete = (verdict == "PASS" and skipped == 0 and not stale_used)

    gaps: list[str] = []
    if not complete:
        if verdict == "FAIL":
            gaps.append("gate matrix has failing rows")
        if skipped:
            gaps.append(f"{skipped} step(s) skipped; see per-step reasons")
        for info in stale_used:
            gaps.append(
                f"artifact {info['key']} ({info['path']}) predates the last commit "
                f"touching its sources ({info['stale_against']['sha'][:12]}, "
                f"{info['stale_against']['commit_mtime_utc']}); rerun with --build"
            )
    if revision["dirty"]:
        gaps.append(f"worktree dirty at run time ({len(revision['dirty_files'])} entries)")
    unchecked = [s["path"] for s in revision["submodules"] if not s["checked_out"]]
    if unchecked:
        gaps.append("submodule(s) not checked out: " + ", ".join(unchecked))

    manifest = {
        "schema": SCHEMA,
        "tool": "scripts/run_g0_gate.sh",
        "driver": "scripts/g0_gate.py",
        "started_utc": iso(started),
        "finished_utc": iso(utc_now()),
        "duration_s": round((utc_now() - started).total_seconds(), 2),
        "verdict": verdict,
        "complete": complete,
        "mode": {
            "build": args.build,
            "allow_missing_heavy": args.allow_missing_heavy,
            "strict": args.strict,
            "skip_slow": args.skip_slow,
            "build_dir": str(build_dir),
            "only": sorted(only) if only else None,
        },
        "revision": revision,
        "host": host,
        "tools": tools,
        "config": config,
        "artifacts": artifacts,
        "steps": entries,
        "summary": {"pass": passed, "fail": failed, "skip": skipped,
                    "total": len(entries)},
        "gaps": gaps,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print()
    print(f"revision  : {revision['short_sha']} ({revision['branch']}, "
          f"dirty={'yes' if revision['dirty'] else 'no'})")
    for e in entries:
        extra = f"  [{e['reason']}]" if e["reason"] else ""
        print(f"{e['status']:4s} {e['id']:24s} {str(e['duration_s'] or '-'):>8s}s{extra}")
    print(f"summary   : pass={passed} fail={failed} skip={skipped} total={len(entries)}")
    print(f"verdict   : {verdict} (complete={str(complete).lower()})")
    print(f"manifest  : {manifest_path}")
    if gaps:
        print("gaps:")
        for gap in gaps:
            print(f"  - {gap}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
