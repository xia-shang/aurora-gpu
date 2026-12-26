#!/usr/bin/env python3
"""Aurora dEQP-VK subset harness (V5, Vulkan 1.3 graphics + general compute).

This runner owns the *tracked* CTS selection in ``tests/cts/cases.txt`` and
executes it against a user-supplied, pinned ``deqp-vk`` binary.  The binary is
never vendored or downloaded.  It is located with ``--deqp`` or the
``DEQP_VK_BIN`` environment variable; when neither resolves to an executable
the runner reports ``SKIP`` and exits 77.  A skip is not a pass.

The runner is deliberately independent of a real CTS binary so the parsing and
policy can be proven with ``tests/cts/fake_deqp.py`` and
``tests/cts/test_run_cts.py``.  It parses dEQP's per-case result lines
(``Test case '...'..Pass`` and the older result-on-the-next-line form), the
``Test run totals`` summary, and validation-layer errors.  It writes a
machine-readable report (``aurora-cts-report/1``) next to the raw dEQP log.

Exit codes: 0 = PASS, 1 = FAIL, 2 = harness/configuration error, 77 = SKIP.

Policy (see docs/17-conformance.md section 3):

* an unexplained failure is a FAIL;
* a tracked case that does not run is a FAIL (the pinned build does not match
  the tracked list);
* a NotSupported or QualityWarning result on a tracked case is a FAIL unless
  it is listed in the expected-failure file (tracked cases are selected from
  advertised features, not from "whatever the driver supports");
* expected failures must carry a reason, an owner, an issue/decision id and
  an expiry; an expired entry is a FAIL;
* an expected failure that unexpectedly passes is reported; ``--strict``
  turns it into a failure (the entry has gone stale);
* a validation-layer error is a FAIL.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

SCHEMA = "aurora-cts-report/1"
ROOT = Path(__file__).resolve().parents[2]
# The tracked milestone defaults to Vulkan 1.1; later milestones remain
# available through explicit --api-version/--cases selection.
DEFAULT_API_VERSION = "1.1"
SUPPORTED_API_VERSIONS = ("1.0", "1.1", "1.2", "1.3")
DEFAULT_CASES = ROOT / "tests" / "cts" / "cases.txt"
CASES_VK11 = ROOT / "tests" / "cts" / "cases-vk11.txt"
CASES_VK13 = ROOT / "tests" / "cts" / "cases-vk13.txt"
DEFAULT_EXPECTED = ROOT / "docs" / "conformance" / "expected-failures.txt"
DEFAULT_ICD = ROOT / "build" / "vulkan" / "aurora_icd.x86_64.json"
DEFAULT_SIM = ROOT / "build" / "obj_dir" / "aurora_sim"
EXTERNAL_DEQP = (
    ROOT / "external" / "vk-gl-cts" / "build" / "external" / "vulkancts"
    / "modules" / "vulkan" / "deqp-vk"
)
FORBIDDEN = ("cooperative_matrix", ".tensor.", "tensor_", "_tensor")
# Match a standalone lower-case mma token without rejecting ordinary words
# such as "command"/"commands" in command-buffer/copy_commands2 case names.
FORBIDDEN_MMA = re.compile(r"(?<![A-Za-z0-9])mma(?![A-Za-z0-9])")


def forbidden_case(name: str) -> bool:
    return any(token in name for token in FORBIDDEN) or bool(
        FORBIDDEN_MMA.search(name))
STATUSES = (
    "Pass", "Fail", "NotSupported", "QualityWarning", "CompatibilityWarning",
    "InternalError", "Timeout", "Crash", "ResourceError",
)
PASS_STATUS = "Pass"
FAIL_STATUSES = set(STATUSES) - {PASS_STATUS}
EXIT_PASS, EXIT_FAIL, EXIT_ERROR, EXIT_SKIP = 0, 1, 2, 77


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_sha256(value: str | None) -> str | None:
    """Validate an optional operator pin for the supplied dEQP binary."""
    if value is None:
        return None
    pin = value.strip().lower()
    if not pin:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise HarnessError(
            "pinned deqp-vk SHA-256 must be exactly 64 hex characters")
    return pin


class HarnessError(Exception):
    """A tracked-file or configuration problem; reported as exit 2."""


# ---------------------------------------------------------------------------
# tracked inputs


def parse_cases(path: Path) -> tuple[list[dict], dict]:
    """Parse the sectioned tracked-case file.

    ``[host]`` selects the RefBackend (AURORA_VK_BACKEND unset) and ``[sim]``
    selects the RTL SimBackend.  Blank lines and ``#`` comments are ignored.
    """
    if not path.is_file():
        raise HarnessError(f"tracked case file not found: {path}")
    cases: list[dict] = []
    seen: set[tuple[str, str]] = set()
    section = None
    counts = {"host": 0, "sim": 0}
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            if section not in ("host", "sim"):
                raise HarnessError(f"{path}:{lineno}: unknown section [{section}]")
            continue
        if section is None:
            raise HarnessError(f"{path}:{lineno}: case outside a [host]/[sim] section")
        if not line.startswith("dEQP-VK."):
            raise HarnessError(f"{path}:{lineno}: not a dEQP-VK case: {line!r}")
        if forbidden_case(line):
            raise HarnessError(
                f"{path}:{lineno}: tensor/cooperative-matrix case is out of scope: {line}")
        if (section, line) in seen:
            raise HarnessError(
                f"{path}:{lineno}: duplicate {section} case {line}")
        seen.add((section, line))
        cases.append({"name": line, "backend": section, "line": lineno})
        counts[section] += 1
    if not cases:
        raise HarnessError(f"{path}: no tracked cases")
    return cases, counts


def parse_expected(path: Path) -> list[dict]:
    """Parse ``pattern | reason | owner | issue | expiry`` entries."""
    if not path.is_file():
        raise HarnessError(f"expected-failure file not found: {path}")
    entries: list[dict] = []
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = [f.strip() for f in line.split("|")]
        if len(fields) != 5:
            raise HarnessError(
                f"{path}:{lineno}: expected 5 fields "
                f"<pattern> | <reason> | <owner> | <issue> | <expiry>, got {len(fields)}")
        pattern, reason, owner, issue, expiry = fields
        if not pattern.startswith("dEQP-VK."):
            raise HarnessError(f"{path}:{lineno}: pattern must start with dEQP-VK.")
        if pattern in ("*", "dEQP-VK.*"):
            raise HarnessError(f"{path}:{lineno}: unbounded wildcard is not allowed")
        for name, value in (("reason", reason), ("owner", owner),
                            ("issue", issue), ("expiry", expiry)):
            if not value or value.lower() in ("none", "n/a", "tbd", "never"):
                raise HarnessError(f"{path}:{lineno}: missing {name}")
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", expiry)
        if m:
            try:
                when = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError as exc:
                raise HarnessError(f"{path}:{lineno}: bad expiry: {exc}") from exc
            if when < dt.datetime.now(dt.timezone.utc).date():
                raise HarnessError(f"{path}:{lineno}: expected failure expired on {expiry}")
        entries.append({
            "pattern": pattern,
            "reason": reason,
            "owner": owner,
            "issue": issue,
            "expiry": expiry,
            "line": lineno,
            "matched": [],
        })
    return entries


# ---------------------------------------------------------------------------
# dEQP execution and parsing


def normalize_api_version(value: str) -> str:
    v = value.strip()
    if v not in SUPPORTED_API_VERSIONS:
        raise argparse.ArgumentTypeError(
            f"unsupported Vulkan API version {value!r}; expected one of "
            + ", ".join(SUPPORTED_API_VERSIONS))
    return v


def default_cases_for(api_version: str) -> Path:
    if api_version == "1.3" and CASES_VK13.is_file():
        return CASES_VK13
    return DEFAULT_CASES


def resolve_deqp(explicit: str | None) -> Path | None:
    # An explicit path or DEQP_VK_BIN is authoritative: a typo must be a SKIP
    # for that path, not a silent fallback to a different CTS build.
    if explicit:
        candidates = [explicit]
    elif os.environ.get("DEQP_VK_BIN"):
        candidates = [os.environ["DEQP_VK_BIN"]]
    else:
        candidates = [str(EXTERNAL_DEQP)]
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    return None


CASE_RE = re.compile(r"^Test case '([^']+)'\.\.(.*)$")
SUMMARY_RE = re.compile(
    r"Test run totals:.*?Passed:\s*(\d+)/(\d+).*?"
    r"Failed:\s*(\d+)/(\d+).*?"
    r"(?:Not supported|NotSupported):\s*(\d+)/(\d+).*?"
    r"(?:Quality warnings|Warnings|QualityWarning):\s*(\d+)/(\d+)",
    re.IGNORECASE | re.DOTALL,
)
VALIDATION_RE = re.compile(r"(?i)\bvalidation error\b|VUID-")


def parse_results(text: str) -> tuple[dict[str, str], dict, list[str], list[str]]:
    """Return per-case status, summary counts, validation and parse errors."""
    results: dict[str, str] = {}
    order: list[str] = []
    parse_errors: list[str] = []
    lines = text.splitlines()
    pending: str | None = None
    for line in lines:
        stripped = line.strip()
        m = CASE_RE.match(stripped)
        if m:
            name, rest = m.group(1), m.group(2).strip()
            pending = name
            if name not in order:
                order.append(name)
            status = next((s for s in STATUSES
                           if rest == s or rest.startswith(s + " ")), None)
            if status:
                if name in results and results[name] != status:
                    parse_errors.append(
                        f"conflicting result for {name}: "
                        f"{results[name]} -> {status}")
                elif name in results:
                    parse_errors.append(f"duplicate result line for {name}: {status}")
                results[name] = status
                pending = None
            continue
        if pending is not None:
            status = next((s for s in STATUSES
                           if stripped == s or stripped.startswith(s + " ")), None)
            if status:
                if pending in results and results[pending] != status:
                    parse_errors.append(
                        f"conflicting result for {pending}: "
                        f"{results[pending]} -> {status}")
                elif pending in results:
                    parse_errors.append(
                        f"duplicate result line for {pending}: {status}")
                results[pending] = status
                pending = None
    summary = {"raw": None, "passed": None, "total": None,
               "failed": None, "not_supported": None, "warnings": None}
    sm = SUMMARY_RE.search(text)
    if sm:
        summary.update({
            "raw": sm.group(0).replace("\n", " "),
            "passed": int(sm.group(1)),
            "total": int(sm.group(2)),
            "failed": int(sm.group(3)),
            "not_supported": int(sm.group(5)),
            "warnings": int(sm.group(7)),
        })
    validation = [line.strip() for line in lines if VALIDATION_RE.search(line)]
    # Preserve first-seen order for the report.
    results = {name: results[name] for name in order if name in results}
    return results, summary, validation, parse_errors


def build_caselist_trie(names: list[str]) -> str:
    """Serialize exact dEQP case names into the dEQP caselist trie format.

    dEQP-VK 1.3.9.2 rejects repeated --deqp-case options; --deqp-caselist-file
    accepts a nested trie such as {dEQP-VK{api{info{...}}}} for the same set.
    """
    root: dict[str, dict] = {}
    for name in names:
        node = root
        for segment in name.split("."):
            node = node.setdefault(segment, {})
    def serialize(node: dict[str, dict]) -> str:
        parts = []
        for key in sorted(node):
            child = node[key]
            parts.append(key + serialize(child) if child else key)
        return "{" + ",".join(parts) + "}"
    return serialize(root)


def run_backend(deqp: Path, names: list[str], backend: str, out_dir: Path,
                icd: Path | None, sim: Path | None, timeout: int,
                extra_args: list[str], api_version: str) -> dict:
    env = os.environ.copy()
    if icd:
        env["VK_ICD_FILENAMES"] = str(icd)
    env["VK_LOADER_DEBUG"] = "error"
    # Tell the Aurora ICD to advertise the selected milestone API version so
    # dEQP derives usedApiVersion from enumerateInstanceVersion + properties.
    env["AURORA_VK_FORCE_API_VERSION"] = api_version
    if backend == "sim":
        env["AURORA_VK_BACKEND"] = "sim"
        if sim:
            env["AURORA_SIM"] = str(sim)
    else:
        env.pop("AURORA_VK_BACKEND", None)
    log_path = out_dir / f"deqp-{backend}.log"
    qpa_path = out_dir / f"TestResults-{backend}.qpa"
    caselist_path = out_dir / f"caselist-{backend}.txt"
    caselist_path.write_text(build_caselist_trie(names) + "\n")
    cmd = [str(deqp)]
    cmd.extend([
        f"--deqp-caselist-file={caselist_path}",
        "--deqp-watchdog=enable",
        "--deqp-crashhandler=enable",
        f"--deqp-log-filename={qpa_path}",
    ])
    # The Vulkan loader selects the ICD through VK_ICD_FILENAMES (set above);
    # current dEQP-VK releases (for example 1.3.9.2) do not accept the older
    # --deqp-vk-icd command-line switch.
    cmd.extend(extra_args)
    started = utc_now()
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"# backend: {backend}\n# command: {' '.join(cmd)}\n")
        for key in ("VK_ICD_FILENAMES", "AURORA_VK_BACKEND", "AURORA_SIM",
                    "AURORA_VK_FORCE_API_VERSION"):
            if env.get(key):
                log.write(f"# {key}={env[key]}\n")
        log.write(f"# started: {started}\n\n")
        log.flush()
        # dEQP resolves shader/test assets from ./vulkan/... relative to the
        # process working directory; use the binary's directory when the
        # built asset tree sits next to it, otherwise the repository root.
        deqp_cwd = deqp.parent if (deqp.parent / "vulkan").is_dir() else ROOT
        proc = subprocess.Popen(cmd, cwd=str(deqp_cwd), env=env,
                                stdout=log, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = proc.wait()
            log.write(f"\n[cts] TIMEOUT after {timeout}s; process group killed\n")
    text = log_path.read_text(errors="replace")
    results, summary, validation, parse_errors = parse_results(text)
    return {
        "backend": backend,
        "command": cmd,
        "env": {k: env[k] for k in ("VK_ICD_FILENAMES", "AURORA_VK_BACKEND",
                                    "AURORA_SIM",
                                    "AURORA_VK_FORCE_API_VERSION")
                if env.get(k)},
        "log": str(log_path),
        "qpa": str(qpa_path) if qpa_path.exists() else None,
        "exit_code": rc,
        "timed_out": timed_out,
        "results": results,
        "summary": summary,
        "validation_errors": validation,
        "parse_errors": parse_errors,
    }


# ---------------------------------------------------------------------------
# policy and report


def classify(cases: list[dict], runs: list[dict], expected: list[dict],
             strict_expected_passes: bool) -> dict:
    errors: list[str] = []
    observations: list[dict] = []
    counts = {
        "selected": len(cases), "passed": 0, "failed": 0,
        "not_supported": 0, "quality_warning": 0, "not_run": 0,
        "expected_failures": 0, "unexpected_failures": 0,
        "unexpected_passes": 0, "validation_errors": 0,
        "parse_errors": 0,
    }
    by_backend = {run["backend"]: run for run in runs}
    for case in cases:
        name = case["name"]
        run = by_backend.get(case["backend"])
        if run is None:
            # The backend did not run at all (for example no aurora_sim).  It
            # is reported separately and the row becomes a SKIP, never a pass.
            observations.append({
                "name": name, "backend": case["backend"], "status": "BackendSkipped",
                "classification": "backend-skipped",
            })
            continue
        status = run["results"].get(name, "NotRun")
        entry = {
            "name": name, "backend": case["backend"], "status": status,
            "matches": [],
        }
        if status == PASS_STATUS:
            counts["passed"] += 1
        elif status == "NotSupported":
            counts["not_supported"] += 1
        elif status == "QualityWarning":
            counts["quality_warning"] += 1
        elif status == "NotRun":
            counts["not_run"] += 1
        else:
            counts["failed"] += 1

        matches = [e for e in expected
                   if fnmatch.fnmatchcase(name, e["pattern"])]
        entry["matches"] = [e["pattern"] for e in matches]
        if len(matches) > 1:
            errors.append(f"{name}: matches {len(matches)} expected-failure entries")
        if matches:
            matches[0]["matched"].append(name)
        if status == PASS_STATUS and matches:
            entry["classification"] = "unexpected-pass"
            counts["unexpected_passes"] += 1
        elif status == PASS_STATUS:
            entry["classification"] = "pass"
        elif matches:
            entry["classification"] = "expected-failure"
            counts["expected_failures"] += 1
        else:
            entry["classification"] = "unexpected-failure"
            counts["unexpected_failures"] += 1
        observations.append(entry)

    for entry in expected:
        families = {name.split(".")[1] for name in entry["matched"]
                    if name.count(".") > 1}
        if "*" in entry["pattern"] and len(families) > 1:
            errors.append(
                f"expected-failure pattern {entry['pattern']!r} spans families "
                f"{sorted(families)} (a wildcard may not hide more than one family)")
        entry["families"] = sorted(families)
        entry["unused"] = not entry["matched"]

    validation = [{"backend": run["backend"], "line": line}
                  for run in runs for line in run["validation_errors"]]
    counts["validation_errors"] = len(validation)
    parse_errors = [{"backend": run["backend"], "error": error}
                    for run in runs for error in run.get("parse_errors", [])]
    counts["parse_errors"] = len(parse_errors)
    for run in runs:
        if run["timed_out"]:
            errors.append(f"backend {run['backend']} timed out")
        elif run["exit_code"] != 0:
            errors.append(
                f"backend {run['backend']} exited with status {run['exit_code']}")
    for item in parse_errors:
        errors.append(f"{item['backend']}: {item['error']}")

    if (counts["unexpected_failures"] or counts["not_run"] or validation
            or parse_errors):
        verdict = "FAIL"
    elif counts["unexpected_passes"] and strict_expected_passes:
        verdict = "FAIL"
    elif errors:
        verdict = "FAIL"
    else:
        verdict = "PASS"
    return {
        "verdict": verdict,
        "counts": counts,
        "observations": observations,
        "validation_errors": validation,
        "parse_errors": parse_errors,
        "policy_errors": errors,
        "expected_entries": [{
            "pattern": e["pattern"], "reason": e["reason"], "owner": e["owner"],
            "issue": e["issue"], "expiry": e["expiry"],
            "matched": e["matched"], "families": e.get("families", []),
            "unused": e.get("unused", False),
        } for e in expected],
    }


def summarize_line(verdict: str, counts: dict) -> str:
    return (
        f"CTS: {verdict} selected={counts['selected']} passed={counts['passed']} "
        f"failed={counts['failed']} not_supported={counts['not_supported']} "
        f"quality_warning={counts['quality_warning']} not_run={counts['not_run']} "
        f"expected_failures={counts['expected_failures']} "
        f"unexpected_passes={counts['unexpected_passes']} "
        f"validation_errors={counts['validation_errors']} "
        f"parse_errors={counts.get('parse_errors', 0)}"
    )


def write_report(out_dir: Path, report: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "report.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Run the tracked Aurora dEQP-VK subset against a user-supplied "
                    "deqp-vk binary (SKIP without one).")
    ap.add_argument("--deqp", default=None,
                    help="path to deqp-vk (default: $DEQP_VK_BIN, then "
                         "external/vk-gl-cts/build/.../deqp-vk)")
    ap.add_argument("--deqp-sha256", default=None,
                    help="require the supplied deqp-vk to match this SHA-256 "
                         "(default: $DEQP_VK_BIN_SHA256 when set)")
    ap.add_argument("--api-version", default=DEFAULT_API_VERSION,
                    type=normalize_api_version,
                    help="Vulkan API milestone to advertise to dEQP "
                         "(default: 1.1; sets AURORA_VK_FORCE_API_VERSION)")
    ap.add_argument("--cases", default=None,
                    help="tracked case file (default: tests/cts/cases.txt for "
                         "1.1, tests/cts/cases-vk13.txt for 1.3)")
    ap.add_argument("--expected-failures", default=str(DEFAULT_EXPECTED),
                    help="expected-failure file")
    ap.add_argument("--backend", choices=("host", "sim", "all"), default="all",
                    help="which tracked backend section(s) to run")
    ap.add_argument("--sim", default=None,
                    help="aurora_sim path for the sim backend "
                         "(default: $AURORA_SIM or build/obj_dir/aurora_sim)")
    ap.add_argument("--icd", default=None,
                    help="Aurora ICD json (default: build/vulkan/"
                         "aurora_icd.x86_64.json when present)")
    ap.add_argument("--out", default=None,
                    help="output directory (default: build/cts/<UTC timestamp>)")
    ap.add_argument("--timeout", type=int, default=7200,
                    help="per-backend dEQP timeout in seconds")
    ap.add_argument("--deqp-arg", action="append", default=[],
                    help="extra argument forwarded to deqp-vk (repeatable)")
    ap.add_argument("--strict", action="store_true",
                    help="treat an expected failure that passed as a failure")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the tracked inputs and print the command "
                         "without running dEQP")
    args = ap.parse_args(argv)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out).resolve() if args.out else ROOT / "build" / "cts" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    api_version = args.api_version
    cases_path = (Path(args.cases).resolve() if args.cases
                  else default_cases_for(api_version).resolve())
    expected_path = Path(args.expected_failures).resolve()

    try:
        cases, case_counts = parse_cases(cases_path)
        expected = parse_expected(expected_path)
        expected_sha = normalize_sha256(
            args.deqp_sha256 or os.environ.get("DEQP_VK_BIN_SHA256"))
    except HarnessError as exc:
        print(f"CTS: ERROR {exc}", file=sys.stderr)
        report = {
            "schema": SCHEMA, "verdict": "FAIL", "error": str(exc),
            "started_utc": utc_now(), "finished_utc": utc_now(),
            "cases": str(cases_path), "expected_failures": str(expected_path),
        }
        write_report(out_dir, report)
        return EXIT_ERROR

    selected = [c for c in cases
                if args.backend == "all" or c["backend"] == args.backend]
    deqp = resolve_deqp(args.deqp)
    icd = Path(args.icd).expanduser().resolve() if args.icd else (
        DEFAULT_ICD if DEFAULT_ICD.is_file() else None)
    sim = Path(args.sim).expanduser().resolve() if args.sim else (
        Path(os.environ["AURORA_SIM"]).expanduser().resolve()
        if os.environ.get("AURORA_SIM") else DEFAULT_SIM)
    if sim and not (sim.is_file() and os.access(sim, os.X_OK)):
        sim = None

    backends = sorted({c["backend"] for c in selected})
    skipped_backends: dict[str, str] = {}
    if "sim" in backends and sim is None:
        skipped_backends["sim"] = (
            f"missing AURORA_SIM/aurora_sim at {DEFAULT_SIM}")
    deqp_sha = sha256_file(deqp) if deqp else None
    pin_match = (deqp_sha == expected_sha
                 if expected_sha is not None and deqp_sha is not None else None)

    report = {
        "schema": SCHEMA,
        "started_utc": utc_now(),
        "finished_utc": None,
        "dry_run": bool(args.dry_run),
        "api_version": api_version,
        "verdict": None,
        "exit_code": None,
        "conformance_claim": False,
        "external_blocker": None,
        "deqp": {
            "path": str(deqp) if deqp else None,
            "present": deqp is not None,
            "sha256": deqp_sha,
            "expected_sha256": expected_sha,
            "pin_checked": expected_sha is not None,
            "pin_match": pin_match,
        },
        "cases_file": {
            "path": str(cases_path),
            "sha256": sha256_file(cases_path),
            "counts": case_counts,
            "selected": len(selected),
        },
        "expected_failures_file": {
            "path": str(expected_path),
            "sha256": sha256_file(expected_path),
            "entries": len(expected),
        },
        "environment": {
            "api_version": api_version,
            "backends": backends,
            "skipped_backends": skipped_backends,
            "icd": str(icd) if icd else None,
            "sim": str(sim) if sim else None,
        },
        "runs": [],
        "counts": {},
        "observations": [],
        "expected_entries": [],
        "validation_errors": [],
        "parse_errors": [],
        "policy_errors": [],
        "notes": [],
    }

    if expected_sha is not None and deqp is not None and not pin_match:
        error = ("pinned deqp-vk SHA-256 mismatch: expected "
                 f"{expected_sha}, got {deqp_sha} ({deqp})")
        report.update({
            "verdict": "FAIL",
            "exit_code": EXIT_ERROR,
            "error": error,
            "finished_utc": utc_now(),
        })
        path = write_report(out_dir, report)
        print(f"CTS: ERROR {error}", file=sys.stderr)
        print(f"  report={path}")
        return EXIT_ERROR

    if args.dry_run:
        plan = [{
            "backend": backend,
            "cases": sum(1 for c in selected if c["backend"] == backend),
            "skipped": skipped_backends.get(backend),
        } for backend in backends]
        report["plan"] = plan
        report["verdict"] = "DRYRUN"
        report["exit_code"] = EXIT_PASS
        report["finished_utc"] = utc_now()
        path = write_report(out_dir, report)
        print(f"CTS: DRYRUN selected={len(selected)} api={api_version} deqp="
              f"{deqp if deqp else '<missing>'}")
        for entry in plan:
            state = "SKIP" if entry["skipped"] else "run"
            print(f"  backend={entry['backend']} cases={entry['cases']} {state}"
                  + (f" ({entry['skipped']})" if entry["skipped"] else ""))
        print(f"  report={path}")
        return EXIT_PASS

    if deqp is None:
        reason = ("external-blocked: deqp-vk not found; set DEQP_VK_BIN or "
                  "pass --deqp (the CTS binary is not vendored)")
        report["verdict"] = "SKIP"
        report["exit_code"] = EXIT_SKIP
        report["skip_reason"] = reason
        report["external_blocker"] = {
            "dependency": "DEQP_VK_BIN",
            "status": "external-blocked",
            "conformance_claim": False,
            "reason": reason,
            "pinned_sha256": expected_sha,
        }
        report["finished_utc"] = utc_now()
        path = write_report(out_dir, report)
        print(f"CTS: SKIP {reason}")
        print(f"  external_blocker=DEQP_VK_BIN conformance_claim=false "
              f"tracked cases={len(cases)} report={path}")
        return EXIT_SKIP

    runs: list[dict] = []
    for backend in backends:
        if backend in skipped_backends:
            continue
        names = [c["name"] for c in selected if c["backend"] == backend]
        print(f"[cts] running {len(names)} {backend} case(s) with {deqp}", flush=True)
        run = run_backend(deqp, names, backend, out_dir, icd, sim,
                          args.timeout, args.deqp_arg, api_version)
        runs.append(run)
        print(f"[cts] {backend}: exit={run['exit_code']} "
              f"parsed={len(run['results'])}/{len(names)}", flush=True)

    outcome = classify(selected, runs, expected, args.strict)
    counts = outcome["counts"]
    report.update({
        "runs": runs,
        "counts": counts,
        "observations": outcome["observations"],
        "expected_entries": outcome["expected_entries"],
        "validation_errors": outcome["validation_errors"],
        "parse_errors": outcome["parse_errors"],
        "policy_errors": outcome["policy_errors"],
        "verdict": outcome["verdict"],
        "skipped_backends": skipped_backends,
        "finished_utc": utc_now(),
    })

    if outcome["verdict"] == "FAIL":
        rc = EXIT_FAIL
    elif skipped_backends:
        # A backend that did not run leaves the subset incomplete.  Passing
        # host cases are still reported, but the row is a SKIP, not a pass.
        report["verdict"] = "SKIP"
        report["skip_reason"] = "; ".join(
            f"{backend}: {reason}" for backend, reason in skipped_backends.items())
        rc = EXIT_SKIP
    else:
        rc = EXIT_PASS
    report["exit_code"] = rc
    path = write_report(out_dir, report)

    for entry in report["observations"]:
        if entry.get("classification") in ("unexpected-failure", "unexpected-pass"):
            print(f"  {entry['classification']}: {entry['name']} "
                  f"[{entry['status']}]")
    for entry in report["expected_entries"]:
        if entry["unused"]:
            print(f"  unused expected failure: {entry['pattern']} ({entry['issue']})")
    for error in report["policy_errors"]:
        print(f"  policy error: {error}")
    if rc == EXIT_SKIP:
        print(f"CTS: SKIP {report['skip_reason']}")
    else:
        print(summarize_line(report["verdict"], counts))
    print(f"  report={path}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
