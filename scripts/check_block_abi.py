#!/usr/bin/env python3
"""Check the block-elaboration ABI between `AuroraTop.sv` and the block SV.

Separate firtool runs generate the top and each block, so the contract is by
name: the top's blackbox instance must connect exactly the ports the
separately generated module declares, with the same direction and width. This
script checks that mechanically instead of relying on Verilator to be the
first thing that notices.

Blocks: `L2`, `GpuMcu`, `CP` (CommandProcessor), `ROP`, `CU` (ComputeUnit).

Checks:

1. every module defined in a block file is defined exactly once across the
   top and all block files (no duplicate `module` definitions when the files
   are compiled together). This is the check that catches a shared submodule
   emitted by two blocks or by the top, e.g. an `MMU` inside both `GpuMcu.sv`
   and `CU.sv` with `useMmu = true`, or the CU's `MemArbiter` (renamed
   `CuMemArbiter` for exactly this reason);
2. the top instantiates the block module by name, and the instance's named
   port connections are exactly the block module's port set (including the
   explicitly declared `clock`/`reset` of the ExtModule stubs);
3. when `--monolithic TOP` is given, every port the monolithic top's version
   of the block module has is present in the block module with the same
   direction and width. The block module may have *extra* ports: firtool
   drops ports from the internal monolithic instance when they are unused or
   optimised away in context, while a standalone block is a public top whose
   full port list is kept (the top connects all of them; outputs the top does
   not consume are left open). Extra ports with a different shape are
   reported, missing/changed ones fail.

The block file name must equal the block module name (`CP.sv` defines `CP`).
Two blocks are emitted under a name that differs from their Chisel class, so
the monolithic comparison uses an alias table (override or extend with
`--mono-alias BLOCK=MODULE`):

    CP -> CommandProcessor, CU -> ComputeUnit

Usage::

    python3 scripts/check_block_abi.py \
        --top hw/build/rtl/AuroraTop.sv \
        --block hw/build/rtl-blocks/L2.sv \
        --block hw/build/rtl-blocks/GpuMcu.sv \
        --block hw/build/rtl-blocks/CP.sv \
        --block hw/build/rtl-blocks/ROP.sv \
        --block hw/build/rtl-blocks/CU.sv \
        [--monolithic hw/build/rtl-monolithic/AuroraTop.sv]

Exit code 0 on success; 1 on an ABI mismatch (printed to stderr).
"""

from __future__ import annotations

import argparse
import re
import sys

MODULE_RE = re.compile(r"^module\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\(", re.M)
PORT_END_RE = re.compile(r"^\s*\);", re.M)
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*$")
INSTANCE_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_$]*)\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\([^;]*?\);",
    re.M | re.S,
)
CONN_RE = re.compile(r"\.([A-Za-z_][A-Za-z0-9_$]*)\s*\(")

# Block module name -> monolithic module name, for the blocks whose block-flow
# module name differs from the Chisel class name (and therefore from the name
# the monolithic top emits). Extend with --mono-alias.
MONO_ALIAS = {"CP": "CommandProcessor", "CU": "ComputeUnit"}


def strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def module_bodies(text: str) -> dict[str, str]:
    """Return {module name: header text between `module name(` and `);`}."""
    text = strip_comments(text)
    out: dict[str, str] = {}
    for m in MODULE_RE.finditer(text):
        name = m.group(1)
        end = PORT_END_RE.search(text, m.end())
        if not end:
            raise SystemExit(f"cannot find end of port list for module {name}")
        out[name] = text[m.end():end.start()]
    return out


def port_table(header: str) -> dict[str, str]:
    """Parse a flattened firtool port list into {name: "direction [width]"}.

    firtool emits one declaration per line, `input [7:0] name,` or a bare
    `name,` continuation line keeping the previous direction. Split on commas
    and take the last identifier of each segment.
    """
    table: dict[str, str] = {}
    direction = ""
    width = ""
    for seg in header.split(","):
        seg = seg.strip()
        if not seg:
            continue
        dm = re.search(r"\b(input|output|inout)\b", seg)
        if dm:
            direction = dm.group(1)
        wm = re.search(r"\[[^\]]*\]", seg)
        if wm:
            width = wm.group(0).replace(" ", "")
        if dm and not wm:
            width = ""
        name_m = IDENT_RE.search(seg.split("]")[-1].strip())
        if not name_m:
            raise SystemExit(f"cannot parse port segment: {seg!r}")
        name = name_m.group(0)
        table[name] = f"{direction} {width}".strip()
    return table


def instance_connections(text: str, module: str) -> list[set[str]]:
    """Return the named-port sets of every instance of `module`."""
    text = strip_comments(text)
    found = []
    for m in INSTANCE_RE.finditer(text):
        if m.group(1) != module:
            continue
        body = m.group(0)
        conns = set(CONN_RE.findall(body))
        if conns:
            found.append(conns)
    return found


def check(top_path: str, block_paths: list[str], mono_path: str | None,
          mono_alias: dict[str, str] | None = None) -> int:
    alias = dict(MONO_ALIAS)
    alias.update(mono_alias or {})
    top_text = open(top_path, encoding="utf-8").read()
    top_modules = module_bodies(top_text)
    if mono_path:
        mono_modules = module_bodies(open(mono_path, encoding="utf-8").read())
    else:
        mono_modules = {}

    seen: dict[str, str] = {}
    failures: list[str] = []

    for name in top_modules:
        seen[name] = top_path
    for path in block_paths:
        text = open(path, encoding="utf-8").read()
        mods = module_bodies(text)
        if not mods:
            failures.append(f"{path}: no module definition found")
            continue
        for name in mods:
            if name in seen:
                failures.append(
                    f"module {name} defined in both {seen[name]} and {path}")
            seen[name] = path
        block_name = path.rsplit("/", 1)[-1][:-3]
        if block_name not in mods:
            failures.append(f"{path}: expected module {block_name}")
            continue
        ports = port_table(mods[block_name])
        if not ports:
            failures.append(f"{path}: module {block_name} has no ports")
            continue
        conns = instance_connections(top_text, block_name)
        if not conns:
            failures.append(f"{top_path}: no instance of {block_name} found")
        # The blackbox declares clock/reset explicitly (an ExtModule has no
        # implicit clock), so the top must name-connect every port. This is
        # the check that the block instance is actually clocked.
        expected = set(ports)
        for i, conn in enumerate(conns):
            missing = expected - conn
            extra = conn - expected
            if missing:
                failures.append(
                    f"{top_path}: {block_name} instance {i} misses ports "
                    f"{sorted(missing)[:8]}{'...' if len(missing) > 8 else ''}")
            if extra:
                failures.append(
                    f"{top_path}: {block_name} instance {i} has ports not on "
                    f"{block_name}: "
                    f"{sorted(extra)[:8]}{'...' if len(extra) > 8 else ''}")
        mono_name = alias.get(block_name, block_name)
        if mono_name in mono_modules:
            mono_ports = port_table(mono_modules[mono_name])
            only_block = sorted(set(ports) - set(mono_ports))
            only_mono = sorted(set(mono_ports) - set(ports))
            changed = sorted(p for p in set(ports) & set(mono_ports)
                             if ports[p] != mono_ports[p])
            if only_mono or changed:
                failures.append(
                    f"{block_name}: port table incompatible with {mono_path}: "
                    f"only-monolithic={only_mono[:6]} "
                    f"changed={changed[:6]}")
            if only_block:
                print(f"[abi] {block_name}: {len(only_block)} extra port(s) "
                      f"retained by the standalone block but dropped from the "
                      f"monolithic instance (unused/optimised in context) "
                      f"(e.g. {only_block[:4]})")
            mono_ok = not only_mono and not changed
        else:
            mono_ok = False
        print(f"[abi] {block_name}: {len(ports)} ports, "
              f"{len(conns)} top instance(s)"
              + (f" (monolithic {mono_name}: table matches)" if mono_ok
                 else ("" if not mono_path
                       else f" (no monolithic module {mono_name})")))
    if failures:
        for f in failures:
            print(f"[abi] FAIL {f}", file=sys.stderr)
        return 1
    print("[abi] OK")
    return 0
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", required=True, help="block-flow AuroraTop.sv")
    ap.add_argument("--block", action="append", required=True,
                    help="block SV (L2/GpuMcu/CP/ROP/CU .sv); repeatable")
    ap.add_argument("--monolithic", help="monolithic AuroraTop.sv for A/B")
    ap.add_argument("--mono-alias", action="append", default=[],
                    metavar="BLOCK=MODULE",
                    help="block module name -> monolithic module name "
                         "(default: CP=CommandProcessor, CU=ComputeUnit)")
    args = ap.parse_args()
    alias = {}
    for a in args.mono_alias:
        if "=" not in a:
            ap.error(f"--mono-alias needs BLOCK=MODULE, got {a!r}")
        blk, mod = a.split("=", 1)
        alias[blk] = mod
    return check(args.top, args.block, args.monolithic, alias)


if __name__ == "__main__":
    sys.exit(main())
