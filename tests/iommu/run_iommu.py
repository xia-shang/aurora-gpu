#!/usr/bin/env python3
"""Build and run the standalone Verilator device-IOMMU testbench.

The script:
  1. elaborates ``hw/src/main/scala/aurora/DeviceIommu.scala`` through
     ``aurora.DeviceIommuGen`` into ``hw/build/rtl-iommu/DeviceIommu.sv``;
  2. compiles ``tests/iommu/tb_iommu.cpp`` against it with Verilator;
  3. builds a 64-byte PASID table, two per-PASID Sv39 page tables and a
     scenario covering bypass, table load, identity/remapped 4K/2M/1G leaves,
     permission/A-D/invalid faults, PASID isolation, global entries,
     flush-by-PASID and the sticky fault record;
  4. compares every request against ``tests/test_iommu_model.py`` and runs a
     seeded random differential sequence.

Run from the repository root::

    python3 tests/iommu/run_iommu.py [--skip-build] [--rebuild] [--random N]
"""

from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys
from typing import Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_iommu_model import (  # noqa: E402
    N_PASID,
    parse_pasid_table,
    translate_iommu,
    write_pasid_table,
)
from test_mmu_model import (  # noqa: E402
    PageTableBuilder,
    make_pte,
    write_pte,
)

MEM_BYTES = 1 << 20
BUILD = os.path.join(ROOT, "hw", "build", "iommu")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-iommu")
RTL = os.path.join(RTL_DIR, "DeviceIommu.sv")
OBJ_DIR = os.path.join(BUILD, "obj_dir")
SIM = os.path.join(OBJ_DIR, "iommu_sim")
IMAGE = os.path.join(BUILD, "iommu_image.bin")
SCENARIO = os.path.join(BUILD, "iommu_scenario.txt")

TABLE_PA = 0x3000
ROOT0 = 0x6000
ROOT1 = 0x7000


class Scenario:
    """Builds the image/scenario and the expected result of every request."""

    def __init__(self) -> None:
        self.image = bytearray(MEM_BYTES)
        self.cmds: list[tuple] = []
        self.requests: list[dict] = []
        self.enabled = False
        self.loaded = False
        self.table_size = 0
        self.table = parse_pasid_table(self.image, TABLE_PA, 0)
        self.last_fault: Optional[tuple] = None

    # -- programming --------------------------------------------------------
    def program_table(self, base: int, size: int) -> None:
        self.cmds.append(("table", base, size))
        self.table_size = min(size, N_PASID)
        self.table = parse_pasid_table(self.image, base, self.table_size)

    def table_load(self) -> None:
        self.cmds.append(("table-load",))
        self.loaded = True

    def enable(self, value: bool) -> None:
        self.cmds.append(("enable", int(value)))
        self.enabled = value

    def flush(self) -> None:
        self.cmds.append(("flush",))

    def flush_pasid(self, pasid: int) -> None:
        self.cmds.append(("flush-pasid", pasid))

    def fault_clear(self) -> None:
        self.cmds.append(("fault-clear",))
        self.last_fault = None

    # -- requests -----------------------------------------------------------
    def req(self, iova: int, write: bool = False, pasid: int = 0,
            memreads: Optional[int] = None, label: str = "") -> None:
        paddr, fault, code = translate_iommu(
            self.image, self.table, self.loaded, self.enabled, pasid,
            iova, write=write)
        if fault:
            self.last_fault = (code, iova & ((1 << 40) - 1), pasid,
                               int(write))
        self.cmds.append(("req", iova, int(write), pasid))
        self.requests.append({
            "label": label,
            "paddr": paddr,
            "fault": fault,
            "code": code,
            "memreads": memreads,
            "fault_record": self.last_fault,
        })

    # -- output -------------------------------------------------------------
    def write_files(self) -> None:
        os.makedirs(BUILD, exist_ok=True)
        with open(IMAGE, "wb") as f:
            f.write(self.image)
        lines = [f"image {IMAGE}"]
        for cmd in self.cmds:
            if cmd[0] == "table":
                lines.append(f"table 0x{cmd[1]:x} {cmd[2]}")
            elif cmd[0] == "enable":
                lines.append(f"enable {cmd[1]}")
            elif cmd[0] in ("table-load", "flush", "fault-clear"):
                lines.append(cmd[0])
            elif cmd[0] == "flush-pasid":
                lines.append(f"flush-pasid {cmd[1]}")
            elif cmd[0] == "req":
                lines.append(f"req 0x{cmd[1]:x} {cmd[2]} {cmd[3]}")
            else:
                raise AssertionError(cmd)
        with open(SCENARIO, "w") as f:
            f.write("\n".join(lines) + "\n")


def build_image(sc: Scenario) -> None:
    mem = sc.image
    b0 = PageTableBuilder(mem, ROOT0, 0x8000)
    # b0 allocates its level-1 tables at 0x8000/0x9000/0xA000; keep PASID 1's
    # tables above them so the two builders cannot clobber each other.
    b1 = PageTableBuilder(mem, ROOT1, 0xC000)

    # PASID 0: 4 KiB leaves at a few distinct PAs plus 2M/1G leaves.
    b0.map(0x0000_1000, 0x0001_0000, 4096, r=True, w=True)
    b0.map(0x0000_2000, 0x0002_0000, 4096, r=True, w=False)
    b0.map(0x0000_3000, 0x0003_0000, 4096, r=False, w=False, x=True)
    b0.map(0x0000_4000, 0x0004_0000, 4096, a=False)
    b0.map(0x0000_5000, 0x0005_0000, 4096, d=False)
    invalid = b0.map(0x0000_6000, 0x0006_0000, 4096)
    write_pte(mem, invalid, make_pte(0x60, v=False))
    b0.map(0x1000_0000, 0x0800_0000, 2 * 1024 * 1024, r=True, w=True, x=True)
    b0.map(0x8000_0000, 0x4000_0000, 1 << 30, r=True, w=True)
    b0.map(0x6000_0000, 0x1000_0000, 2 * 1024 * 1024,
           r=True, w=True, g=True)

    # PASID 1: the same VA 0x1000 maps somewhere else, and the global 2M leaf
    # is identical so a global TLB entry may be shared between the PASIDs.
    b1.map(0x0000_1000, 0x0001_1000, 4096, r=True, w=True)
    b1.map(0x6000_0000, 0x1000_0000, 2 * 1024 * 1024,
           r=True, w=True, g=True)

    write_pasid_table(mem, TABLE_PA, [(ROOT0, True), (ROOT1, True)])


def build_directed(sc: Scenario) -> None:
    sc.program_table(TABLE_PA, 8)
    sc.enable(True)
    sc.req(0x1000, label="enabled before the table is loaded")
    sc.table_load()
    sc.fault_clear()
    sc.flush()

    # Identity/remap and TLB behaviour on PASID 0.
    sc.req(0x1000, memreads=3, label="4K cold walk")
    sc.req(0x1000, memreads=0, label="4K TLB hit")
    sc.req(0x1000, write=True, memreads=0, label="4K TLB hit write")
    sc.req(0x2000, write=True, label="read-only write fault")
    sc.req(0x3000, label="X-only read with MXR")
    sc.req(0x4000, label="A=0 fault")
    sc.req(0x5000, write=True, label="D=0 write fault")
    sc.req(0x6000, label="invalid PTE")
    sc.req(0x7000, label="unmapped L0 entry")
    sc.req(0x1000_0000, label="2 MiB leaf")
    sc.req(0x8000_0000, label="1 GiB leaf")
    sc.req(0x80_0000_0000, label="40-bit IOVA with bit 39 set")

    sc.fault_clear()
    sc.req(0x1000, label="fault cleared, successful request")

    # PASID isolation and global entries.
    sc.req(0x1000, pasid=1, label="PASID 1 remap")
    sc.req(0x1000, pasid=0, label="PASID 0 stays cached")
    sc.req(0x1000, pasid=7, label="invalid PASID")
    sc.req(0x6000_0000, pasid=0, label="global 2M leaf, PASID 0")
    sc.req(0x6000_0000, pasid=1, memreads=0, label="global entry crosses PASID")

    # Flush-by-PASID is selective.
    sc.fault_clear()
    sc.flush_pasid(0)
    sc.req(0x1000, pasid=0, memreads=3, label="PASID 0 re-walks after flush")
    sc.req(0x1000, pasid=1, memreads=0, label="PASID 1 kept by PASID 0 flush")
    sc.flush()
    sc.req(0x1000, pasid=1, memreads=3, label="PASID 1 re-walks after flush-all")

    # A table reload flushes every cached translation.
    sc.table_load()
    sc.req(0x1000, pasid=0, memreads=3, label="reload flushes the IOTLB")

    # Global entries survive flush-by-PASID and are dropped by flush-all.
    sc.flush()
    sc.req(0x6000_0000, memreads=2, label="global cold walk")
    sc.flush_pasid(0)
    sc.req(0x6000_0000, memreads=0, label="global survives flush-PASID 0")
    sc.flush_pasid(1)
    sc.req(0x6000_0000, memreads=0, label="global survives flush-PASID 1")
    sc.flush()
    sc.req(0x6000_0000, pasid=1, memreads=2,
           label="global re-walks after flush-all")

    # Bypass is still available for bring-up.
    sc.enable(False)
    sc.req(0x123456, label="disabled bypass")
    sc.req(0x80_0000_0000, label="disabled bypass keeps 40 bits")
    sc.req(0x1000, write=True, label="disabled bypass ignores permissions")
    sc.enable(True)
    sc.flush()


def build_random(sc: Scenario, trials: int, seed: int) -> None:
    rng = random.Random(seed)
    mapped = [0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000,
              0x1000_0000, 0x6000_0000]
    for i in range(trials):
        kind = rng.random()
        if kind < 0.65:
            base = rng.choice(mapped)
            iova = base + rng.randrange(0, 4096)
        elif kind < 0.80:
            iova = rng.getrandbits(39)
        elif kind < 0.92:
            iova = rng.getrandbits(40)
        else:
            iova = 0x80_0000_0000 | rng.getrandbits(32)
        pasid = rng.choice([0, 0, 0, 1, 1, 7])
        sc.req(iova, write=rng.random() < 0.4, pasid=pasid,
               label=f"random {i}")


def elaborate() -> None:
    print("[iommu] elaborating DeviceIommu.sv")
    subprocess.check_call(
        [os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
         "runMain aurora.DeviceIommuGen build/rtl-iommu"],
        cwd=ROOT,
    )


def build_sim() -> None:
    print("[iommu] building Verilator model")
    cmd = (
        "source scripts/env.sh && exec verilator --cc --exe --build -O1 "
        "-j ${JOBS:-2} "
        "--top-module DeviceIommu -Mdir hw/build/iommu/obj_dir -o iommu_sim "
        "-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE "
        "-Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN "
        "hw/build/rtl-iommu/DeviceIommu.sv tests/iommu/tb_iommu.cpp"
    )
    subprocess.check_call(["bash", "-c", cmd], cwd=ROOT)


def run_sim() -> str:
    print("[iommu] running", SIM)
    proc = subprocess.run([SIM, "--scenario", SCENARIO], cwd=ROOT,
                          capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"[iommu] simulator exited {proc.returncode}")
    return proc.stdout


REQ_RE = re.compile(
    r"req (\d+) paddr=(0x[0-9a-fA-F]+) fault=(\d) code=(\d+) "
    r"memreads=(\d+) cycles=(\d+) fvalid=(\d) fcode=(\d+) fpasid=(\d+) "
    r"faddr=(0x[0-9a-fA-F]+) fwrite=(\d)")
LOAD_RE = re.compile(r"table-load reads=(\d+) cycles=(\d+) loaded=(\d)")


def check(sc: Scenario, output: str) -> int:
    results = {}
    loads = []
    for line in output.splitlines():
        m = REQ_RE.match(line)
        if m:
            results[int(m.group(1))] = {
                "paddr": int(m.group(2), 16),
                "fault": int(m.group(3)),
                "code": int(m.group(4)),
                "memreads": int(m.group(5)),
                "fvalid": int(m.group(7)),
                "fcode": int(m.group(8)),
                "fpasid": int(m.group(9)),
                "faddr": int(m.group(10), 16),
                "fwrite": int(m.group(11)),
            }
        lm = LOAD_RE.match(line)
        if lm:
            loads.append((int(lm.group(1)), int(lm.group(3))))

    failures = 0
    for i, r in enumerate(sc.requests):
        got = results.get(i)
        if got is None:
            print(f"[iommu] req {i} ({r['label']}): no result from simulator")
            failures += 1
            continue
        problems = []
        if (got["paddr"], got["fault"], got["code"]) != \
                (r["paddr"], r["fault"], r["code"]):
            problems.append(
                f"got paddr=0x{got['paddr']:010x} fault={got['fault']} "
                f"code={got['code']} want paddr=0x{r['paddr']:010x} "
                f"fault={r['fault']} code={r['code']}")
        if r["memreads"] is not None and got["memreads"] != r["memreads"]:
            problems.append(f"memreads={got['memreads']} want {r['memreads']}")

        want_fault = r["fault_record"]
        if want_fault is None:
            want_valid = 0
            want_code = want_pasid = want_write = 0
            want_addr = 0
        else:
            want_valid = 1
            want_code, want_addr, want_pasid, want_write = want_fault
        got_fields = (got["fvalid"], got["fcode"], got["fpasid"],
                      got["faddr"], got["fwrite"])
        want_fields = (want_valid, want_code, want_pasid, want_addr,
                       want_write)
        if want_valid == 0:
            # The post-mortem code/address registers keep their last value;
            # only VALID is cleared by a fault clear or flush.
            if got["fvalid"] != 0:
                problems.append(
                    f"fault record got valid={got['fvalid']} want valid=0")
        elif got_fields != want_fields:
            problems.append(
                f"fault record got valid={got['fvalid']} code={got['fcode']} "
                f"pasid={got['fpasid']} addr=0x{got['faddr']:010x} "
                f"write={got['fwrite']} want valid={want_valid} "
                f"code={want_code} pasid={want_pasid} "
                f"addr=0x{want_addr:010x} write={want_write}")
        if problems:
            print(f"[iommu] req {i} ({r['label']}): FAIL: " + "; ".join(problems))
            failures += 1

    n_loads = sum(1 for c in sc.cmds if c[0] == "table-load")
    if len(loads) != n_loads:
        print(f"[iommu] got {len(loads)} table-load reports, expected {n_loads}")
        failures += 1
    for reads, loaded in loads:
        if reads != 1 or loaded != 1:
            print(f"[iommu] table-load reads={reads} loaded={loaded} "
                  "(expected one line read, loaded=1)")
            failures += 1

    if "done requests={}".format(len(sc.requests)) not in output:
        print("[iommu] simulator did not report the expected request count")
        failures += 1

    total = len(sc.requests)
    nfaults = sum(1 for r in sc.requests if r["fault"])
    print(f"[iommu] {total - failures}/{total} requests matched the reference "
          f"model (faults={nfaults}, table loads={n_loads}, "
          f"flush/TLB checks included)")
    return failures


def needs_build() -> bool:
    if not os.path.exists(SIM):
        return True
    files = [
        os.path.join(ROOT, "hw", "src", "main", "scala", "aurora",
                     "DeviceIommu.scala"),
        os.path.join(ROOT, "hw", "src", "main", "scala", "aurora",
                     "DeviceIommuGen.scala"),
        os.path.join(ROOT, "hw", "src", "main", "scala", "aurora", "MMU.scala"),
        os.path.join(ROOT, "tests", "iommu", "tb_iommu.cpp"),
        os.path.join(ROOT, "tests", "test_iommu_model.py"),
        os.path.join(ROOT, "tests", "test_mmu_model.py"),
    ]
    newest = max(os.path.getmtime(f) for f in files)
    return os.path.getmtime(SIM) < newest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true",
                    help="reuse hw/build/iommu/obj_dir/iommu_sim")
    ap.add_argument("--rebuild", action="store_true",
                    help="force elaboration and Verilator rebuild")
    ap.add_argument("--random", type=int, default=120,
                    help="number of random differential requests")
    ap.add_argument("--seed", type=lambda x: int(x, 0), default=0x10A5)
    args = ap.parse_args()

    sc = Scenario()
    build_image(sc)
    build_directed(sc)
    build_random(sc, args.random, args.seed)
    sc.write_files()

    if args.rebuild or (not args.skip_build and needs_build()):
        elaborate()
        build_sim()

    output = run_sim()
    failures = check(sc, output)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
