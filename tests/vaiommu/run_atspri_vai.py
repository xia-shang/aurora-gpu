#!/usr/bin/env python3
"""Directed RTL/model differential for the extended AtsPriVai transport."""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = os.path.join(ROOT, "hw", "build", "vaiommu")
RTL_DIR = os.path.join(ROOT, "hw", "build", "rtl-atspri-vai-unit")
OBJ_DIR = os.path.join(BUILD, "obj_dir_atspri_vai")
SIM = os.path.join(OBJ_DIR, "atspri_vai_tb")
LOCK = "/tmp/opencode/aurora-build.lock"
sys.path.insert(0, os.path.join(ROOT, "tests", "vaiommu"))
import atspri_model as am  # noqa: E402


class Rtl:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [SIM], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def readline(self) -> str:
        assert self.proc.stdout is not None
        out = self.proc.stdout.readline()
        if not out:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"sim exited unexpectedly: {err}")
        return out.strip()

    def close(self) -> None:
        try:
            self.send("QUIT")
        except Exception:
            pass
        self.proc.wait(timeout=20)


class Diff:
    def __init__(self) -> None:
        self.rtl = Rtl()
        self.m = am.AtsPriModel()
        self.prg_ready = True
        self.inv_busy = False
        self.inv_ack = False
        self.start_block = False
        self.checks = 0
        self.resp_seen = 0
        self.inv_seen = 0
        self.tag = ""

    def close(self) -> None:
        self.rtl.close()

    def kw(self) -> dict:
        return dict(prg_ready=self.prg_ready, inv_busy=self.inv_busy,
                    inv_ack=self.inv_ack, start_block=self.start_block)

    def check(self, cond: bool, what: str) -> None:
        self.checks += 1
        if not cond:
            raise AssertionError(f"{self.tag}: {what}")

    def set_input(self, name: str, value: bool) -> None:
        setattr(self, name, value)
        self.rtl.send(f"{name.upper().replace('_', '')} {1 if value else 0}")

    def write(self, word: int, value: int) -> None:
        self.rtl.send(f"W {word} {value:#x}")
        self.m.tick(word, value, **self.kw())

    def tick(self, n: int = 1) -> None:
        self.rtl.send(f"T {n}")
        for _ in range(n):
            self.m.tick(None, 0, **self.kw())

    def read(self, word: int) -> int:
        self.rtl.send(f"R {word}")
        got_line = self.rtl.readline().split()
        self.check(got_line[0] == "READ", "read line")
        return int(got_line[1], 16)

    def sync(self, what: str, words=(7, 8, 9, 10, 11, 12, 13, 14)) -> None:
        for w in words:
            got = self.read(w)
            want = self.m.read(w)
            self.check(got == want,
                       f"{what} reg{w}: rtl={got:#010x} model={want:#010x}")

    def sync_resps(self, what: str) -> None:
        self.rtl.send("RESPS")
        head = self.rtl.readline().split()
        self.check(head[0] == "RESPS", "RESPS header")
        n = int(head[1])
        rt = []
        for _ in range(n):
            p = self.rtl.readline().split()
            self.check(p[0] == "RESP", "RESP line")
            rt.append(dict(seq=int(p[1]), asid=int(p[2]), vmid=int(p[3]),
                           va=int(p[4]), pages=int(p[5]), access=int(p[6]),
                           perm=int(p[7]), responseCode=int(p[8]),
                           paddr=int(p[9]), faultCode=int(p[10]),
                           pagesDone=int(p[11])))
        mt = []
        for r in self.m.resp_log[self.resp_seen:]:
            mt.append(dict(seq=r["seq"], asid=r["asid"], vmid=r["vmid"],
                           va=r["va"], pages=r["pages"], access=r["access"],
                           perm=r["perm"], responseCode=r["code"],
                           paddr=r.get("paddr", 0),
                           faultCode=r.get("faultCode", 0),
                           pagesDone=r.get("pagesDone", 0)))
        self.resp_seen = len(self.m.resp_log)
        self.check(rt == mt, f"{what} responses rtl={rt} model={mt}")

    def raw_w(self, word: int, value: int) -> None:
        self.rtl.send(f"W {word} {value:#x}")

    def raw_tick(self, n: int) -> None:
        self.rtl.send(f"T {n}")

    def raw_r(self, word: int) -> int:
        self.rtl.send(f"R {word}")
        line = self.rtl.readline().split()
        self.check(line[0] == "READ", "raw read")
        return int(line[1], 16)

    def raw_resps(self) -> list[dict]:
        self.rtl.send("RESPS")
        head = self.rtl.readline().split()
        self.check(head[0] == "RESPS", "raw RESPS")
        out = []
        for _ in range(int(head[1])):
            p = self.rtl.readline().split()
            self.check(p[0] == "RESP", "raw RESP")
            out.append(dict(seq=int(p[1]), asid=int(p[2]), vmid=int(p[3]),
                            va=int(p[4]), pages=int(p[5]), access=int(p[6]),
                            perm=int(p[7]), code=int(p[8]),
                            paddr=int(p[9]), faultCode=int(p[10]),
                            pagesDone=int(p[11])))
        return out

    def raw_xreqs(self) -> list[dict]:
        self.rtl.send("XREQS")
        head = self.rtl.readline().split()
        self.check(head[0] == "XREQS", "raw XREQS")
        out = []
        for _ in range(int(head[1])):
            p = self.rtl.readline().split()
            self.check(p[0] == "XREQ", "raw XREQ")
            out.append(dict(va=int(p[1]), satp=int(p[2]), write=int(p[3]),
                            exec_=int(p[4]), user=int(p[5]), sum_=int(p[6]),
                            mxr=int(p[7]), vmid=int(p[8]), ctx=int(p[9]),
                            engine=int(p[10])))
        return out

    def sync_invs(self, what: str) -> None:
        self.rtl.send("INVS")
        head = self.rtl.readline().split()
        self.check(head[0] == "INVS", "INVS header")
        n = int(head[1])
        rt = []
        for _ in range(n):
            p = self.rtl.readline().split()
            self.check(p[0] == "INV", "INV line")
            rt.append(dict(scope=int(p[1]), asid=int(p[2]), vmid=int(p[3]),
                           va=int(p[4]), pages=int(p[5])))
        mt = [dict(x) for x in self.m.inv_log[self.inv_seen:]]
        self.inv_seen = len(self.m.inv_log)
        self.check(rt == mt, f"{what} invs rtl={rt} model={mt}")

    def config_desc(self, opcode=0, access=0, perm=0b1001, form=0, scope=0,
                    asid=1, vmid=2, user=1, pages=1, timeout=16, retries=2,
                    va=0x40000000) -> None:
        desc = (opcode | (access << 2) | (perm << 5) | (form << 9) |
                (scope << 11) | ((asid & 0x1FF) << 13) |
                ((vmid & 0xFF) << 22) | ((user & 1) << 30))
        rt = (pages & 0xFF) | ((timeout & 0xFFFF) << 8) | ((retries & 0xF) << 24)
        self.write(am.DESC, desc)
        if opcode == am.OP_PRG or scope == am.SCOPE_VA:
            self.write(am.VA_LO, va & 0xFFFFFFFF)
            self.write(am.VA_HI, (va >> 32) & 0xFFFFFFFF)
            self.write(am.RANGE_TIMEOUT, rt)
        else:
            self.write(am.RANGE_TIMEOUT, rt)

    def doorbell(self) -> None:
        self.write(am.DOORBELL, 1)


def run_tests() -> int:
    d = Diff()
    try:
        # capability / reset
        d.tag = "reset"
        d.sync("reset")
        d.check(d.read(am.CAP) == am.CAP_VALUE, "CAP extended value")
        d.write(am.CTL, 1)

        # Basic PRG with response queue capture.
        d.tag = "prg-basic"
        d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ,
                      perm=0b1001, asid=3, vmid=4, pages=1, timeout=20,
                      retries=1, va=0x40000000)
        d.doorbell()
        d.tick(4)
        d.sync("basic")
        d.sync_resps("basic")
        d.check(len(d.m.resp_log) == 1 and d.m.resp_log[0]["seq"] == 0,
                "one response seq 0")
        d.tick(2)
        d.sync_resps("basic-idle")
        d.check(d.read(7) & 0x4, "idle after drain")

        # Multiple ordered PRGs with response queue backpressure.
        d.tag = "resp-queue"
        d.set_input("prg_ready", False)
        for i in range(4):
            d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_WRITE,
                          perm=0b1011, asid=5 + i, vmid=6 + i, pages=1,
                          timeout=30, retries=2, va=0x40000000 + i * 0x1000)
            d.doorbell()
            d.tick(4)
            d.sync(f"resp fill {i}")
        d.tick(4)
        d.sync("resp full")
        d.check(((d.read(7) >> 12) & 0xF) == 4, "response queue full count 4")
        d.set_input("prg_ready", True)
        d.tick(6)
        d.sync("resp drained")
        d.sync_resps("resp queue")
        d.check(len(d.m.resp_log) == 5, "5 responses total")
        d.set_input("prg_ready", True)
        d.tick(3)

        # Hold-induced timeout/retry then clean release.
        d.tag = "timeout-retry"
        d.write(am.CTL, 3)  # enable + hold
        d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ, perm=0b1001,
                      asid=9, vmid=10, pages=1, timeout=3, retries=2,
                      va=0x50000000)
        d.doorbell()
        d.tick(8)
        d.sync("timeout-retry")
        d.check(d.m.timeouts >= 2 and d.m.retries_total >= 2, "timeouts/retries")
        d.write(am.CTL, 1)
        d.tick(4)
        d.sync("timeout-release")
        d.sync_resps("timeout-release")
        d.sync_invs("no-invs")
        d.check(d.m.resp_log[-1]["seq"] == 5, "retry response seq 5")

        # Retry-exhausted terminal failure pushes failure response.
        d.tag = "retry-exhaust"
        d.write(am.CTL, 3)
        d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ, perm=0b1001,
                      asid=11, vmid=12, pages=1, timeout=2, retries=0,
                      va=0x60000000)
        d.doorbell()
        d.tick(5)
        d.sync("retry-exhaust-hold")
        d.write(am.CTL, 1)
        d.tick(3)
        d.sync("retry-exhaust-rel")
        d.sync_resps("retry-exhaust")
        last = d.m.resp_log[-1]
        d.check(last["responseCode"] == am.RESP_FAILURE, "failure response")
        d.check((d.m.last_comp["faulted"] and d.m.last_comp["exhausted"]),
                "terminal evidence")

        # Abort a held PRG: response code 3 (aborted) and fault code 12.
        d.tag = "abort-prg"
        d.write(am.CTL, 3)
        d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ, perm=0b1001,
                      asid=13, vmid=14, pages=1, timeout=100, retries=2,
                      va=0x70000000)
        d.doorbell()
        d.tick(2)
        d.sync("pre-abort")
        d.write(am.CTL, 0xB)  # enable + hold + abort pulse
        d.tick(1)
        d.sync("abort-prg")
        d.write(am.CTL, 1)
        d.tick(2)
        d.sync("abort-prg-release")
        d.sync_resps("abort-prg")
        d.check(d.m.resp_log[-1]["responseCode"] == am.RESP_ABORTED,
                "aborted response code")
        d.check(d.m.last_fault["code"] == am.FAULT_ABORTED,
                "aborted fault code")

        # Full response queue terminal failure drop + evidence.
        d.tag = "resp-full-fail"
        d.write(am.CTL, 1)
        w0 = ((d.read(10) >> 16) & 0xFF)  # timeout count base
        d.set_input("prg_ready", False)
        for i in range(4):
            d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ,
                          perm=0b1001, asid=20 + i, vmid=20, pages=1,
                          timeout=20, retries=1, va=0x80000000 + i * 0x1000)
            d.doorbell()
            d.tick(4)
        d.tick(2)
        # 5th PRG fills request queue and stalls on full response queue.
        d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ, perm=0b1001,
                      asid=30, vmid=30, pages=1, timeout=3, retries=0,
                      va=0x81000000)
        d.doorbell()
        d.tick(6)
        d.sync("resp-full-fail")
        d.set_input("prg_ready", True)
        d.tick(8)
        d.sync("resp-full-drain")
        d.sync_resps("resp-full-drain")
        d.check(d.m.last_fault["code"] == am.FAULT_RETRY_EXHAUSTED,
                "full fail code")

        # PRGI scope pulses and shared drain coordination.
        d.tag = "prgi-scopes"
        d.write(am.CTL, 1)
        for scope, asid, vmid, va, pages, code in (
            (am.SCOPE_ASID, 7, 0, 0, 1, 0),
            (am.SCOPE_VMID, 0, 0x33, 0, 1, 0),
            (am.SCOPE_VA, 4, 0x44, 0x40000000, 2, 0),
            (am.SCOPE_GLOBAL, 0, 0, 0, 1, 0),
        ):
            d.config_desc(opcode=am.OP_PRGI, access=am.ACCESS_READ,
                          perm=0b1001, scope=scope, asid=asid, vmid=vmid,
                          pages=pages, timeout=16, retries=1, va=va)
            d.doorbell()
            d.tick(5)
            d.sync(f"prgi {scope}")
            d.sync_invs(f"prgi {scope}")

        # Shared drain coordination: startBlock holds, invBusy defers, invAck
        # completes; then abort while waiting for ack.
        d.tag = "shared-drain"
        d.set_input("start_block", True)
        d.config_desc(opcode=am.OP_PRGI, access=am.ACCESS_READ,
                      perm=0b1001, scope=am.SCOPE_ASID, asid=0x55,
                      vmid=0, pages=1, timeout=50, retries=1)
        d.doorbell()
        d.tick(3)
        d.sync("startblock")
        d.set_input("start_block", False)
        d.set_input("inv_busy", True)
        d.tick(3)
        d.sync("invbusy")
        d.set_input("inv_busy", False)
        d.tick(2)
        d.sync("invdispatch")
        d.sync_invs("invdispatch")
        d.set_input("inv_ack", True)
        d.tick(1)
        d.sync("invack")
        d.set_input("inv_ack", False)
        d.tick(2)
        d.sync("inv-done")

        # Abort PRGI waiting for ack: no broadcast, terminal fault, retirement.
        d.tag = "abort-prgi"
        d.write(am.CTL, 1)
        d.config_desc(opcode=am.OP_PRGI, access=am.ACCESS_READ,
                      perm=0b1001, scope=am.SCOPE_ASID, asid=0x66,
                      vmid=0, pages=1, timeout=50, retries=2)
        d.doorbell()
        d.tick(3)
        d.sync_invs("abort-prgi-pre")
        d.write(am.CTL, 0x9)  # enable + abort pulse
        d.tick(2)
        d.sync("abort-prgi")
        d.sync_invs("abort-prgi")
        d.check(d.m.last_fault["code"] == am.FAULT_ABORTED, "prgi abort code")

        # Doorbell validation rejects with full queue and registered evidence.
        d.tag = "validation"
        d.write(am.CTL, 1)
        d.write(am.IRQ, 3 | (1 << 8) | (1 << 9))
        d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ, perm=0b0001,
                      asid=1, vmid=1, pages=1, timeout=4, retries=0,
                      va=0x40000000)
        d.doorbell()
        d.tick(4)
        d.write(am.IRQ, 3 | (1 << 8) | (1 << 9))
        # Queue full: enqueue four descriptors with prg_ready false and hold
        # off processing via CTL hold so they remain queued.
        d.set_input("prg_ready", False)
        d.write(am.CTL, 3)
        for i in range(4):
            d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ,
                          perm=0b1001, asid=40 + i, vmid=40, pages=1,
                          timeout=20, retries=1, va=0x90000000 + i * 0x1000)
            d.doorbell()
        d.config_desc(opcode=am.OP_PRG, access=am.ACCESS_READ, perm=0b1001,
                      asid=44, vmid=44, pages=1, timeout=20, retries=1,
                      va=0x91000000)
        d.doorbell()  # queue full reject
        d.tick(2)
        d.sync("queue-full")
        d.write(am.CTL, 1)  # release
        d.tick(20)
        d.sync("queue-drained")
        d.sync_resps("queue-drained")
        d.sync_invs("queue-drained")

        # --- Batch-15 residual: PRG translation state machine (fake
        # SharedMmu responder; full wired SharedMmu proof is in
        # tests/run_vaiommu_sim.py on the opt-in full simulator) ---
        d.tag = "prg-xlate"
        # Start a fresh RTL instance so the xlate state machine is checked
        # from the reset state without the earlier transport backlog.
        d.close()
        d.rtl = Rtl()
        d.rtl.send("PRGREADY 1")
        base_completed = d.raw_r(am.COMPLETED)
        d.rtl.send("XAUTO 1")
        d.rtl.send("XFAILPAGE 255")
        d.raw_w(am.CTL, 1 | (1 << 7) | (1 << 4))  # enable+translate+engine1
        base_va = 0x40000000
        d.raw_w(am.DESC, am.make_desc(opcode=am.OP_PRG,
                                      access=am.ACCESS_WRITE, perm=0b1011,
                                      asid=7, vmid=8, user=1))
        d.raw_w(am.VA_LO, base_va)
        d.raw_w(am.VA_HI, 0)
        d.raw_w(am.RANGE_TIMEOUT,
                am.make_range_timeout(pages=3, timeout=20, retries=1))
        d.raw_w(am.DOORBELL, 1)
        d.raw_tick(40)
        d.check((d.raw_r(am.STATUS) & 4) != 0, "xlate success idle")
        lc = d.raw_r(am.LAST_COMPLETION)
        d.check(((lc >> 12) & 3) == 0 and ((lc >> 15) & 1) == 0,
                f"xlate success completion {lc:#x}")
        rr = d.raw_resps()
        d.check(len(rr) == 1 and rr[0]["code"] == am.RESP_SUCCESS and
                rr[0]["paddr"] == 0x70000 and rr[0]["pagesDone"] == 3 and
                rr[0]["faultCode"] == 0, f"xlate success resp {rr}")
        xr = d.raw_xreqs()
        d.check(len(xr) == 3 and
                [x["va"] for x in xr] ==
                [base_va, base_va + 0x1000, base_va + 0x2000],
                f"xlate req VA order {xr}")
        d.check(all(x["satp"] == (7 << 44) and x["write"] == 1 and
                    x["user"] == 1 and x["vmid"] == 8 and
                    x["engine"] == 1 for x in xr),
                f"xlate request fields {xr}")

        # Translation fault on second page (fake responder page index 1):
        # response code 1 / fault code 2 / pagesDone 1, LAST_FAULT 13.
        d.rtl.send("XFAILPAGE 1")
        d.raw_w(am.DESC, am.make_desc(opcode=am.OP_PRG,
                                      access=am.ACCESS_WRITE, perm=0b1011,
                                      asid=9, vmid=10, user=1))
        d.raw_w(am.VA_LO, 0x50000000)
        d.raw_w(am.VA_HI, 0)
        d.raw_w(am.RANGE_TIMEOUT,
                am.make_range_timeout(pages=2, timeout=20, retries=1))
        d.raw_w(am.DOORBELL, 1)
        d.raw_tick(30)
        rr = d.raw_resps()
        d.check(len(rr) == 1 and rr[0]["code"] == am.RESP_TRANSLATE_FAULT and
                rr[0]["faultCode"] == 2 and rr[0]["pagesDone"] == 1,
                f"xlate fault resp {rr}")
        d.check((d.raw_r(am.LAST_FAULT) & 0xFF) == am.FAULT_TRANSLATION,
                "xlate fault code 13")
        d.check((d.raw_r(am.COMPLETED) & 0xFF) ==
                ((base_completed + 2) & 0xFF), "xlate completed base+2")

        # Invalid engine >5 rejects at the doorbell with code 1/no retire.
        d.raw_w(am.CTL, 1 | (1 << 7) | (7 << 4))
        d.raw_w(am.VA_LO, 0x60000000)
        d.raw_w(am.RANGE_TIMEOUT,
                am.make_range_timeout(pages=1, timeout=20, retries=1))
        d.raw_w(am.DOORBELL, 1)
        d.raw_tick(2)
        d.check((d.raw_r(am.LAST_FAULT) & 0xFF) == am.FAULT_BAD_DESC,
                "xlate bad engine fault")
        d.check((d.raw_r(am.COMPLETED) & 0xFF) ==
                ((base_completed + 2) & 0xFF), "xlate bad engine no retire")
    finally:
        d.close()
    print(f"PASS atspri_vai differential: {d.checks} checks, "
          f"{len(d.m.resp_log)} responses, {len(d.m.inv_log)} inv pulses, "
          f"completed={d.m.completed}")
    return 0


def _simulator_is_fresh() -> bool:
    """Reuse an already-built unit TB when every RTL/TB input predates it."""
    if not os.path.isfile(SIM):
        return False
    svs = sorted(Path(RTL_DIR).glob("*.sv"))
    if not any(p.name == "AtsPriVai.sv" for p in svs):
        return False
    inputs = list(svs)
    for pat in (['hw/src/main/scala/aurora/Config.scala', 'hw/src/main/scala/aurora/MMU.scala', 'hw/src/main/scala/aurora/AtsPri.scala', 'hw/src/main/scala/aurora/AtsPriVai.scala', 'hw/src/main/scala/aurora/AtsPriVaiGen.scala', 'tests/vaiommu/tb_atspri_vai.cpp']):
        inputs.extend(Path(ROOT).glob(pat))
    latest = max((p.stat().st_mtime for p in inputs if p.is_file()),
                 default=0.0)
    return os.path.getmtime(SIM) >= latest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    local_bin = os.path.join(ROOT, ".tools", "root", "usr", "bin")
    local_vbin = os.path.join(ROOT, ".tools", "root", "usr", "share",
                              "verilator", "bin")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(
        [p for p in (local_bin, local_vbin, env.get("PATH", "")) if p])
    env.setdefault("VERILATOR_ROOT",
                   os.path.join(ROOT, ".tools", "root", "usr", "share",
                                "verilator"))
    if not args.skip_build and not shutil.which("verilator", path=env["PATH"]):
        if args.skip_if_missing:
            print("SKIP: verilator not available")
            return 77
        raise SystemExit("verilator not available")
    os.makedirs(BUILD, exist_ok=True)

    def run(cmd: list[str], cwd: str = ROOT) -> None:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                              text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout + proc.stderr)
            raise SystemExit(f"command failed: {' '.join(cmd)}")

    if (not args.skip_build) and not _simulator_is_fresh():
        os.makedirs(os.path.dirname(LOCK), exist_ok=True)
        with open(LOCK, "w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            run([os.path.join(ROOT, "scripts", "sbt.sh"), "hw",
                 "runMain aurora.AtsPriVaiGen build/rtl-atspri-vai-unit"])
            svs = sorted(str(p) for p in Path(RTL_DIR).glob("*.sv"))
            if not any(p.endswith("AtsPriVai.sv") for p in svs):
                raise SystemExit(f"missing AtsPriVai.sv in {RTL_DIR}")
            os.makedirs(OBJ_DIR, exist_ok=True)
            run(["verilator", "--cc", "--exe", "--build", "-O1", "-j",
                 str(int(os.environ.get("JOBS", "2"))),
                 "--top-module", "AtsPriVai", "-Mdir", OBJ_DIR,
                 "-o", "atspri_vai_tb", "-Wno-fatal", "-Wno-WIDTH",
                 "-Wno-UNOPTFLAT", "-Wno-CASEINCOMPLETE", "-Wno-UNUSEDSIGNAL",
                 "-Wno-LATCH", "-Wno-MULTIDRIVEN", "-Wno-INFINITELOOP"]
                + svs + [os.path.join(ROOT, "tests", "vaiommu",
                                      "tb_atspri_vai.cpp")])
    if not os.path.isfile(SIM):
        raise SystemExit(f"missing simulator {SIM}")
    return run_tests()


if __name__ == "__main__":
    sys.exit(main())
