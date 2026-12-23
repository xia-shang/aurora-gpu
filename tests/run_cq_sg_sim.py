#!/usr/bin/env python3
"""G7.4b full-RTL differential: scatter-gather multi-ring CQ writer/DMA.

Drives the real Verilator AuroraTop through the CQ_* window and compares
every register read and final device-memory dump against
tests/multi_ring_cq.py. Exits 77 when the simulator is absent.
"""
from __future__ import annotations
import argparse, os, re, struct, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import multi_ring_cq as cqm

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
L2_CTL, L2_STATUS = 0x1300, 0x1304


class Script:
    def __init__(self): self.lines = []
    def w(self, a, v): self.lines.append(f"W 0x{a:x} 0x{v & 0xffffffff:x}")
    def c(self, n): self.lines.append(f"C {n}")
    def rg(self, a): self.lines.append(f"RG 0x{a:x}")
    def wait(self, a, m, v, n=400000):
        self.lines.append(f"X 0x{a:x} 0x{m:x} 0x{v:x} {n}")
    def dump(self, a, n, p): self.lines.append(f"D 0x{a:x} 0x{n:x} {p}")
    def flush_l2(self):
        self.w(L2_CTL, 3); self.c(8); self.wait(L2_STATUS, 2, 0)
    def text(self): return "E\n" + "\n".join(self.lines) + "\n"


class Rig:
    def __init__(self, out_dir):
        self.mem = bytearray(0x100000)
        for i in range(256):
            struct.pack_into("<I", self.mem, 0x60000 + 4 * i,
                             0xA5000000 + i)
        self.model = cqm.MultiRingCqModel(self.mem)
        self.sc = Script()
        self.reads = []   # (name, addr, expected, mask)
        self.dumps = []
        self.out = out_dir

    def wr(self, a, v, wait=True):
        self.sc.w(a, v)
        self.model.write(a, v)
        if wait and a == cqm.SG_CTL:
            self.sc.wait(cqm.STATUS, 2, 0)
            self.sc.c(2)

    def rd(self, name, a, cmp=True, mask=0xffffffff):
        self.sc.rg(a)
        self.reads.append((name, a, self.model.read(a), mask, cmp))

    def dump(self, name, a, n):
        self.sc.c(2)
        p = os.path.join(self.out, name + ".bin")
        self.sc.dump(a, n, p)
        self.dumps.append((name, a, n, p))

    def put_entry(self, a, ring, words, src, irq=False, abort=False):
        base = self.model.rd32(0)
        w0 = ring | (words << 8) | ((1 if irq else 0) << 16) | \
             ((1 if abort else 0) << 17)
        for off, val in ((0, w0), (4, 0), (8, src), (12, 0),
                         (16, 0), (20, 0), (24, 0), (28, 0)):
            struct.pack_into("<I", self.mem, a + off, val & 0xffffffff)
        self.sc.lines.append(f"S 0x{a:x} 0x{w0:x}")
        self.sc.lines.append(f"S 0x{a + 8:x} 0x{src:x}")
        # model already shares the same bytearray 'mem' passed on init;
        # write directly through model.mem too (same object).
        self.model.wr32(a, w0); self.model.wr32(a + 8, src)

    def cfg_ring(self, ring, base, size):
        self.wr(cqm.RING_SEL, ring)
        self.wr(cqm.RING_BASE_LO, base)
        self.wr(cqm.RING_BASE_HI, 0)
        self.wr(cqm.RING_CFG, size)


def build(out_dir):
    rig = Rig(out_dir)
    m, sc = rig.model, rig.sc
    # Defaults.
    for name, addr in (("cap", cqm.CAP), ("ctl", cqm.CTL),
                       ("status", cqm.STATUS), ("faults", cqm.FAULTS),
                       ("last_fault", cqm.LAST_FAULT),
                       ("fault_addr_lo", cqm.FAULT_ADDR_LO),
                       ("fault_addr_hi", cqm.FAULT_ADDR_HI),
                       ("fault_data", cqm.FAULT_DATA),
                       ("ring_sel", cqm.RING_SEL),
                       ("ring_base_lo", cqm.RING_BASE_LO),
                       ("ring_base_hi", cqm.RING_BASE_HI),
                       ("ring_cfg", cqm.RING_CFG),
                       ("ring_state", cqm.RING_STATE),
                       ("sg_addr_lo", cqm.SG_ADDR_LO),
                       ("sg_addr_hi", cqm.SG_ADDR_HI),
                       ("sg_ctl", cqm.SG_CTL)):
        rig.rd("d_" + name, addr)
    # Control/config fault matrix.
    rig.wr(cqm.CTL, 0x100); rig.rd("f_resv", cqm.LAST_FAULT)
    rig.wr(cqm.CTL, 0x4)
    rig.wr(cqm.RING_SEL, 4); rig.rd("f_sel", cqm.LAST_FAULT)
    rig.rd("sel_kept", cqm.RING_SEL)
    rig.wr(cqm.SG_ADDR_LO, 0x70000)
    rig.wr(cqm.SG_CTL, 0); rig.rd("f_cnt0", cqm.LAST_FAULT)
    rig.wr(cqm.CTL, 0x4)
    rig.wr(cqm.SG_CTL, 1); rig.rd("f_disabled", cqm.LAST_FAULT)
    rig.wr(cqm.CTL, 0x4)
    rig.wr(cqm.CTL, 3)
    rig.wr(cqm.RING_SEL, 1); rig.wr(cqm.RING_BASE_LO, 0x81001)
    rig.wr(cqm.RING_CFG, 0x100)
    rig.put_entry(0x71000, 1, 1, 0x60000)
    rig.wr(cqm.SG_ADDR_LO, 0x71000)
    rig.wr(cqm.SG_CTL, 1); rig.rd("f_ringcfg", cqm.LAST_FAULT)
    rig.wr(cqm.CTL, 5)
    rig.wr(cqm.RING_SEL, 2); rig.wr(cqm.RING_BASE_LO, 0x82000)
    rig.wr(cqm.RING_CFG, 0x100)
    rig.put_entry(0x72000, 2, 9, 0x60000)
    rig.wr(cqm.SG_ADDR_LO, 0x72000); rig.wr(cqm.SG_CTL, 1)
    rig.rd("f_entry_words", cqm.LAST_FAULT)
    rig.wr(cqm.CTL, 5)
    rig.put_entry(0x72000, 2, 1, 0x60002)
    rig.wr(cqm.SG_CTL, 1); rig.rd("f_src", cqm.LAST_FAULT)
    rig.rd("f_src_addr", cqm.FAULT_ADDR_LO)
    rig.wr(cqm.CTL, 5)
    # Configure four independent rings.
    rig.cfg_ring(0, 0x80000, 0x100)
    rig.cfg_ring(1, 0x81000, 0x100)
    rig.cfg_ring(2, 0x82000, 0x100)
    rig.cfg_ring(3, 0x83000, 0x100)
    for r in range(4):
        rig.wr(cqm.RING_SEL, r)
        rig.rd(f"cfg_base{r}", cqm.RING_BASE_LO)
        rig.rd(f"cfg_size{r}", cqm.RING_CFG)
    # Multi-ring interleaved list with IRQ + abort flag, prefix commit.
    rig.put_entry(0x70000, 0, 2, 0x60000, irq=True)
    rig.put_entry(0x70020, 1, 4, 0x60010, irq=True)
    rig.put_entry(0x70040, 0, 1, 0x60020, abort=True)
    rig.put_entry(0x70060, 2, 3, 0x60030, irq=True)
    rig.wr(cqm.SG_ADDR_LO, 0x70000)
    rig.wr(cqm.SG_CTL, 4)
    rig.rd("status_abort", cqm.STATUS)
    rig.rd("faults_abort", cqm.FAULTS)
    for r, tail, cnt in ((0, 12, 2), (1, 16, 1), (2, 0, 0)):
        rig.wr(cqm.RING_SEL, r)
        rig.rd(f"r{r}_state", cqm.RING_STATE)
    rig.rd("sg_ctl_low", cqm.SG_CTL, mask=0xffff)
    rig.rd("sg_ctl_latency", cqm.SG_CTL, cmp=False)
    rig.dump("ring0", 0x80000, 0x40)
    rig.dump("ring1", 0x81000, 0x40)
    rig.dump("ring2_untouched", 0x82000, 0x20)
    # Wipe ring0 isolation; ring1 preserved; bad SG addr fault then latch.
    rig.wr(cqm.RING_SEL, 0); rig.wr(cqm.CTL, 0x23)
    rig.wr(cqm.RING_SEL, 0); rig.rd("wiped_r0", cqm.RING_STATE)
    rig.wr(cqm.RING_SEL, 1); rig.rd("kept_r1", cqm.RING_STATE)
    rig.wr(cqm.SG_ADDR_LO, 0x70041); rig.wr(cqm.SG_CTL, 1)
    rig.rd("f_badsg", cqm.LAST_FAULT)
    rig.wr(cqm.SG_ADDR_LO, 0x70000); rig.wr(cqm.SG_CTL, 1)
    rig.rd("f_latched", cqm.LAST_FAULT)
    rig.wr(cqm.CTL, 0x0d)
    rig.rd("irq_cleared", cqm.STATUS)
    # Overflow/backpressure on a small ring while other rings stay valid.
    rig.cfg_ring(2, 0x82000, 64)
    for e in range(3):
        rig.put_entry(0x73000 + e * 32, 2, 8, 0x60000)
    rig.wr(cqm.SG_ADDR_LO, 0x73000); rig.wr(cqm.SG_CTL, 3)
    rig.rd("overflow_status", cqm.STATUS)
    rig.rd("overflow_fault", cqm.LAST_FAULT)
    rig.rd("overflow_data", cqm.FAULT_DATA)
    rig.wr(cqm.RING_SEL, 2); rig.rd("overflow_ring", cqm.RING_STATE)
    rig.dump("ring2_partial", 0x82000, 0x40)
    # Clear fault and verify another ring still works.
    rig.wr(cqm.CTL, 0x07)
    rig.put_entry(0x74000, 3, 2, 0x60080, irq=True)
    rig.wr(cqm.SG_ADDR_LO, 0x74000); rig.wr(cqm.SG_CTL, 1)
    rig.rd("after_fault_status", cqm.STATUS)
    rig.dump("ring3", 0x83000, 0x10)
    # Reset engine clears config/evidence but not device memory.
    rig.wr(cqm.CTL, 0x80)
    for name, addr in (("reset_ctl", cqm.CTL), ("reset_status", cqm.STATUS),
                       ("reset_faults", cqm.FAULTS),
                       ("reset_ring", cqm.RING_STATE),
                       ("reset_sg_ctl", cqm.SG_CTL)):
        rig.rd(name, addr)
    rig.dump("ring3_after_reset", 0x83000, 0x10)
    sc.flush_l2()
    return rig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=DEFAULT_SIM)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "build", "cq_sg"))
    args = ap.parse_args()
    sim = os.path.abspath(args.sim)
    if not os.path.isfile(sim) or not os.access(sim, os.X_OK):
        print("SKIP cq_sg_rtl: simulator not built")
        return 77
    os.makedirs(args.out_dir, exist_ok=True)
    rig = build(args.out_dir)
    img = os.path.join(args.out_dir, "image.bin")
    sph = os.path.join(args.out_dir, "script.sim")
    with open(img, "wb") as f: f.write(bytes(rig.mem))
    with open(sph, "w") as f: f.write(rig.sc.text())
    p = subprocess.run([sim, "--image", img, "--script", sph,
                        "--max-cycles", "4000000"],
                       cwd=ROOT, capture_output=True, text=True)
    out = p.stdout + p.stderr
    if p.returncode != 0:
        sys.stderr.write(out[-4000:]); print("FAIL simulator exit", p.returncode)
        return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    refs = [int(a, 16) for a, _v in REG_RE.findall(out)]
    if len(vals) != len(rig.reads):
        sys.stderr.write(out[-4000:])
        print(f"FAIL read count {len(vals)} != {len(rig.reads)}"); return 1
    checked = 0
    for i, ((name, addr, exp, mask, cmp), got, ref) in enumerate(
            zip(rig.reads, vals, refs)):
        if ref != addr:
            print(f"FAIL read {i} {name}: addr 0x{ref:x} != 0x{addr:x}"); return 1
        if not cmp:
            lat = (got >> 16) & 0xffff
            if not (1 <= lat <= 0xffff):
                print(f"FAIL {name}: latency field {lat} out of range")
                return 1
            print(f"  {name}: latency_cycles={lat} submitted={(got & 0xffff)}")
            continue
        if (got & mask) != (exp & mask):
            print(f"FAIL {name}: got 0x{got:08x} expected 0x{exp:08x} mask 0x{mask:x}")
            return 1
        checked += 1
    dchecks = 0
    for name, addr, n, path in rig.dumps:
        if not os.path.isfile(path):
            print(f"FAIL dump missing {name}"); return 1
        got = open(path, "rb").read()
        exp = bytes(rig.model.mem[addr:addr + n])
        if got != exp:
            for j in range(0, n, 4):
                g = struct.unpack_from("<I", got, j)[0]
                e = struct.unpack_from("<I", exp, j)[0]
                if g != e:
                    print(f"FAIL dump {name} off {j}: got {g:08x} exp {e:08x}")
                    return 1
            print(f"FAIL dump {name} length {len(got)} != {n}"); return 1
        dchecks += 1
    cyc = re.search(r"cycles=(\d+)", out)
    print(f"PASS cq_sg_rtl: cycles={cyc.group(1) if cyc else 0} "
          f"reads={checked} dumps={dchecks} faults={rig.model.faults} "
          f"submitted={rig.model.submitted}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
