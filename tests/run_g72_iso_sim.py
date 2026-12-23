#!/usr/bin/env python3
"""G7.4 S7.2 full-RTL differential: protected multi-queue doorbell/MSI-X
routing, masking/coalescing, owner/generation/fault isolation and recovery.
Compares every register read and final memory dump against the independent
A2h/A2h.2 model (tests/multi_vector_irq.py).  Exit 77 without simulator.
"""
from __future__ import annotations
import argparse, os, re, struct, subprocess, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(ROOT,"tests"))
import multi_vector_irq as mvm
import protected_doorbell as pdm
DEFAULT_SIM=os.path.join(ROOT,"build","obj_dir","aurora_sim")
REG_RE=re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
L2_CTL=0x1300; L2_STATUS=0x1304
TGT=[0x30000,0x31000,0x32000,0x33000]; TGT_SIZE=0x80

class Script:
    def __init__(self): self.lines=[]
    def w(self,a,v): self.lines.append(f"W 0x{a:x} 0x{v&0xffffffff:x}")
    def wait(self,a,m,v,n=400000): self.lines.append(f"X 0x{a:x} 0x{m:x} 0x{v:x} {n}")
    def c(self,n): self.lines.append(f"C {n}")
    def rg(self,a): self.lines.append(f"RG 0x{a:x}")
    def dump(self,a,n,p): self.lines.append(f"D 0x{a:x} 0x{n:x} {p}")
    def flush(self): self.w(L2_CTL,3); self.c(8); self.wait(L2_STATUS,2,0)
    def text(self): return "E\n"+"\n".join(self.lines)+"\n"

class Rig:
    def __init__(self,out):
        self.mem=bytearray(0x80000)
        for base in TGT:
            for off in range(0,TGT_SIZE,4):
                struct.pack_into("<I",self.mem,base+off,0x5A5A0000|(off&0xffff))
        self.m=mvm.MultiVectorDoorbellModel(self.mem)
        self.sc=Script(); self.reads=[]; self.dumps=[]; self.out=out
    def sync(self):
        if self.m.busy or self.m.mv_busy:
            self.m.settle()
            self.sc.wait(pdm.MSI_DELIVERED,0xffffffff,self.m.msi_delivered)
            self.sc.wait(mvm.MV_DELIVERED_TOTAL,0xffffffff,self.m.mv_delivered_total)
            self.sc.c(4)
    def wr(self,a,v):
        self.sc.w(a,v); self.m.write(a,v); self.sync()
    def rd(self,name,a):
        self.sc.rg(a); self.reads.append((name,a,self.m.read(a)))
    def dump(self,name,base):
        self.sync(); self.sc.flush(); p=os.path.join(self.out,name+".bin")
        self.sc.dump(base,TGT_SIZE,p)
        self.dumps.append((name,base,p,bytes(self.m.mem[base:base+TGT_SIZE])))
    def reg(self,a,v): self.wr(a,v)

def arm(rig,q,owner,base,size,engine=0):
    for a,v in ((pdm.Q_SEL,q),(pdm.Q_BASE_LO,base),(pdm.Q_SIZE,size),
                (pdm.Q_OWNER,owner),(pdm.Q_ATTR,engine),(pdm.Q_ARM,1)):
        rig.wr(a,v)
    rig.wr(pdm.Q_SEL,q); rig.rd(f"q{q}_state_arm",pdm.Q_STATE)
    gen=(rig.m.read(pdm.Q_STATE)>>4)&0xf
    rig.wr(pdm.Q_SEL,0)
    return gen

def route_word(mp):
    r=0
    for src,vec in mp.items(): r |= (vec&7)<<(3*src)
    return r

def vec_cfg(rig,vec,addr,data,mask=None,src_route=None,src_mask=None,
            enable=True,ctl_clear=False):
    for a,v in ((mvm.MV_VEC_SEL,vec),(mvm.MV_VEC_ADDR_LO,addr),
                (mvm.MV_VEC_ADDR_HI,0),(mvm.MV_VEC_DATA,data)):
        rig.wr(a,v)
    if src_route is not None: rig.wr(mvm.MV_SRC_ROUTE,src_route)
    if src_mask is not None: rig.wr(mvm.MV_SRC_MASK,src_mask)
    if ctl_clear: rig.wr(mvm.MV_CTL,2)
    cur_e=rig.m.mv_vec_enable; cur_m=rig.m.mv_vec_mask
    ne=(cur_e | (1<<vec)) if enable else (cur_e & ~(1<<vec))
    nm=cur_m if mask is None else ((cur_m | (1<<vec)) if mask else
                                   (cur_m & ~(1<<vec)))
    rig.wr(mvm.MV_VEC_ENABLE,ne); rig.wr(mvm.MV_VEC_MASK,nm)
    rig.wr(mvm.MV_CTL,1)

def build(out):
    rig=Rig(out); m=rig.m
    # defaults
    for name,a in (("a2h_cap",pdm.CAP),("a2h_ctl",pdm.CTL),("a2h_status",pdm.STATUS),
                   ("a2h_faults",pdm.FAULTS),("mv_cap",mvm.MV_CAP),
                   ("mv_ctl",mvm.MV_CTL),("mv_status",mvm.MV_STATUS),
                   ("mv_faults",mvm.MV_FAULTS),("mv_vec_enable",mvm.MV_VEC_ENABLE),
                   ("mv_vec_mask",mvm.MV_VEC_MASK),("mv_src_route",mvm.MV_SRC_ROUTE),
                   ("mv_src_mask",mvm.MV_SRC_MASK),("mv_delivered",mvm.MV_DELIVERED_TOTAL)):
        rig.rd("d_"+name,a)
    # two process domains own q0/q1 (A) and q2/q3 (B); arm q0/q2.
    gen0=arm(rig,0,0xA1,0x40000,0x100,0)
    gen2=arm(rig,2,0xB2,0x42000,0x100,0)
    rig.wr(pdm.CTL,1)  # enable doorbell
    def dbword(q,gen,owner,tail): return q|((gen&0xf)<<4)|((owner&0xff)<<8)|((tail&0xffff)<<16)
    rig.wr(pdm.DB_RING,dbword(0,gen0,0xA1,0))
    rig.rd("faults_after_valid_q0",pdm.FAULTS)
    rig.rd("q0_state_accept",pdm.Q_STATE)
    # owner mismatch on q0, stale generation on q2, then isolate faults.
    rig.wr(pdm.Q_SEL,0); rig.wr(pdm.DB_RING,dbword(0,gen0,0xB2,0))
    rig.rd("q0_owner_reason",pdm.Q_STATE)
    rig.rd("f_fault_code",pdm.LAST_FAULT)
    rig.wr(pdm.Q_SEL,2); rig.wr(pdm.DB_RING,dbword(2,(gen2+1)&0xf,0xB2,0))
    rig.rd("q2_stale_reason",pdm.Q_STATE)
    rig.rd("f2_fault_code",pdm.LAST_FAULT)
    rig.wr(pdm.CTL,5)  # enable + clear fault latch
    rig.wr(pdm.Q_SEL,2); rig.wr(pdm.DB_RING,dbword(2,gen2,0xB2,0))
    rig.rd("q2_state_accept",pdm.Q_STATE)
    rig.rd("accepted_total",pdm.DB_ACCEPTED)
    # multi-vector table: v0 q0, v2 q2, v4 fault, v5 reroute; matrices.
    route=route_word({0:0,2:2,8:4})
    rig.wr(mvm.MV_VEC_MASK,0xff)
    for vec,base,data in ((0,TGT[0],0x11111111),(2,TGT[1],0x22222222),
                          (4,TGT[2],0x44444444),(5,TGT[3],0x55555555)):
        vec_cfg(rig,vec,base+4,data,mask=(vec in (0,4)),src_route=route,
                src_mask=0,enable=True,ctl_clear=(vec==0))
    rig.rd("mv_status_on",mvm.MV_STATUS); rig.rd("mv_vec_enable_on",mvm.MV_VEC_ENABLE)
    rig.rd("mv_vec_mask_on",mvm.MV_VEC_MASK)
    # q0 masked: two accepted doorbells coalesce into one pending bit.
    rig.wr(pdm.Q_SEL,0)
    rig.wr(pdm.DB_RING,dbword(0,gen0,0xA1,0x10))
    rig.wr(pdm.DB_RING,dbword(0,gen0,0xA1,0x20))
    rig.rd("masked_pending",mvm.MV_VEC_PENDING)
    rig.rd("masked_delivered",mvm.MV_DELIVERED_TOTAL)
    # unmask v0 -> one delivered write; ack and next event redelivers.
    rig.wr(mvm.MV_VEC_MASK,rig.m.mv_vec_mask & ~1)
    rig.rd("v0_delivered",mvm.MV_VEC_DELIVERED)
    rig.rd("v0_total",mvm.MV_DELIVERED_TOTAL)
    rig.dump("tgt_v0",TGT[0])
    rig.wr(mvm.MV_VEC_ACK,1)
    rig.rd("v0_pending_ack",mvm.MV_VEC_PENDING)
    rig.wr(mvm.MV_VEC_SEL,0); rig.wr(pdm.DB_RING,dbword(0,gen0,0xA1,0x30))
    rig.rd("v0_delivered2",mvm.MV_VEC_DELIVERED)
    rig.dump("tgt_v0_second",TGT[0])
    # q2 event routes to v2.
    rig.wr(pdm.Q_SEL,2); rig.wr(pdm.DB_RING,dbword(2,gen2,0xB2,0x10))
    rig.rd("v2_delivered",mvm.MV_VEC_DELIVERED)
    rig.dump("tgt_v2",TGT[1])
    # fault source routes to v4 masked; clear latch and unmask -> deliver.
    rig.wr(pdm.Q_SEL,0); rig.wr(pdm.DB_RING,dbword(0,gen0,0xB2,0))
    rig.rd("fault_pending",mvm.MV_VEC_PENDING)
    rig.rd("fault_v4_delivered",mvm.MV_VEC_DELIVERED)
    rig.wr(pdm.CTL,5)
    rig.wr(mvm.MV_VEC_MASK,rig.m.mv_vec_mask & ~(1<<4))
    rig.rd("v4_delivered",mvm.MV_VEC_DELIVERED)
    rig.dump("tgt_v4",TGT[2])
    # Negative multi-vector matrix: bad selector, address, reserved bits,
    # busy write and enable-without-address.
    rig.wr(mvm.MV_VEC_SEL,8); rig.rd("nv_bad_sel",mvm.MV_LAST_FAULT)
    rig.wr(mvm.MV_CTL,2)
    rig.wr(mvm.MV_VEC_SEL,7)
    for tag,bad in (("zero",0),("align",TGT[3]+6),("limit",0x10000000),
                    ("over",0x10000004)):
        rig.wr(mvm.MV_VEC_ADDR_LO,bad); rig.rd(f"nv_addr_{tag}",mvm.MV_LAST_FAULT)
        rig.wr(mvm.MV_CTL,2)
    rig.wr(mvm.MV_VEC_ADDR_LO,TGT[3]+4)
    rig.wr(mvm.MV_VEC_ADDR_HI,1); rig.rd("nv_addr_hi",mvm.MV_LAST_FAULT)
    rig.wr(mvm.MV_CTL,2)
    rig.wr(mvm.MV_VEC_ADDR_HI,0)
    rig.wr(mvm.MV_VEC_ENABLE,0x80); rig.rd("nv_enable_no_addr",mvm.MV_LAST_FAULT)
    rig.wr(mvm.MV_CTL,2)
    rig.wr(mvm.MV_VEC_ENABLE,rig.m.mv_vec_enable | 0x20)
    rig.wr(mvm.MV_CTL,4); rig.rd("nv_reserved",mvm.MV_LAST_FAULT)
    rig.wr(mvm.MV_CTL,2)
    # Recovery + reroute: q0 now routes to vector 5 (unused) and delivers.
    route2=route_word({0:5,2:2,8:4})
    rig.wr(mvm.MV_SRC_ROUTE,route2)
    rig.wr(mvm.MV_CTL,1)
    rig.wr(mvm.MV_VEC_MASK,rig.m.mv_vec_mask & ~(1<<5))
    rig.wr(pdm.Q_SEL,0); rig.wr(pdm.DB_RING,dbword(0,gen0,0xA1,0x40))
    rig.rd("v5_delivered",mvm.MV_VEC_DELIVERED)
    rig.dump("tgt_v5",TGT[3])
    rig.rd("final_src_route",mvm.MV_SRC_ROUTE)
    rig.rd("final_last_vec",mvm.MV_LAST_VEC)
    rig.rd("final_last_source",mvm.MV_LAST_SOURCE)
    return rig

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--sim",default=DEFAULT_SIM)
    ap.add_argument("--out-dir",default=os.path.join(ROOT,"build","g72_iso"))
    args=ap.parse_args(); sim=os.path.abspath(args.sim)
    if not os.path.isfile(sim): print("SKIP g72_iso_rtl: simulator missing"); return 77
    os.makedirs(args.out_dir,exist_ok=True); rig=build(args.out_dir)
    img=os.path.join(args.out_dir,"image.bin"); sp=os.path.join(args.out_dir,"script.sim")
    open(img,"wb").write(bytes(rig.mem)); open(sp,"w").write(rig.sc.text())
    r=subprocess.run([sim,"--image",img,"--script",sp,"--max-cycles","4000000"],cwd=ROOT,capture_output=True,text=True)
    out=r.stdout+r.stderr
    if r.returncode!=0:
        sys.stderr.write(out[-3000:]); print("FAIL sim exit",r.returncode); return 1
    vals=[int(v,16) for _a,v in REG_RE.findall(out)]
    refs=[int(a,16) for a,_v in REG_RE.findall(out)]
    if len(vals)!=len(rig.reads):
        sys.stderr.write(out[-3000:]); print("FAIL read count",len(vals),len(rig.reads)); return 1
    for i,((name,addr,exp),got,ref) in enumerate(zip(rig.reads,vals,refs)):
        if ref!=addr or got!=(exp&0xffffffff):
            print(f"FAIL read {i} {name} @0x{ref:x} got 0x{got:08x} exp 0x{exp:08x}"); return 1
    for name,base,path,exp in rig.dumps:
        if not os.path.isfile(path): print("FAIL missing dump",name); return 1
        got=open(path,"rb").read()
        if got!=exp:
            print("FAIL dump differs",name); return 1
    cyc=re.search(r"cycles=(\d+)",out)
    print(f"PASS g72_iso_rtl: cycles={cyc.group(1) if cyc else 0} "
          f"reads={len(rig.reads)} dumps={len(rig.dumps)} "
          f"accepted={rig.m.db_accepted} faults={rig.m.faults+rig.m.mv_faults} "
          f"mv_delivered={rig.m.mv_delivered_total}")
    return 0

if __name__=="__main__": sys.exit(main())
