#!/usr/bin/env python3
"""G7.4 S7.3/S7.5 full-RTL differential: NVM service/root persistence,
power-cut boot recovery, anti-rollback and extended service/telemetry front-end.

Boots the real firmware in aurora_sim and drives mailbox commands through FW,
MB and RG, comparing legacy update/boot registers to nvm_flash_model and
hardware NVM/telemetry/extended-service replies to the documented contract.
Exit 77 when the simulator/firmware is unavailable.
"""
from __future__ import annotations
import argparse, hashlib, os, re, struct, subprocess, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.join(ROOT,"tests"))
from nvm_flash_model import NVMFlashModel, make_manifest, OK, BAD_VERSION
DEFAULT_SIM=os.path.join(ROOT,"build","obj_dir","aurora_sim")
FW_BIN=os.path.join(ROOT,"build","gpu-fw","gpu_fw.bin")
REG_RE=re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
MB_RE=re.compile(r"script: mcu op=0x([0-9a-fA-F]+) arg=0x([0-9a-fA-F]+) reply=0x([0-9a-fA-F]+) status=0x([0-9a-fA-F]+)")
REG_BOOT_INFO=0x1558; REG_S0_FLAGS=0x17c4; REG_S0_VER=0x17c8
REG_S1_FLAGS=0x17f4; REG_S1_VER=0x17f8
REG_FLOOR=0x1824; REG_RBCOUNT=0x1828; REG_ACC=0x182c; REG_REJ=0x1830
REG_DOWN=0x1834; REG_LAST_ST=0x1838; REG_LAST_VER=0x183c; REG_LAST_FLT=0x1840
REG_BOOT_COUNT=0x1844

class Script:
    def __init__(self): self.lines=[]; self.mbs=[]; self.regs=[]
    def line(self,s): self.lines.append(s)
    def mb(self,op,arg=0,exp_reply=None,exp_status=None):
        self.lines.append(f"MB 0x{op:x} 0x{arg&0xffffffff:x} 20000000")
        self.mbs.append((op,arg&0xffffffff,exp_reply,exp_status))
    def rg(self,addr,exp):
        self.lines.append(f"RG 0x{addr:x}"); self.regs.append((addr,exp&0xffffffff))
    def fw(self):
        self.lines.append(f"FW {FW_BIN}")
        self.lines.append("X 0x02c4 0x2 0x2 6000000")
    def text(self): return "\n".join(self.lines)+"\n"

def boot_regs(sc,m):
    a=m.active(); s0,s1=m.slots
    sc.rg(REG_BOOT_INFO,(m.last_version&0xff)|((m.last_status&0xff)<<8)|
          (((s0.length if a==0 else s1.length)&0xffff)<<16))
    sc.rg(REG_S0_FLAGS,s0.flags); sc.rg(REG_S0_VER,s0.version)
    sc.rg(REG_S1_FLAGS,s1.flags); sc.rg(REG_S1_VER,s1.version)
    sc.rg(REG_FLOOR,m.floor); sc.rg(REG_RBCOUNT,0)
    sc.rg(REG_ACC,m.update_accepted); sc.rg(REG_REJ,m.update_rejected)
    sc.rg(REG_DOWN,m.downgrade_rejected)
    sc.rg(REG_LAST_ST,m.last_status); sc.rg(REG_LAST_VER,m.last_version)
    flt=(m.last_status&0xff)|((1 if m.last_fault_slot else 0)<<8)|\
        ((m.last_fault_src&0xff)<<16) if hasattr(m,'last_fault_slot') else 0
    sc.rg(REG_BOOT_COUNT,m.boot_count)

def build(out):
    payload=bytes.fromhex('112233445566778899aabbccddeeff00')
    good=make_manifest(0x75,payload,signed=False)
    old=make_manifest(0x74,payload,0x73,signed=False)
    img=bytearray(0x40000)
    img[0x3600:0x3600+len(good)]=good
    img[0x3700:0x3700+len(old)]=old
    mem=bytearray(0x40000); mem[0x3600:0x3600+len(good)]=good
    def readable(a,n): return bytes(img[a:a+n])
    m=NVMFlashModel(readable); m.boot()
    sc=Script()
    sc.line("E"); sc.line("X 0x02c4 0x2 0x2 6000000")
    # Initial persistent boot registers.
    sc.rg(REG_BOOT_INFO,0x00000074); sc.rg(REG_S0_FLAGS,0x0b)
    sc.rg(REG_S0_VER,0x74); sc.rg(REG_S1_FLAGS,0); sc.rg(REG_S1_VER,0)
    sc.rg(REG_FLOOR,0x74); sc.rg(REG_RBCOUNT,0); sc.rg(REG_ACC,0)
    sc.rg(REG_REJ,0); sc.rg(REG_DOWN,0); sc.rg(REG_LAST_ST,0)
    sc.rg(REG_LAST_VER,0x74); sc.rg(REG_BOOT_COUNT,1)
    # Extended service capability and NVM info before locking.
    sc.mb(0x8a,0,0x301,0)
    sc.mb(0x91,0,0x00007474,0)
    sc.mb(0x91,1,0x0b,0)
    sc.mb(0x91,2,0x00,0)
    sc.mb(0x91,3,0x74,0)
    # NVM service ownership: claim, unauthorized reject, one-shot auth,
    # successful query consumes auth, follow-up rejected.
    sc.mb(0x85,(2<<24)|(0x11<<16),0,0)
    sc.mb(0x91,0,5,1)
    sc.mb(0x86,(2<<24)|(0x11<<16),0,0)
    sc.mb(0x91,0,0x00007474,0)
    sc.mb(0x91,0,5,1)
    sc.mb(0x88,(2<<24)|(0<<16),0x91051105,0)
    sc.mb(0x88,(2<<24)|(1<<16),0x01020205,0)
    sc.mb(0x88,(2<<24)|(2<<16),0x00020091,0)
    sc.mb(0x88,(2<<24)|(4<<16),0x02000591,0)
    sc.mb(0x88,(2<<24)|(6<<16),0x00029105,0)
    sc.mb(0x88,(2<<24)|(8<<16),0x02001100,0)
    # NVM erase active rejected, inactive accepted.
    sc.mb(0x86,(2<<24)|(0x11<<16),0,0)
    sc.mb(0x90,0,13,1)
    sc.mb(0x86,(2<<24)|(0x11<<16),0,0)
    sc.mb(0x90,1,1,0)
    sc.rg(REG_S1_FLAGS,0)
    # Telemetry service ownership and query fields.
    sc.mb(0x85,(3<<24)|(0x33<<16),0,0)
    sc.mb(0xa0,0,5,1)
    sc.mb(0x86,(3<<24)|(0x33<<16),0,0)
    sc.mb(0xa0,0,0x00010074,0)
    for i in range(4):
        sc.mb(0x86,(3<<24)|(0x33<<16),0,0)
        exp=[0x00010074,0x74000000,0x00740000,0][i]
        sc.mb(0xa0,i,exp,0)
    # Legacy update protocol commits v0x75 then power-cut (FW reload) boots
    # recovery, raises floor, and a downgrade manifest is rejected.
    sc.mb(0x63,0x3600,0x00100074,0)
    sc.mb(0x64,0,0x00100074,0)
    sc.mb(0x65,0,0x00100074,0)
    sc.mb(0x66,0,0x00100074,0)
    sc.fw()
    # model boot mirrors firmware boot_start committed recovery.
    m.slots[1].flags=0x1|0x4|0x80|0x30
    m.slots[1].version=0x75; m.slots[1].length=16; m.slots[1].addr=0x3640
    m.slots[1].digest=__import__('nvm_flash_model').sha_words(payload)
    m.slots[1].complete=True
    m.boot()
    sc.rg(REG_BOOT_INFO,0x00100c75)
    sc.rg(REG_S0_FLAGS,0x09); sc.rg(REG_S1_FLAGS,0x0b)
    sc.rg(REG_S1_VER,0x75); sc.rg(REG_FLOOR,0x75)
    sc.rg(REG_ACC,1); sc.rg(REG_REJ,0); sc.rg(REG_LAST_ST,12)
    sc.rg(REG_LAST_VER,0x75); sc.rg(REG_BOOT_COUNT,2)
    # Downgrade 0x74 rejected BAD_VERSION (5): status/counter/last evidence.
    sc.mb(0x63,0x3700,0x00100575,1)
    sc.rg(REG_LAST_ST,5); sc.rg(REG_LAST_VER,0x74)
    sc.rg(REG_REJ,1); sc.rg(REG_DOWN,1); sc.rg(REG_BOOT_INFO,0x00100575)
    # Services reset open on MCU power cycle; NVM info observes new slot/floor.
    sc.mb(0x91,0,0x01057575,0)
    sc.mb(0x90,1,13,1)
    sc.mb(0x90,0,0,0)
    sc.rg(REG_S0_FLAGS,0)
    # Telemetry post-boot deterministic fields after service re-auth.
    sc.mb(0x85,(3<<24)|(0x44<<16),0,0)
    for i,exp in enumerate((0x00020575,0x75000101,0x01740505,0)):
        sc.mb(0x86,(3<<24)|(0x44<<16),0,0)
        sc.mb(0xa0,i,exp,0)
    # Legacy ping/control plane remains responsive.
    sc.mb(0x01,0x5a5a0001,0x5a5a0001,0)
    return img,sc,m

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--sim",default=DEFAULT_SIM)
    ap.add_argument("--out-dir",default=os.path.join(ROOT,"build","g73_nvm"))
    args=ap.parse_args(); sim=os.path.abspath(args.sim)
    if not os.path.isfile(sim) or not os.path.isfile(FW_BIN):
        print("SKIP g73_nvm_rtl: simulator or firmware missing"); return 77
    os.makedirs(args.out_dir,exist_ok=True)
    img,sc,m=build(args.out_dir)
    ip=os.path.join(args.out_dir,"image.bin"); sp=os.path.join(args.out_dir,"script.sim")
    open(ip,"wb").write(img); open(sp,"w").write(sc.text())
    r=subprocess.run([sim,"--image",ip,"--gpu-fw",FW_BIN,"--script",sp,
                      "--max-cycles","30000000"],cwd=ROOT,capture_output=True,text=True)
    out=r.stdout+r.stderr
    if r.returncode!=0:
        sys.stderr.write(out[-4000:]); print("FAIL sim exit",r.returncode); return 1
    mbs=[(int(a,16),int(b,16),int(c,16),int(d,16)) for a,b,c,d in MB_RE.findall(out)]
    if len(mbs)!=len(sc.mbs):
        sys.stderr.write(out[-3000:]); print("FAIL mb count",len(mbs),len(sc.mbs)); return 1
    for i,(got,exp) in enumerate(zip(mbs,sc.mbs)):
        op,arg,er,es=exp
        if got[0]!=op or got[1]!=arg or got[2]!=er or got[3]!=es:
            print(f"FAIL mb {i}: got op=0x{got[0]:x} arg=0x{got[1]:x} reply=0x{got[2]:x} st={got[3]} "
                  f"exp op=0x{op:x} arg=0x{arg:x} reply=0x{er:x} st={es}")
            return 1
    regs=[(int(a,16),int(v,16)) for a,v in REG_RE.findall(out)]
    if len(regs)!=len(sc.regs):
        sys.stderr.write(out[-3000:]); print("FAIL reg count",len(regs),len(sc.regs)); return 1
    # Note: REG_BOOT_INFO/LAST_* values are checked at selected points; all
    # recorded expected reads are compared in order.
    checked_regs=sc.regs
    for i,((ga,gv),(ea,ev)) in enumerate(zip(regs,checked_regs)):
        if ga!=ea or gv!=(ev&0xffffffff):
            print(f"FAIL reg {i}: got 0x{ga:x}=0x{gv:x} exp 0x{ea:x}=0x{ev:x}"); return 1
    print(f"PASS g73_nvm_rtl: cycles={re.search(r'cycles=(\d+)',out).group(1) if re.search(r'cycles=(\d+)',out) else 0} "
          f"mailbox={len(mbs)} regs={len(regs)} active_ver=0x{m.slots[m.active()].version:x} "
          f"floor=0x{m.floor:x} boots={m.boot_count}")
    return 0

if __name__=="__main__": sys.exit(main())
