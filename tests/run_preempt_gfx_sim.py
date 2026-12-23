#!/usr/bin/env python3
"""G7.4c full-RTL differential: scoped mid-DRAW graphics checkpoint.

Runs a real 16x16 triangle DRAW through the CP: uninterrupted reference vs
preempt at the raster/early-Z -> fragment stage boundary (status bit5), one
resume, byte-exact colour output.  Exit 77 when the simulator is absent.
"""
from __future__ import annotations
import argparse, os, re, struct, subprocess, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
from aurora_asm import assembler

CP_CTX_SEL=0x1350; CP_CTX_ENABLE=0x1354; CP_CTX_BASE_LO=0x1358
CP_CTX_BASE_HI=0x135C; CP_CTX_SIZE=0x1360; CP_CTX_TAIL=0x1364
CP_CTX_HEAD=0x1368; CP_CTX_FENCE_SEQ_LO=0x136C; CP_CTX_FENCE_ACK_LO=0x1374
CP_CTX_IRQ_MASK=0x1380; CP_CTX_FAULT=0x1384; CP_CTX_CLEAR_FAULT=0x138C
CP_CTX_RESET=0x1394; CP_CTX_PRIORITY=0x1398; CP_CTX_PREEMPT=0x139C
CP_CTX_PT_ENABLE=0x13B0
CP_CTX_PREEMPT_STATUS=0x1500; CP_CTX_PREEMPT_CYCLES=0x1504
CP_CTX_RESUME=0x1508
VS_CODE=0x0000; FS_CODE=0x0800; VS_CONST=0x1400; FS_CONST=0x1480
VERTEX_IN=0x1000; VERTEX_OUT=0x2000; FRAG_BASE=0x10000
COUNT_ADDR=0x3000; VIEW=16; COLOR=0x80000; FILL=0xFF00FF00
DESC=0x51000; RING=0x60000
REG_RE=re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


class Script:
    def __init__(self): self.lines=[]; self.reads=[]
    def w(self,a,v): self.lines.append(f"W 0x{a:x} 0x{v&0xffffffff:x}")
    def s(self,a,v): self.lines.append(f"S 0x{a:x} 0x{v&0xffffffff:x}")
    def s64(self,a,v): self.s(a,v); self.s(a+4,v>>32)
    def wait_eq(self,a,m,v,n=4000000): self.lines.append(f"X 0x{a:x} 0x{m:x} 0x{v:x} {n}")
    def wait_ge(self,a,m,v,n=4000000): self.lines.append(f"Y 0x{a:x} 0x{m:x} 0x{v:x} {n}")
    def read(self,name,a): self.reads.append((name,a)); self.lines.append(f"RG 0x{a:x}")
    def dump(self,a,n,p): self.lines.append(f"D 0x{a:x} 0x{n:x} {p}")
    def text(self): return "\n".join(self.lines)+"\n"


def put_cmd(sc,base,off,op,size,payload):
    sc.s(base+off,op); sc.s(base+off+4,(size&0xffff)<<16)
    sc.s64(base+off+8,payload)


def put_draw_desc(sc,base,fb):
    sc.s64(base+0x00,VS_CODE); sc.s64(base+0x08,VS_CONST)
    sc.s(base+0x10,1); sc.s(base+0x14,1); sc.s(base+0x18,1); sc.s(base+0x1c,3)
    sc.s(base+0x20,1); sc.s(base+0x24,1); sc.s(base+0x28,3); sc.s(base+0x2c,1)
    sc.s64(base+0x30,VERTEX_OUT); sc.s64(base+0x38,FRAG_BASE)
    sc.s64(base+0x40,fb); sc.s64(base+0x48,0); sc.s64(base+0x50,COUNT_ADDR)
    sc.s64(base+0x58,FS_CODE); sc.s64(base+0x60,FS_CONST)
    sc.s(base+0x68,0); sc.s(base+0x6c,0xf<<6)
    sc.s(base+0x70,VIEW); sc.s(base+0x74,VIEW); sc.s64(base+0x78,0)


def config_ctx(sc, fence=0x77):
    sc.w(CP_CTX_SEL,0); sc.w(CP_CTX_ENABLE,0); sc.w(CP_CTX_TAIL,0)
    sc.w(CP_CTX_PREEMPT,0); sc.w(CP_CTX_CLEAR_FAULT,1); sc.w(CP_CTX_RESET,1)
    sc.w(CP_CTX_BASE_LO,RING); sc.w(CP_CTX_BASE_HI,0); sc.w(CP_CTX_SIZE,0x100)
    sc.w(CP_CTX_FENCE_SEQ_LO,fence); sc.w(CP_CTX_IRQ_MASK,0xf)
    sc.w(CP_CTX_PRIORITY,3); sc.w(CP_CTX_PT_ENABLE,0)
    sc.w(CP_CTX_CLEAR_FAULT,1)


def build_image(path):
    vs=assembler.assemble_file(os.path.join(ROOT,"tests/programs/gfx_triangle_vs.s"))
    fs=assembler.assemble_file(os.path.join(ROOT,"tests/programs/gfx_triangle_fs.s"))
    img=bytearray(0x90000)
    for base,words in ((VS_CODE,vs.text_words),(FS_CODE,fs.text_words)):
        for i,w in enumerate(words):
            struct.pack_into("<Q",img,base+8*i,int(w))
    struct.pack_into("<6fII",img,VS_CONST,0.5,-0.5,float(VIEW),65536.0,
                     16777215.0,1.0,VERTEX_IN,VERTEX_OUT)
    struct.pack_into("<I",img,FS_CONST,1)
    for i,(x,y,z) in enumerate(((-0.8,-0.8,0.0),(0.8,-0.8,0.0),(0.0,0.8,0.0))):
        struct.pack_into("<ffIf",img,VERTEX_IN+16*i,x,y,FILL,z)
    with open(path,"wb") as f: f.write(img)


def run_case(sim,img,out_dir,name,preempt):
    sc=Script()
    put_draw_desc(sc,DESC,COLOR)
    put_cmd(sc,RING,0x00,2,128,DESC)
    put_cmd(sc,RING,0x10,5,0,0x77)
    config_ctx(sc)
    sc.w(CP_CTX_ENABLE,1); sc.w(CP_CTX_TAIL,0x20)
    if preempt:
        sc.w(CP_CTX_PREEMPT,1)
        sc.wait_eq(CP_CTX_PREEMPT_STATUS,0x21,0x21,4000000)
        sc.read("pre_paused_status",CP_CTX_PREEMPT_STATUS)
        sc.read("pre_head",CP_CTX_HEAD)
        sc.read("pre_cycles",CP_CTX_PREEMPT_CYCLES)
        sc.w(CP_CTX_RESUME,1)
    sc.wait_ge(CP_CTX_HEAD,0xffffffff,0x20,4000000)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO,0xffffffff,0x77,4000000)
    sc.read("fault",CP_CTX_FAULT)
    sc.read("head",CP_CTX_HEAD)
    sc.read("fence",CP_CTX_FENCE_ACK_LO)
    sc.read("status",CP_CTX_PREEMPT_STATUS)
    sc.read("count",COUNT_ADDR)
    p=os.path.join(out_dir,name+".png.bin")
    sc.dump(COLOR,VIEW*VIEW*4,p)
    sc.lines.append("E")
    sp=os.path.join(out_dir,name+".sim")
    with open(sp,"w") as f: f.write(sc.text())
    r=subprocess.run([sim,"--image",img,"--script",sp,"--max-cycles","2000000"],
                     cwd=ROOT,capture_output=True,text=True)
    out=r.stdout+r.stderr
    if r.returncode!=0:
        sys.stderr.write(out[-3000:]); raise SystemExit(f"FAIL {name} sim exit {r.returncode}")
    regs={int(a,16):int(v,16) for a,v in REG_RE.findall(out)}
    if not os.path.isfile(p):
        raise SystemExit(f"FAIL {name} missing colour dump")
    return regs,open(p,"rb").read(),out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sim",default=os.path.join(ROOT,"build/obj_dir/aurora_sim"))
    ap.add_argument("--out-dir",default=os.path.join(ROOT,"build","preempt_gfx"))
    args=ap.parse_args()
    if not os.path.isfile(args.sim): print("SKIP preempt_gfx_rtl: simulator missing"); return 77
    os.makedirs(args.out_dir,exist_ok=True)
    img=os.path.join(args.out_dir,"triangle.img"); build_image(img)
    r0,c0,o0=run_case(args.sim,img,args.out_dir,"ref",False)
    r1,c1,o1=run_case(args.sim,img,args.out_dir,"pre",True)
    if r0.get(CP_CTX_FAULT,0)!=0 or r1.get(CP_CTX_FAULT,0)!=0:
        print("FAIL faulted DRAW",hex(r0.get(CP_CTX_FAULT,0)),hex(r1.get(CP_CTX_FAULT,0))); return 1
    if c0!=c1:
        print("FAIL resumed DRAW colour differs from uninterrupted reference"); return 1
    if not (r1.get(CP_CTX_PREEMPT_STATUS,0)&0x20):
        print("FAIL status bit5 graphics checkpoint not set",hex(r1.get(CP_CTX_PREEMPT_STATUS,0))); return 1
    if r1.get(CP_CTX_PREEMPT_CYCLES,0)==0:
        print("FAIL checkpoint drain cycles zero"); return 1
    if r1.get(CP_CTX_HEAD)!=0x20 or r1.get(CP_CTX_FENCE_ACK_LO)!=0x77:
        print("FAIL resume did not retire DRAW/FENCE"); return 1
    print(f"PASS preempt_gfx_rtl: colour_bytes={len(c1)} preempt_status=0x{r1[CP_CTX_PREEMPT_STATUS]:x} "
          f"drain_cycles={r1[CP_CTX_PREEMPT_CYCLES]} count={r1.get(COUNT_ADDR,0)}")
    return 0


if __name__=="__main__":
    sys.exit(main())
