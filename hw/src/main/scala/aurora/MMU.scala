package aurora

import chisel3._
import chisel3.util._

/** Sv39-compatible MMU: per-CU TLB + page-table walker + page-walk cache.
  *
  * Translation format (see `docs/mmu-integration.md` for the full ABI):
  *
  *  - `vaddr` is a 64-bit address container. Bits `[38:0]` are the virtual
  *    address; bits `[63:39]` must replicate bit 38 (canonical form).
  *  - The virtual page number is split `VPN[2]=vaddr[38:30]`,
  *    `VPN[1]=vaddr[29:21]`, `VPN[0]=vaddr[20:12]` (9+9+9+12).
  *  - PTEs are 8-byte little-endian entries (`V R W X U G A D RSW PPN`).
  *    All page tables have 512 entries and are 4 KiB aligned.
  *  - `PPN = pte[37:10]` (28 bits) so a leaf yields the full 40-bit physical
  *    address `PPN << 12 | page offset`. PTE bits `[53:38]` must be zero.
  *  - A leaf may only appear at level 2 (1 GiB), level 1 (2 MiB) or level 0
  *    (4 KiB). A leaf at level 1 needs `pte[18:10]==0`; at level 2 it needs
  *    `pte[27:10]==0` (superpage alignment). A non-leaf PTE at level 0 faults.
  *  - `W=1,R=0` is reserved. `U` and `G` are parsed (the v1 request interface
  *    carries no privilege or ASID, so they do not affect translation), and
  *    `A`/`D` are checked: a missing `A`, or a missing `D` on a write, faults.
  *    TLB entries cache `R/W/X` and `A/D`, so the check also applies on a TLB
  *    hit (a read of a D=0 page followed by a write still faults).
  *    Hardware does not update A/D; software must set them (or take the fault
  *    and set them).
  *
  * Translation is active when `io.enable` is high and `satp.MODE==8`
  * (Sv39). `satp[63:60]` is MODE, `satp[43:0]` is the root PPN; the root PA
  * is `satp[27:0] << 12` (Sv39 `PPN << 12`, restricted to the implemented
  * 40-bit physical address). `satp[43:28]` must be zero (root outside the
  * 40-bit physical space) or the request faults. MODE 0 (bare) and
  * `io.enable==0` bypass translation with `paddr=vaddr[39:0]`. Any other MODE
  * faults.
  *
  * Faults are returned on `io.resp` (`fault=1`, detailed `faultCode`); the
  * walker stops issuing memory requests as soon as a fault is detected
  * ("saturates"). At most one page-table line read is outstanding.
  *
  * The TLB is fully associative with 32 entries and caches 4 KiB, 2 MiB and
  * 1 GiB translations. The page-walk cache is fully associative with 8
  * entries and is keyed by the 40-bit physical PTE address. Both are
  * ASID-less: assert `io.flush` (when quiescent) after changing `satp` or a
  * mapping. `io.flush` clears both arrays in one cycle and blocks new
  * requests for that cycle; it does not abort an in-flight walk.
  */
object MMU {
  val PA_BITS = 40
  val VA_BITS = 39
  val PAGE_SHIFT = 12
  val VPN_BITS = 27
  val PPN_BITS = 28

  val TLB_ENTRIES = 32
  val PWC_ENTRIES = 8

  // Detailed fault codes. Integration maps any non-zero code to the ISA-level
  // page-fault code 3 (docs/01-isa.md section 13).
  val FAULT_NONE = 0
  val FAULT_NONCANONICAL = 1
  val FAULT_INVALID_PTE = 2
  val FAULT_PERMISSION = 3
  val FAULT_RESERVED = 4
  val FAULT_MISALIGNED = 5
  val FAULT_BAD_SATP = 6
  val FAULT_AD = 7

  // TLB page-size encoding (equal to the leaf level).
  val SIZE_4K = 0
  val SIZE_2M = 1
  val SIZE_1G = 2
}

/** One virtual-address translation request. `write` and `exec` are mutually
  * exclusive access-type selectors; a request with neither is a load. */
class MmuReq extends Bundle {
  val vaddr = UInt(64.W)
  val write = Bool()
  val exec = Bool()
}

/** Translation result. `paddr` is valid only when `fault` is low. */
class MmuResp extends Bundle {
  val paddr = UInt(MMU.PA_BITS.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
}

/** First page fault observed by a CU since the last launch. The CU maps it to
  * ISA fault code 3 (`docs/01-isa.md` §13) and exports the virtual address and
  * access type for the `MMU_FAULT*` CSR window. */
class MmuFault extends Bundle {
  val valid = Bool()
  val code = UInt(8.W)
  val addr = UInt(64.W)
  val write = Bool()
}

class MMU(c: AuroraConfig) extends Module {
  import MMU._

  require(c.addrBits == PA_BITS, s"MMU requires addrBits=$PA_BITS (got ${c.addrBits})")
  require(c.dataBits == 512, s"MMU expects 64-byte memory lines (dataBits=512, got ${c.dataBits})")

  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new MmuReq))
    val resp = Decoupled(new MmuResp)
    val mem = new AuroraMemPort(c)
    val satp = Input(UInt(64.W))
    val enable = Input(Bool())
    val flush = Input(Bool())
  })

  // ---------------------------------------------------------------- TLB state
  val tlbValid = RegInit(VecInit(Seq.fill(TLB_ENTRIES)(false.B)))
  val tlbVpn = Reg(Vec(TLB_ENTRIES, UInt(VPN_BITS.W)))
  val tlbPpn = Reg(Vec(TLB_ENTRIES, UInt(PPN_BITS.W)))
  val tlbSize = Reg(Vec(TLB_ENTRIES, UInt(2.W)))
  val tlbR = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbW = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbX = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbA = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbD = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbRr = RegInit(0.U(log2Ceil(TLB_ENTRIES).W))

  // ------------------------------------------------------- page-walk cache
  val pwcValid = RegInit(VecInit(Seq.fill(PWC_ENTRIES)(false.B)))
  val pwcAddr = Reg(Vec(PWC_ENTRIES, UInt(PA_BITS.W)))
  val pwcPte = Reg(Vec(PWC_ENTRIES, UInt(64.W)))
  val pwcRr = RegInit(0.U(log2Ceil(PWC_ENTRIES).W))

  // ------------------------------------------------------------ walker state
  val sIdle :: sWalk :: sMemWait :: sCheck :: sResp :: Nil = Enum(5)
  val state = RegInit(sIdle)

  val reqReg = Reg(new MmuReq)
  val respReg = RegInit(0.U.asTypeOf(new MmuResp))
  val level = RegInit(2.U(2.W))
  val tableBase = RegInit(0.U(PA_BITS.W))
  val vpn = RegInit(0.U(VPN_BITS.W))
  val pteReg = RegInit(0.U(64.W))
  val pteAddrReg = RegInit(0.U(PA_BITS.W))

  // ------------------------------------------------------------ TLB lookup
  def vpnMask(size: UInt): UInt =
    Mux(size === SIZE_4K.U, "h7ffffff".U,
      Mux(size === SIZE_2M.U, "h7fffe00".U, "h7fc0000".U))

  val reqVpn = io.req.bits.vaddr(38, 12)
  val tlbMatch = VecInit((0 until TLB_ENTRIES).map { i =>
    val m = vpnMask(tlbSize(i))
    tlbValid(i) && ((tlbVpn(i) & m) === (reqVpn & m))
  }).asUInt
  val tlbHit = tlbMatch.orR
  val tlbHitIdx = PriorityEncoder(tlbMatch)

  val tlbHasFree = !tlbValid.asUInt.andR
  val tlbFillIdx = Mux(tlbHasFree, PriorityEncoder(~tlbValid.asUInt), tlbRr)

  // ------------------------------------------------------ page-walk cache lookup
  val walkVpn = MuxLookup(level, vpn(8, 0))(Seq(
    2.U -> vpn(26, 18),
    1.U -> vpn(17, 9),
    0.U -> vpn(8, 0)
  ))
  val walkPteAddr = Cat(tableBase(39, 12), walkVpn, 0.U(3.W))
  val walkLineAddr = Cat(walkPteAddr(39, 6), 0.U(6.W))

  val pwcMatch = VecInit((0 until PWC_ENTRIES).map { i =>
    pwcValid(i) && pwcAddr(i) === walkPteAddr
  }).asUInt
  val pwcHit = pwcMatch.orR
  val pwcHitIdx = PriorityEncoder(pwcMatch)

  val pwcHasFree = !pwcValid.asUInt.andR
  val pwcFillIdx = Mux(pwcHasFree, PriorityEncoder(~pwcValid.asUInt), pwcRr)

  // ------------------------------------------------------------- output wiring
  io.req.ready := (state === sIdle) && !io.flush
  io.resp.valid := state === sResp
  io.resp.bits := respReg

  io.mem.req.valid := false.B
  io.mem.req.bits.write := false.B
  io.mem.req.bits.addr := walkLineAddr
  io.mem.req.bits.data := 0.U
  io.mem.req.bits.strb := 0.U
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.resp.ready := state === sMemWait

  def respondFault(code: Int): Unit = {
    respReg.paddr := 0.U
    respReg.fault := true.B
    respReg.faultCode := code.U
    state := sResp
  }

  def respondPaddr(paddr: UInt): Unit = {
    respReg.paddr := paddr
    respReg.fault := false.B
    respReg.faultCode := FAULT_NONE.U
    state := sResp
  }

  def leafPaddr(ppn: UInt, vaddr: UInt, leafLevel: UInt): UInt =
    Mux(leafLevel === SIZE_4K.U, Cat(ppn, vaddr(11, 0)),
      Mux(leafLevel === SIZE_2M.U, Cat(ppn(27, 9), vaddr(20, 0)),
        Cat(ppn(27, 18), vaddr(29, 0))))

  // -------------------------------------------------------------- request path
  val mode = io.satp(63, 60)
  val sv39 = io.enable && (mode === 8.U)
  val badSatp = io.enable && (mode =/= 0.U) && (mode =/= 8.U)
  val satpPpnBad = io.satp(43, 28).orR
  val canonical = (io.req.bits.vaddr(63, 39) === 0.U) ||
    (io.req.bits.vaddr(63, 39) === ((BigInt(1) << 25) - 1).U)

  val hitPaddr = leafPaddr(tlbPpn(tlbHitIdx), io.req.bits.vaddr, tlbSize(tlbHitIdx))
  val hitPermOk =
    (!io.req.bits.exec || tlbX(tlbHitIdx)) &&
      (!io.req.bits.write || tlbW(tlbHitIdx)) &&
      (io.req.bits.exec || io.req.bits.write || tlbR(tlbHitIdx))
  val hitAdOk = tlbA(tlbHitIdx) && (!io.req.bits.write || tlbD(tlbHitIdx))

  when(state === sIdle && io.req.fire) {
    reqReg := io.req.bits
    when(!io.enable) {
      // Bring-up bypass: PA = VA[39:0].
      respondPaddr(io.req.bits.vaddr(39, 0))
    }.elsewhen(badSatp || (sv39 && satpPpnBad)) {
      respondFault(FAULT_BAD_SATP)
    }.elsewhen(mode === 0.U) {
      // satp MODE 0 is bare even with the MMU enabled.
      respondPaddr(io.req.bits.vaddr(39, 0))
    }.elsewhen(!canonical) {
      respondFault(FAULT_NONCANONICAL)
    }.elsewhen(tlbHit) {
      when(!hitPermOk) {
        respondFault(FAULT_PERMISSION)
      }.elsewhen(!hitAdOk) {
        respondFault(FAULT_AD)
      }.otherwise {
        respondPaddr(hitPaddr)
      }
    }.otherwise {
      vpn := reqVpn
      level := 2.U
      tableBase := Cat(io.satp(27, 0), 0.U(12.W))
      state := sWalk
    }
  }

  // ------------------------------------------------------------ walker states
  when(state === sWalk) {
    when(pwcHit) {
      pteReg := pwcPte(pwcHitIdx)
      state := sCheck
    }.otherwise {
      io.mem.req.valid := true.B
      when(io.mem.req.fire) {
        pteAddrReg := walkPteAddr
        state := sMemWait
      }
    }
  }

  when(state === sMemWait && io.mem.resp.fire) {
    val pteSel = MuxLookup(pteAddrReg(5, 3), 0.U(64.W))(
      (0 until 8).map(i => i.U -> io.mem.resp.bits.data(64 * i + 63, 64 * i))
    )
    pteReg := pteSel
    when(!io.flush) {
      pwcValid(pwcFillIdx) := true.B
      pwcAddr(pwcFillIdx) := pteAddrReg
      pwcPte(pwcFillIdx) := pteSel
      pwcRr := Mux(pwcFillIdx === (PWC_ENTRIES - 1).U, 0.U, pwcFillIdx + 1.U)
    }
    state := sCheck
  }

  when(state === sCheck) {
    val pte = pteReg
    val pV = pte(0)
    val pR = pte(1)
    val pW = pte(2)
    val pX = pte(3)
    val pA = pte(6)
    val pD = pte(7)
    val leaf = pR || pX
    val ppn = pte(37, 10)
    val ppnOutOfRange = pte(53, 38).orR
    val misaligned = Mux(level === 1.U, pte(18, 10).orR,
      Mux(level === 2.U, pte(27, 10).orR, false.B))
    val permFault =
      (reqReg.exec && !pX) ||
        (reqReg.write && !pW) ||
        (!reqReg.exec && !reqReg.write && !pR)
    val adFault = !pA || (reqReg.write && !pD)

    when(!pV) {
      respondFault(FAULT_INVALID_PTE)
    }.elsewhen(pW && !pR) {
      respondFault(FAULT_RESERVED)
    }.elsewhen(ppnOutOfRange) {
      respondFault(FAULT_RESERVED)
    }.elsewhen(leaf) {
      when(misaligned) {
        respondFault(FAULT_MISALIGNED)
      }.elsewhen(permFault) {
        respondFault(FAULT_PERMISSION)
      }.elsewhen(adFault) {
        respondFault(FAULT_AD)
      }.otherwise {
        when(!io.flush) {
          tlbValid(tlbFillIdx) := true.B
          tlbVpn(tlbFillIdx) := vpn
          tlbPpn(tlbFillIdx) := ppn
          tlbSize(tlbFillIdx) := level
          tlbR(tlbFillIdx) := pR
          tlbW(tlbFillIdx) := pW
          tlbX(tlbFillIdx) := pX
          tlbA(tlbFillIdx) := pA
          tlbD(tlbFillIdx) := pD
          tlbRr := Mux(tlbFillIdx === (TLB_ENTRIES - 1).U, 0.U, tlbFillIdx + 1.U)
        }
        respondPaddr(leafPaddr(ppn, reqReg.vaddr, level))
      }
    }.otherwise {
      // Non-leaf. A pointer at the leaf level is a reserved encoding.
      when(level === 0.U) {
        respondFault(FAULT_RESERVED)
      }.otherwise {
        level := level - 1.U
        tableBase := Cat(ppn, 0.U(12.W))
        state := sWalk
      }
    }
  }

  when(state === sResp && io.resp.fire) {
    state := sIdle
  }

  // Invalidate both caches. Last connect wins over a simultaneous fill, and
  // io.req.ready is gated so no lookup can race the flush.
  when(io.flush) {
    for (i <- 0 until TLB_ENTRIES) { tlbValid(i) := false.B }
    for (i <- 0 until PWC_ENTRIES) { pwcValid(i) := false.B }
  }
}
