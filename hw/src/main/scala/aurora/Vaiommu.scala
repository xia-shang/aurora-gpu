package aurora

import chisel3._
import chisel3.util._

/** Bounded G4.4.4d virtual-address/IOMMU service (clean-room local slice).
  *
  * One bounded top-level service covers the coherent five-slice batch task:
  *  - S4.1 Sv48 (48-bit VA, four-level Sv48/Sv39 walker) with canonical/range
  *    checks, shared/per-engine TLB/PWC tagging and scoped shootdowns;
  *  - S4.2 scanout fetch translation with format/feature validation, ordered
  *    fence/flush handling and fault reporting;
  *  - S4.3 hardware A/D update on leaf walks and TLB hits, writeback/atomic
  *    persistence, refill suppression on stale epochs and a negative matrix;
  *  - S4.4 nested stage-1 -> stage-2 translation for engine classes
  *    CP/CU/DMA/MCU/Raster/ROP with per-stage fault attribution.
  *
  * The service is a bounded synchronous state machine with one 64-byte memory
  * master (`io.mem`). It is not a full PCIe/page-request transport (S4.5 is
  * handled by the ATS/PRI service extension) and it does not rewire every GPU
  * engine datapath; engine IDs are explicit request tags used for TLB/PWC
  * isolation and fault attribution.
  *
  * Register window (`VAIOMMU_*`, 0x2a80..0x2abf, 16 words):
  *   0 CAP        RO capability/version
  *   1 CTL        RW bit0 enable, bit1 hold response, bit2 IRQ enable,
  *                   bit3 hardware A/D, bit4 A/D atomic mode, bit5 stage 2,
  *                   bit6 nested PTE translation, bit7 shared TLB/PWC tag
  *                   matching, bit8 SUM, bit9 MXR
  *   2 CMD        W1P bits: 0 translate, 1 scanout, 2 flush all, 3 flush
  *                   ASID, 4 flush VMID, 5 flush VA range, 6 fence, 7 abort,
  *                   8 clear sticky fault/status
  *   3 DESC       RW translation/scanout tags: [2:0] engine (0 CP,1 CU,
  *                   2 DMA,3 MCU,4 Raster,5 ROP; 6 internal scanout,7 bad),
  *                   [5:3] access (0 read,1 write,2 exec), bit6 user,
  *                   [14:7] context, [23:15] ASID/PASID, [31:24] VMID
  *   4 VA_LO      RW VA[31:0]
  *   5 VA_HI      RW VA[63:32]
  *   6 SATP1_LO   RW stage-1 satp[31:0]
  *   7 SATP1_HI   RW stage-1 satp[63:32]
  *   8 SATP2_LO   RW stage-2 satp[31:0]
  *   9 SATP2_HI   RW stage-2 satp[63:32]
  *  10 CFG        RW scanout [3:0] format (0 RGBA8,1 BGRA8,2 RGB565,3 R8),
  *                   [7:4] feature (0 linear), [31:8] reserved zero
  *  11 RANGE      RW [7:0] pages (1..64), [27:8] reserved zero;
  *                   flush scope flags in [31:28]: [28] stage1-only,
  *                   [29] stage2-only (3 bad), [30] engine filter enable,
  *                   [31] include-global. For scanout/translation the high
  *                   bits are reserved zero.
  *  12 STATUS     RO [0] enable, [1] busy, [2] idle, [3] hold, [4] done,
  *                   [5] fault, [6] irq, [7] scanout done, [9:8] fault stage,
  *                   [12:10] state category, [23:16] paddr[39:32],
  *                   [31:24] fault code
  *  13 RESULT_LO  RO paddr[31:0]
  *  14 GPA_LO     RO gpa[31:0] (faulting GPA on fault)
  *  15 DIAG       RO [7:0] gpa[39:32], [13:8] translations,
  *                   [19:14] faults, [25:20] A/D updates, [31:26] flushes
  *                   (six-bit wrapping evidence)
  *
  * `satp` MODE 8 is Sv39, MODE 9 is Sv48; root PPN is bits [27:0] and bits
  * [43:28] plus the legacy satp ASID field [59:44] must be zero (the explicit
  * DESC ASID/PASID is the cache tag). Leaves may be 4 KiB/2 MiB/1 GiB/512 GiB
  * with alignment checks. PTE shape matches the existing Sv39 format
  * (V R W X U G A D, PPN [37:10], reserved [53:38] zero).)
  */
object Vaiommu {
  // Host window geometry.
  val WINDOW_WORDS = 16
  val CAP = 0
  val CTL = 1
  val CMD = 2
  val DESC = 3
  val VA_LO = 4
  val VA_HI = 5
  val SATP1_LO = 6
  val SATP1_HI = 7
  val SATP2_LO = 8
  val SATP2_HI = 9
  val CFG = 10
  val RANGE = 11
  val STATUS = 12
  val RESULT_LO = 13
  val GPA_LO = 14
  val DIAG = 15

  // Engines.
  val ENGINE_CP = 0
  val ENGINE_CU = 1
  val ENGINE_DMA = 2
  val ENGINE_MCU = 3
  val ENGINE_RASTER = 4
  val ENGINE_ROP = 5
  val ENGINE_SCANOUT = 6
  val ENGINE_LAST = 5

  // Access types.
  val ACCESS_READ = 0
  val ACCESS_WRITE = 1
  val ACCESS_EXEC = 2

  // Scanout formats/features.
  val FMT_RGBA8 = 0
  val FMT_BGRA8 = 1
  val FMT_RGB565 = 2
  val FMT_R8 = 3
  val FMT_LAST = 3
  val FEATURE_LINEAR = 0

  // Detailed fault codes (0..8 keep the existing Sv39 meanings).
  val FAULT_NONE = 0
  val FAULT_NONCANONICAL = 1
  val FAULT_INVALID_PTE = 2
  val FAULT_PERMISSION = 3
  val FAULT_RESERVED = 4
  val FAULT_MISALIGNED = 5
  val FAULT_BAD_SATP = 6
  val FAULT_AD = 7
  val FAULT_PRIVILEGE = 8
  val FAULT_ENGINE = 9
  val FAULT_S2_CONFIG = 10
  val FAULT_S2_RANGE = 11
  val FAULT_NESTED_CONFIG = 12
  val FAULT_INVALID_LEVEL = 13
  val FAULT_BAD_ACCESS = 14
  val FAULT_SCANOUT_FORMAT = 15
  val FAULT_SCANOUT_FEATURE = 16
  val FAULT_BAD_RANGE = 17
  val FAULT_ABORTED = 18
  val FAULT_BUSY = 19
  val FAULT_DISABLED = 20
  val FAULT_BAD_DESC = 21

  val CAP_PRESENT = 0x001
  val CAP_SV48 = 0x002
  val CAP_FOUR_LEVEL = 0x004
  val CAP_HW_AD = 0x008
  val CAP_NESTED = 0x010
  val CAP_SCANOUT = 0x020
  val CAP_FLUSH = 0x040
  val CAP_RANGE = 0x080
  val CAP_VERSION = 1
  val MAX_PAGES = 64
  val TLB_ENTRIES = 64
  val PWC_ENTRIES = 32
  val CAP_VALUE: BigInt =
    (CAP_PRESENT | CAP_SV48 | CAP_FOUR_LEVEL | CAP_HW_AD | CAP_NESTED |
      CAP_SCANOUT | CAP_FLUSH | CAP_RANGE) |
      (MAX_PAGES.toLong << 8) |
      (TLB_ENTRIES.toLong << 16) |
      (CAP_VERSION.toLong << 24)
}

/** Bounded scanout fetch line emitted after a translated page read. The beat
  * carries the fetched 64-byte line, its translated HPA and the stage-1 GPA,
  * the zero-based page index and a last-page marker. One beat is emitted per
  * translated scanout page in order; unsupported formats/features and faults
  * before a page's memory read suppress that page's beat. */
class VaiommuScanBeat extends Bundle {
  val data = UInt(512.W)
  val hpa = UInt(MMU.PA_BITS.W)
  val gpa = UInt(MMU.PA_BITS.W)
  val page = UInt(8.W)
  val last = Bool()
}

class Vaiommu(c: AuroraConfig) extends Module {
  import Vaiommu._
  import MMU.PA_BITS

  require(c.addrBits == PA_BITS, s"Vaiommu requires addrBits=$PA_BITS")
  require(c.dataBits == 512, "Vaiommu expects 64-byte memory lines")
  require(c.vaiommu, "Vaiommu requires vaiommu=true")

  val io = IO(new Bundle {
    /** Host MMIO word write/read interface (word index 0..15). */
    val hostWr = Input(Bool())
    val hostAddr = Input(UInt(4.W))
    val hostWdata = Input(UInt(32.W))
    val hostRdata = Output(UInt(32.W))
    /** Page-table/scanout memory master. */
    val mem = new AuroraMemPort(c)
    /** Ordered translated scanout line fetch stream (bounded display feed). */
    val scanBeat = Decoupled(new VaiommuScanBeat)
    val busy = Output(Bool())
    val irq = Output(Bool())
    /** Runtime hardware A/D mode shared with the opt-in SharedMmu hierarchy. */
    val hwAd = Output(Bool())
    val hwAdAtomic = Output(Bool())
    /** Host SATP1/MODE/control view for opt-in PRG translation. */
    val hostSatp1 = Output(UInt(64.W))
    val hostCtl = Output(UInt(10.W))
  })

  private val ALL36 = (BigInt(1) << 36) - 1
  private val VPN_MASK0 = ALL36
  private val VPN_MASK1 = ALL36 & ~((BigInt(1) << 9) - 1)
  private val VPN_MASK2 = ALL36 & ~((BigInt(1) << 18) - 1)
  private val VPN_MASK3 = ALL36 & ~((BigInt(1) << 27) - 1)

  def maskForLevel(lvl: UInt): UInt =
    MuxLookup(lvl, VPN_MASK0.U(36.W))(Seq(
      0.U -> VPN_MASK0.U(36.W),
      1.U -> VPN_MASK1.U(36.W),
      2.U -> VPN_MASK2.U(36.W),
      3.U -> VPN_MASK3.U(36.W)
    ))

  def spanForLevel(lvl: UInt): UInt =
    MuxLookup(lvl, 1.U(28.W))(Seq(
      0.U -> 1.U(28.W),
      1.U -> 512.U(28.W),
      2.U -> 262144.U(28.W),
      3.U -> 134217728.U(28.W)
    ))

  def vpnIndex(va: UInt, mode48: Bool, lvl: UInt): UInt = {
    val l0 = va(20, 12)
    val l1 = va(29, 21)
    val l2 = va(38, 30)
    val l3 = va(47, 39)
    Mux(mode48,
      MuxLookup(lvl, l0)(Seq(3.U -> l3, 2.U -> l2, 1.U -> l1)),
      MuxLookup(lvl, l0)(Seq(2.U -> l2, 1.U -> l1)))
  }

  def canonic48(va: UInt, mode48: Bool): Bool =
    Mux(mode48, va(63, 48) === Fill(16, va(47)),
      va(63, 39) === Fill(25, va(38)))

  def leafPageAddr(ppn: UInt, va: UInt, lvl: UInt): UInt =
    MuxLookup(lvl, Cat(ppn, va(11, 0)))(Seq(
      0.U -> Cat(ppn, va(11, 0)),
      1.U -> Cat(ppn(27, 9), va(20, 0)),
      2.U -> Cat(ppn(27, 18), va(29, 0)),
      3.U -> Cat(ppn(27, 27), va(38, 0))
    ))

  def privilegeFault(user: Bool, pU: Bool, exec: Bool, sum: Bool): Bool =
    Mux(user, !pU, pU && (exec || !sum))

  def selectPte(line: UInt, idx: UInt): UInt =
    MuxLookup(idx, line(63, 0))(Seq.tabulate(8)(i =>
      i.U(3.W) -> line(64 * i + 63, 64 * i)))

  def replacePte(line: UInt, idx: UInt, newPte: UInt): UInt = {
    val parts = Wire(Vec(8, UInt(64.W)))
    for (i <- 0 until 8) {
      parts(i) := line(64 * i + 63, 64 * i)
      when(idx === i.U) { parts(i) := newPte }
    }
    parts.asUInt
  }

  // -------------------------------------------------------------- controls
  val ctlReg = RegInit(0.U(10.W))
  val descReg = RegInit(0.U(32.W))
  val vaLoReg = RegInit(0.U(32.W))
  val vaHiReg = RegInit(0.U(32.W))
  val satp1LoReg = RegInit(0.U(32.W))
  val satp1HiReg = RegInit(0.U(32.W))
  val satp2LoReg = RegInit(0.U(32.W))
  val satp2HiReg = RegInit(0.U(32.W))
  val cfgReg = RegInit(0.U(32.W))
  val rangeReg = RegInit(0.U(32.W))

  val descEngine = descReg(2, 0)
  val descAccess = descReg(5, 3)
  val descUser = descReg(6)
  val descCtx = descReg(14, 7)
  val descAsid = descReg(23, 15)
  val descVmid = descReg(31, 24)
  val vaReg = Cat(vaHiReg, vaLoReg)
  val satp1Reg = Cat(satp1HiReg, satp1LoReg)
  val satp2Reg = Cat(satp2HiReg, satp2LoReg)

  // --------------------------------------------------------------- caches
  val tlbValid = RegInit(VecInit(Seq.fill(TLB_ENTRIES)(false.B)))
  val tlbStage = Reg(Vec(TLB_ENTRIES, UInt(2.W)))
  val tlbMode48 = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbVpn = Reg(Vec(TLB_ENTRIES, UInt(36.W)))
  val tlbPpn = Reg(Vec(TLB_ENTRIES, UInt(28.W)))
  val tlbSize = Reg(Vec(TLB_ENTRIES, UInt(2.W)))
  val tlbAsid = Reg(Vec(TLB_ENTRIES, UInt(9.W)))
  val tlbVmid = Reg(Vec(TLB_ENTRIES, UInt(8.W)))
  val tlbRoot = Reg(Vec(TLB_ENTRIES, UInt(28.W)))
  val tlbEngine = Reg(Vec(TLB_ENTRIES, UInt(3.W)))
  val tlbCtx = Reg(Vec(TLB_ENTRIES, UInt(8.W)))
  val tlbGlobal = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbU = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbR = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbW = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbX = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbA = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbD = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbPte = Reg(Vec(TLB_ENTRIES, UInt(64.W)))
  val tlbLine = Reg(Vec(TLB_ENTRIES, UInt(512.W)))
  val tlbPteAddr = Reg(Vec(TLB_ENTRIES, UInt(40.W)))
  val tlbPtePhys = Reg(Vec(TLB_ENTRIES, UInt(40.W)))
  val tlbRr = RegInit(0.U(log2Ceil(TLB_ENTRIES).W))

  val pwcValid = RegInit(VecInit(Seq.fill(PWC_ENTRIES)(false.B)))
  val pwcStage = Reg(Vec(PWC_ENTRIES, UInt(2.W)))
  val pwcMode48 = Reg(Vec(PWC_ENTRIES, Bool()))
  val pwcAddr = Reg(Vec(PWC_ENTRIES, UInt(40.W)))
  val pwcAsid = Reg(Vec(PWC_ENTRIES, UInt(9.W)))
  val pwcVmid = Reg(Vec(PWC_ENTRIES, UInt(8.W)))
  val pwcRoot = Reg(Vec(PWC_ENTRIES, UInt(28.W)))
  val pwcEngine = Reg(Vec(PWC_ENTRIES, UInt(3.W)))
  val pwcCtx = Reg(Vec(PWC_ENTRIES, UInt(8.W)))
  val pwcGlobal = Reg(Vec(PWC_ENTRIES, Bool()))
  val pwcPte = Reg(Vec(PWC_ENTRIES, UInt(64.W)))
  val pwcLine = Reg(Vec(PWC_ENTRIES, UInt(512.W)))
  val pwcLineHpa = Reg(Vec(PWC_ENTRIES, UInt(40.W)))
  val pwcPtePhys = Reg(Vec(PWC_ENTRIES, UInt(40.W)))
  val pwcRr = RegInit(0.U(log2Ceil(PWC_ENTRIES).W))

  // ------------------------------------------------------------- pending flush
  val pendAll = RegInit(false.B)
  val pendAsid = RegInit(false.B)
  val pendVmid = RegInit(false.B)
  val pendVa = RegInit(false.B)
  val pendAsidVal = RegInit(0.U(9.W))
  val pendVmidVal = RegInit(0.U(8.W))
  val pendVaVal = RegInit(0.U(64.W))
  val pendVaPages = RegInit(0.U(8.W))
  val pendVaAsid = RegInit(0.U(9.W))
  val pendVaVmid = RegInit(0.U(8.W))
  val pendStage = RegInit(0.U(2.W))
  val pendEngineEn = RegInit(false.B)
  val pendEngine = RegInit(0.U(3.W))
  val pendIncludeGlobal = RegInit(false.B)
  val fencePending = RegInit(false.B)
  val flushEpoch = RegInit(0.U(8.W))

  val flushPending = pendAll || pendAsid || pendVmid || pendVa
  def stageMatch(s: UInt): Bool =
    (pendStage === 0.U) ||
      ((pendStage === 1.U) && (s === 1.U)) ||
      ((pendStage === 2.U) && (s === 2.U))
  def engineMatch(e: UInt): Bool = !pendEngineEn || (e === pendEngine)

  val vaRangeStart = Cat(0.U(1.W), pendVaVal(47, 12))
  val vaRangeEnd = vaRangeStart + pendVaPages.pad(37)
  val tlbVaKill = VecInit((0 until TLB_ENTRIES).map { i =>
    val start = Cat(0.U(1.W), tlbVpn(i) & maskForLevel(tlbSize(i)))
    val end = start + spanForLevel(tlbSize(i)).pad(37)
    (tlbAsid(i) === pendVaAsid) && (tlbVmid(i) === pendVaVmid) &&
      (start < vaRangeEnd) && (vaRangeStart < end)
  })
  val tlbKill = VecInit((0 until TLB_ENTRIES).map { i =>
    val asidHit = pendAsid && (tlbAsid(i) === pendAsidVal)
    val vmidHit = pendVmid && (tlbVmid(i) === pendVmidVal)
    val vaHit = pendVa && tlbVaKill(i)
    val nonGlobalHit = asidHit || vmidHit || vaHit
    val globalHit = pendIncludeGlobal && (asidHit || vmidHit || vaHit)
    tlbValid(i) && stageMatch(tlbStage(i)) && engineMatch(tlbEngine(i)) &&
      (pendAll || (!tlbGlobal(i) && nonGlobalHit) ||
        (tlbGlobal(i) && globalHit))
  })
  val pwcKill = VecInit((0 until PWC_ENTRIES).map { i =>
    val asidHit = pendAsid && (pwcAsid(i) === pendAsidVal)
    val vmidHit = pendVmid && (pwcVmid(i) === pendVmidVal)
    val vaHit = pendVa && (pwcAsid(i) === pendVaAsid) &&
      (pwcVmid(i) === pendVaVmid)
    val nonGlobalHit = asidHit || vmidHit || vaHit
    val globalHit = pendIncludeGlobal && (asidHit || vmidHit || vaHit)
    // A stage-2 flush can change the HPA of a nested stage-1 PTE line, and
    // stage-1 PWC entries cache that translated HPA; drop all PWC entries
    // whenever stage 2 is in scope (conservative composition).
    val stageWeUse = (pendStage === 0.U) || (pendStage === 2.U) ||
      ((pendStage === 1.U) && (pwcStage(i) === 1.U))
    pwcValid(i) && stageWeUse && engineMatch(pwcEngine(i)) &&
      (pendAll || (!pwcGlobal(i) && nonGlobalHit) ||
        (pwcGlobal(i) && globalHit))
  })

  // ------------------------------------------------------------- request state
  val reqKind = RegInit(0.U(2.W)) // 0 none, 1 translation, 2 scanout
  val reqEnabled = RegInit(false.B)
  val reqVa = RegInit(0.U(64.W))
  val reqSatp1 = RegInit(0.U(64.W))
  val reqSatp2 = RegInit(0.U(64.W))
  val reqAccess = RegInit(0.U(3.W))
  val reqWrite = RegInit(false.B)
  val reqExec = RegInit(false.B)
  val reqUser = RegInit(false.B)
  val reqEngine = RegInit(0.U(3.W))
  val reqAsid = RegInit(0.U(9.W))
  val reqVmid = RegInit(0.U(8.W))
  val reqCtx = RegInit(0.U(8.W))
  val reqSum = RegInit(false.B)
  val reqMxr = RegInit(false.B)
  val reqHwAd = RegInit(false.B)
  val reqAdAtomic = RegInit(false.B)
  val reqS2En = RegInit(false.B)
  val reqNested = RegInit(false.B)
  val reqSharedTag = RegInit(false.B)
  val reqEpoch = RegInit(0.U(8.W))
  val reqCfg = RegInit(0.U(32.W))
  val reqRange = RegInit(0.U(32.W))
  val reqS2Mode48 = reqSatp2(63, 60) === 9.U
  val scanPages = RegInit(0.U(8.W))
  val scanVaCur = RegInit(0.U(64.W))
  val scanIdx = RegInit(0.U(8.W))
  val scanHpaReg = RegInit(0.U(40.W))
  val scanGpaReg = RegInit(0.U(40.W))

  // --------------------------------------------------------- walker state
  val curStage = RegInit(1.U(2.W))
  val pteFromPwc = RegInit(false.B)
  val s1Mode48 = RegInit(false.B)
  val s1Level = RegInit(2.U(2.W))
  val s1Base = RegInit(0.U(40.W))
  val s1GlobalWalk = RegInit(false.B)
  val s1PteAddr = RegInit(0.U(40.W))
  val s1LineHpa = RegInit(0.U(40.W))
  val s1PtePhys = RegInit(0.U(40.W))
  val s1PteLine = RegInit(0.U(512.W))
  val s1Pte = RegInit(0.U(64.W))
  val s2Mode48 = RegInit(false.B)
  val s2Level = RegInit(2.U(2.W))
  val s2Base = RegInit(0.U(40.W))
  val s2GlobalWalk = RegInit(false.B)
  val s2PteAddr = RegInit(0.U(40.W))
  val s2LineHpa = RegInit(0.U(40.W))
  val s2PtePhys = RegInit(0.U(40.W))
  val s2PteLine = RegInit(0.U(512.W))
  val s2Pte = RegInit(0.U(64.W))
  val s2GpaIn = RegInit(0.U(40.W))
  val s2Write = RegInit(false.B)
  val s2Exec = RegInit(false.B)
  val s2Return = RegInit(0.U(2.W)) // 0 final data, 1 stage-1 PTE line, 2 scanout

  // --------------------------------------------------------------- A/D update
  val adReturn = RegInit(0.U(2.W)) // 0 walk -> leaf complete, 1 TLB hit
  val adStage = RegInit(1.U(2.W))
  val adPtePhys = RegInit(0.U(40.W))
  val adLineHpa = RegInit(0.U(40.W))
  val adLineData = RegInit(0.U(512.W))
  val adPteNew = RegInit(0.U(64.W))
  val adMask = RegInit(0.U(64.W))
  val adSetD = RegInit(false.B)
  val adLineIdx = RegInit(0.U(3.W))
  val adTlbIdx = RegInit(0.U(log2Ceil(TLB_ENTRIES).W))

  // -------------------------------------------------------------- response/evidence
  val respPaddr = RegInit(0.U(40.W))
  val respGpa = RegInit(0.U(40.W))
  val respFault = RegInit(false.B)
  val respCode = RegInit(0.U(8.W))
  val respStage = RegInit(0.U(2.W))
  val doneFlag = RegInit(false.B)
  val faultFlag = RegInit(false.B)
  val scanoutDoneFlag = RegInit(false.B)
  val faultCodeReg = RegInit(0.U(8.W))
  val faultStageReg = RegInit(0.U(2.W))
  val paddrLoReg = RegInit(0.U(32.W))
  val paddrHiReg = RegInit(0.U(8.W))
  val gpaLoReg = RegInit(0.U(32.W))
  val gpaHiReg = RegInit(0.U(8.W))
  val transCnt = RegInit(0.U(6.W))
  val faultCnt = RegInit(0.U(6.W))
  val adCnt = RegInit(0.U(6.W))
  val flushCnt = RegInit(0.U(6.W))
  val abortReq = RegInit(false.B)

  // ------------------------------------------------------------ combinational context
  val curStageIs1 = curStage === 1.U
  val curStageIs2 = curStage === 2.U
  val curVa64 = Mux(curStageIs1,
    Mux(reqKind === 2.U, scanVaCur, reqVa),
    Cat(0.U(24.W), s2GpaIn))
  val curMode48 = Mux(curStageIs1, s1Mode48, s2Mode48)
  val curLevel = Mux(curStageIs1, s1Level, s2Level)
  val curBase = Mux(curStageIs1, s1Base, s2Base)
  val curRoot = Mux(curStageIs1, reqSatp1(27, 0), reqSatp2(27, 0))
  val curGlobalWalk = Mux(curStageIs1, s1GlobalWalk, s2GlobalWalk)
  val curVpnIdx = vpnIndex(curVa64, curMode48, curLevel)
  val curPteAddr = curBase + Cat(0.U(28.W), curVpnIdx, 0.U(3.W))
  val curLineAddr = Cat(curPteAddr(39, 6), 0.U(6.W))
  val curLineHpa = Mux(curStageIs1, s1LineHpa, s2LineHpa)
  val curPtePhys = Mux(curStageIs1, s1PtePhys, s2PtePhys)
  val curPteLine = Mux(curStageIs1, s1PteLine, s2PteLine)
  val curPteReg = Mux(curStageIs1, s1Pte, s2Pte)
  val curPteAddrReg = Mux(curStageIs1, s1PteAddr, s2PteAddr)

  val lookupVpn = curVa64(47, 12)
  val tlbMatch = VecInit((0 until TLB_ENTRIES).map { i =>
    val mask = maskForLevel(tlbSize(i))
    val vpnOk = (tlbVpn(i) & mask) === (lookupVpn & mask)
    val tagOk = tlbGlobal(i) ||
      ((tlbMode48(i) === curMode48) && (tlbAsid(i) === reqAsid) &&
        (tlbVmid(i) === reqVmid) && (tlbRoot(i) === curRoot) &&
        (reqSharedTag || (tlbEngine(i) === reqEngine)))
    tlbValid(i) && (tlbStage(i) === curStage) && tagOk && vpnOk
  }).asUInt
  val tlbHit = tlbMatch.orR
  val tlbHitIdx = PriorityEncoder(tlbMatch)
  val tlbHasFree = !tlbValid.asUInt.andR
  val tlbFillIdx = Mux(tlbHasFree, PriorityEncoder(~tlbValid.asUInt), tlbRr)

  val pwcMatch = VecInit((0 until PWC_ENTRIES).map { i =>
    val tagOk = pwcGlobal(i) ||
      ((pwcMode48(i) === curMode48) && (pwcAsid(i) === reqAsid) &&
        (pwcVmid(i) === reqVmid) && (pwcRoot(i) === curRoot) &&
        (reqSharedTag || (pwcEngine(i) === reqEngine)))
    pwcValid(i) && (pwcStage(i) === curStage) &&
      (pwcAddr(i) === curPteAddr) && tagOk
  }).asUInt
  val pwcHit = pwcMatch.orR
  val pwcHitIdx = PriorityEncoder(pwcMatch)
  val pwcHasFree = !pwcValid.asUInt.andR
  val pwcFillIdx = Mux(pwcHasFree, PriorityEncoder(~pwcValid.asUInt), pwcRr)

  // TLB-hit permission and A/D checks.
  val hitSize = tlbSize(tlbHitIdx)
  val hitPaddr = leafPageAddr(tlbPpn(tlbHitIdx), curVa64, hitSize)
  val hitWrite = Mux(curStageIs1, reqWrite, s2Write)
  val hitExec = Mux(curStageIs1, reqExec, s2Exec)
  val hitUser = Mux(curStageIs1, reqUser, false.B)
  val hitSum = Mux(curStageIs1, reqSum, true.B)
  val hitMxr = Mux(curStageIs1, reqMxr, false.B)
  val hitPrivFault = privilegeFault(hitUser, tlbU(tlbHitIdx), hitExec, hitSum)
  val hitLoadOk = tlbR(tlbHitIdx) || (hitMxr && tlbX(tlbHitIdx))
  val hitPermOk = (!hitExec || tlbX(tlbHitIdx)) &&
    (!hitWrite || tlbW(tlbHitIdx)) &&
    (hitExec || hitWrite || hitLoadOk)
  val hitAdNeed = !tlbA(tlbHitIdx) || (hitWrite && !tlbD(tlbHitIdx))

  // PTE fields for the current walk entry.
  val pteV = curPteReg(0)
  val pteR = curPteReg(1)
  val pteW = curPteReg(2)
  val pteX = curPteReg(3)
  val pteU = curPteReg(4)
  val pteG = curPteReg(5)
  val pteA = curPteReg(6)
  val pteD = curPteReg(7)
  val pteLeaf = pteR || pteX
  val ptePpn = curPteReg(37, 10)
  val pteReserved = curPteReg(53, 38).orR
  val pteMisaligned = Mux(curLevel === 0.U, false.B,
    Mux(curLevel === 1.U, curPteReg(18, 10).orR,
      Mux(curLevel === 2.U, curPteReg(27, 10).orR,
        curPteReg(36, 10).orR)))
  val leafGpaNow = leafPageAddr(ptePpn, curVa64, curLevel)
  val effWrite = Mux(curStageIs1, reqWrite, s2Write)
  val effExec = Mux(curStageIs1, reqExec, s2Exec)
  val effUser = Mux(curStageIs1, reqUser, false.B)
  val effSum = Mux(curStageIs1, reqSum, true.B)
  val effMxr = Mux(curStageIs1, reqMxr, false.B)
  val curPrivFault = privilegeFault(effUser, pteU, effExec, effSum)
  val curLoadOk = pteR || (effMxr && pteX)
  val curPermFault = (effExec && !pteX) || (effWrite && !pteW) ||
    (!effExec && !effWrite && !curLoadOk)
  val curAdNeed = !pteA || (effWrite && !pteD)
  val curAdMask = (1.U(64.W) << 6) | Mux(effWrite, 1.U(64.W) << 7, 0.U(64.W))
  val curFaultGpa = Mux(curStageIs1, leafGpaNow,
    Mux(s2Return === 1.U, s1PteAddr, s2GpaIn))

  // Flush arriving this cycle suppresses cache fills in the same cycle.
  val cmdWr = io.hostWr && (io.hostAddr === CMD.U(4.W))
  val cmdWdata = io.hostWdata
  val cmdActionBits = cmdWdata(6, 0)
  val cmdMulti = PopCount(cmdActionBits) > 1.U
  val flushCmdBit = cmdWdata(5, 2).orR
  val flushArriving = cmdWr && !cmdMulti && flushCmdBit
  val allowFill = (reqEpoch === flushEpoch) && !flushArriving

  def fillPwcNow(pte: UInt, line: UInt, ptePhys: UInt, lineHpa: UInt): Unit = {
    when(allowFill) {
      pwcValid(pwcFillIdx) := true.B
      pwcStage(pwcFillIdx) := curStage
      pwcMode48(pwcFillIdx) := curMode48
      pwcAddr(pwcFillIdx) := curPteAddrReg
      pwcAsid(pwcFillIdx) := reqAsid
      pwcVmid(pwcFillIdx) := reqVmid
      pwcRoot(pwcFillIdx) := curRoot
      pwcEngine(pwcFillIdx) := reqEngine
      pwcCtx(pwcFillIdx) := reqCtx
      pwcGlobal(pwcFillIdx) := pte(5)
      pwcPte(pwcFillIdx) := pte
      pwcLine(pwcFillIdx) := line
      pwcLineHpa(pwcFillIdx) := lineHpa
      pwcPtePhys(pwcFillIdx) := ptePhys
      pwcRr := Mux(pwcFillIdx === (PWC_ENTRIES - 1).U, 0.U, pwcFillIdx + 1.U)
    }
  }

  def fillTlbNow(ppn: UInt, size: UInt, pte: UInt, line: UInt,
                 pteAddr: UInt, ptePhys: UInt, global: Bool): Unit = {
    when(allowFill) {
      tlbValid(tlbFillIdx) := true.B
      tlbStage(tlbFillIdx) := curStage
      tlbMode48(tlbFillIdx) := curMode48
      tlbVpn(tlbFillIdx) := curVa64(47, 12)
      tlbPpn(tlbFillIdx) := ppn
      tlbSize(tlbFillIdx) := size
      tlbAsid(tlbFillIdx) := reqAsid
      tlbVmid(tlbFillIdx) := reqVmid
      tlbRoot(tlbFillIdx) := curRoot
      tlbEngine(tlbFillIdx) := reqEngine
      tlbCtx(tlbFillIdx) := reqCtx
      tlbGlobal(tlbFillIdx) := global
      tlbU(tlbFillIdx) := pte(4)
      tlbR(tlbFillIdx) := pte(1)
      tlbW(tlbFillIdx) := pte(2)
      tlbX(tlbFillIdx) := pte(3)
      tlbA(tlbFillIdx) := pte(6)
      tlbD(tlbFillIdx) := pte(7)
      tlbPte(tlbFillIdx) := pte
      tlbLine(tlbFillIdx) := line
      tlbPteAddr(tlbFillIdx) := pteAddr
      tlbPtePhys(tlbFillIdx) := ptePhys
      tlbRr := Mux(tlbFillIdx === (TLB_ENTRIES - 1).U, 0.U, tlbFillIdx + 1.U)
    }
  }


  // ----------------------------------------------------------- state machine
  val sIdle :: sStart :: sTlbLookup :: sPwcLookup :: sPteFetch :: sLineReadIssue :: sLineReadWait :: sPteSelect :: sPteCheck :: sLeafComplete :: sAdIssue :: sAdWait :: sTlbHitDone :: sScanReadIssue :: sScanReadWait :: sResp :: Nil = Enum(16)
  val state = RegInit(sIdle)

  // Memory port default wiring.
  val memReq = Wire(new AuroraMemReq(c))
  memReq := 0.U.asTypeOf(new AuroraMemReq(c))
  memReq.sectorMask := MemSector.full(c)
  io.mem.req.valid := false.B
  io.mem.req.bits := memReq
  io.mem.resp.ready := (state === sLineReadWait) ||
    (state === sAdWait) ||
    ((state === sScanReadWait) && (abortReq || io.scanBeat.ready))

  io.scanBeat.valid := (state === sScanReadWait) && io.mem.resp.valid &&
    !abortReq
  io.scanBeat.bits.data := io.mem.resp.bits.data
  io.scanBeat.bits.hpa := scanHpaReg
  io.scanBeat.bits.gpa := scanGpaReg
  io.scanBeat.bits.page := scanIdx
  io.scanBeat.bits.last := (scanIdx + 1.U) >= scanPages

  def respondFault(code: UInt, stage: UInt, gpa: UInt): Unit = {
    respFault := true.B
    respCode := code
    respStage := stage
    respGpa := gpa
    respPaddr := 0.U
    state := sResp
  }

  def respondSuccess(paddr: UInt, gpa: UInt): Unit = {
    respFault := false.B
    respCode := 0.U
    respStage := 0.U
    respPaddr := paddr
    respGpa := gpa
    state := sResp
  }

  def startStage1(): Unit = {
    curStage := 1.U
    pteFromPwc := false.B
    s1Mode48 := reqSatp1(63, 60) === 9.U
    s1Level := Mux(reqSatp1(63, 60) === 9.U, 3.U(2.W), 2.U(2.W))
    s1Base := Cat(reqSatp1(27, 0), 0.U(12.W))
    s1GlobalWalk := false.B
    s1PteAddr := 0.U
    s1LineHpa := 0.U
    s1PtePhys := 0.U
    s1PteLine := 0.U
    s1Pte := 0.U
    state := sTlbLookup
  }

  def startStage2(gpa: UInt, wr: Bool, ex: Bool, ret: UInt): Unit = {
    curStage := 2.U
    pteFromPwc := false.B
    s2Mode48 := reqSatp2(63, 60) === 9.U
    s2Level := Mux(reqSatp2(63, 60) === 9.U, 3.U(2.W), 2.U(2.W))
    s2Base := Cat(reqSatp2(27, 0), 0.U(12.W))
    s2GlobalWalk := false.B
    s2PteAddr := 0.U
    s2LineHpa := 0.U
    s2PtePhys := 0.U
    s2PteLine := 0.U
    s2Pte := 0.U
    s2GpaIn := gpa
    s2Write := wr
    s2Exec := ex
    s2Return := ret
    state := sTlbLookup
  }

  switch(state) {
    is(sIdle) {
      when(flushPending) {
        for (i <- 0 until TLB_ENTRIES) {
          when(tlbKill(i)) { tlbValid(i) := false.B }
        }
        for (i <- 0 until PWC_ENTRIES) {
          when(pwcKill(i)) { pwcValid(i) := false.B }
        }
        flushCnt := flushCnt + 1.U
        pendAll := false.B
        pendAsid := false.B
        pendVmid := false.B
        pendVa := false.B
      }.elsewhen(fencePending) {
        fencePending := false.B
        doneFlag := true.B
        faultFlag := false.B
        faultCodeReg := 0.U
        faultStageReg := 0.U
      }
    }

    is(sStart) {
      val s1Mode = reqSatp1(63, 60)
      val s2Mode = reqSatp2(63, 60)
      val s1ModeOk = (s1Mode === 8.U) || (s1Mode === 9.U)
      val s2ModeOk = (s2Mode === 8.U) || (s2Mode === 9.U)
      val s1CfgOk = s1ModeOk && !reqSatp1(43, 28).orR &&
        (reqSatp1(59, 44) === 0.U)
      val s2CfgOk = s2ModeOk && !reqSatp2(43, 28).orR &&
        (reqSatp2(59, 44) === 0.U)
      val canonical1 = canonic48(reqVa, s1Mode === 9.U)
      val engineOk = reqEngine <= ENGINE_LAST.U
      val accessOk = reqAccess <= ACCESS_EXEC.U

      val scanFmt = reqCfg(3, 0)
      val scanFeat = reqCfg(7, 4)
      val scanCfgReserved = reqCfg(31, 8) =/= 0.U
      val scanPagesReq = reqRange(7, 0)
      val scanRangeReserved = reqRange(31, 8) =/= 0.U
      val scanPagesOk = (scanPagesReq >= 1.U) && (scanPagesReq <= MAX_PAGES.U)
      val scanVaAligned = reqVa(11, 0) === 0.U
      val scanStartPage = Cat(0.U(1.W), reqVa(47, 12))
      val scanEndPage = scanStartPage + scanPagesReq.pad(37)
      val scanLimit = Mux(s1Mode === 9.U,
        (BigInt(1) << 36).U(37.W), (BigInt(1) << 27).U(37.W))
      val scanEndOk = (scanEndPage <= scanLimit) && (reqVa(63, 48) === 0.U)

      when(!reqEnabled) {
        respondFault(FAULT_DISABLED.U, 0.U, 0.U)
      }.elsewhen(reqKind === 1.U) {
        when(!engineOk) {
          respondFault(FAULT_ENGINE.U, 0.U, 0.U)
        }.elsewhen(!accessOk) {
          respondFault(FAULT_BAD_ACCESS.U, 0.U, 0.U)
        }.elsewhen(!s1CfgOk) {
          respondFault(FAULT_BAD_SATP.U, 1.U, 0.U)
        }.elsewhen(!canonical1) {
          respondFault(FAULT_NONCANONICAL.U, 1.U, 0.U)
        }.elsewhen(reqNested && !reqS2En) {
          respondFault(FAULT_NESTED_CONFIG.U, 2.U, 0.U)
        }.elsewhen(reqS2En && !s2CfgOk) {
          respondFault(FAULT_S2_CONFIG.U, 2.U, 0.U)
        }.otherwise {
          startStage1()
        }
      }.otherwise {
        when(!s1CfgOk) {
          respondFault(FAULT_BAD_SATP.U, 1.U, 0.U)
        }.elsewhen(!canonical1) {
          respondFault(FAULT_NONCANONICAL.U, 1.U, 0.U)
        }.elsewhen(scanFmt > FMT_LAST.U) {
          respondFault(FAULT_SCANOUT_FORMAT.U, 0.U, 0.U)
        }.elsewhen(scanFeat =/= FEATURE_LINEAR.U) {
          respondFault(FAULT_SCANOUT_FEATURE.U, 0.U, 0.U)
        }.elsewhen(scanCfgReserved) {
          respondFault(FAULT_BAD_DESC.U, 0.U, 0.U)
        }.elsewhen(scanRangeReserved || !scanPagesOk ||
          !scanVaAligned || !scanEndOk) {
          respondFault(FAULT_BAD_RANGE.U, 0.U, 0.U)
        }.elsewhen(reqNested && !reqS2En) {
          respondFault(FAULT_NESTED_CONFIG.U, 2.U, 0.U)
        }.elsewhen(reqS2En && !s2CfgOk) {
          respondFault(FAULT_S2_CONFIG.U, 2.U, 0.U)
        }.otherwise {
          scanIdx := 0.U
          scanVaCur := reqVa
          startStage1()
        }
      }
    }

    is(sTlbLookup) {
      when(tlbHit) {
        when(hitPrivFault) {
          respondFault(FAULT_PRIVILEGE.U, curStage,
            Mux(curStageIs1, hitPaddr, Mux(s2Return === 1.U, s1PteAddr, s2GpaIn)))
        }.elsewhen(!hitPermOk) {
          respondFault(FAULT_PERMISSION.U, curStage,
            Mux(curStageIs1, hitPaddr, Mux(s2Return === 1.U, s1PteAddr, s2GpaIn)))
        }.elsewhen(hitAdNeed) {
          when(!reqHwAd) {
            respondFault(FAULT_AD.U, curStage,
              Mux(curStageIs1, hitPaddr,
                Mux(s2Return === 1.U, s1PteAddr, s2GpaIn)))
          }.otherwise {
            adReturn := 1.U
            adStage := curStage
            adPtePhys := tlbPtePhys(tlbHitIdx)
            adLineHpa := Cat(tlbPtePhys(tlbHitIdx)(39, 6), 0.U(6.W))
            adLineData := tlbLine(tlbHitIdx)
            val hitAdMask = (1.U(64.W) << 6) |
              Mux(hitWrite, 1.U(64.W) << 7, 0.U(64.W))
            adMask := hitAdMask
            adPteNew := tlbPte(tlbHitIdx) | hitAdMask
            adSetD := hitWrite
            adLineIdx := tlbPtePhys(tlbHitIdx)(5, 3)
            adTlbIdx := tlbHitIdx
            state := sAdIssue
          }
        }.otherwise {
          state := sTlbHitDone
        }
      }.otherwise {
        state := sPwcLookup
      }
    }

    is(sPwcLookup) {
      when(pwcHit) {
        pteFromPwc := true.B
        when(curStageIs1) {
          s1Pte := pwcPte(pwcHitIdx)
          s1PteLine := pwcLine(pwcHitIdx)
          s1LineHpa := pwcLineHpa(pwcHitIdx)
          s1PtePhys := pwcPtePhys(pwcHitIdx)
          s1PteAddr := pwcAddr(pwcHitIdx)
        }.otherwise {
          s2Pte := pwcPte(pwcHitIdx)
          s2PteLine := pwcLine(pwcHitIdx)
          s2LineHpa := pwcLineHpa(pwcHitIdx)
          s2PtePhys := pwcPtePhys(pwcHitIdx)
          s2PteAddr := pwcAddr(pwcHitIdx)
        }
        state := sPteCheck
      }.otherwise {
        pteFromPwc := false.B
        state := sPteFetch
      }
    }

    is(sPteFetch) {
      when(curStageIs1) {
        when(reqNested) {
          s1PteAddr := curPteAddr
          when(!reqS2Mode48 && curLineAddr(39)) {
            respondFault(FAULT_S2_RANGE.U, 2.U, curPteAddr)
          }.otherwise {
            startStage2(curLineAddr, false.B, false.B, 1.U)
          }
        }.otherwise {
          s1PteAddr := curPteAddr
          s1LineHpa := curLineAddr
          s1PtePhys := curPteAddr
          state := sLineReadIssue
        }
      }.otherwise {
        s2PteAddr := curPteAddr
        s2LineHpa := curLineAddr
        s2PtePhys := curPteAddr
        state := sLineReadIssue
      }
    }

    is(sLineReadIssue) {
      when(abortReq) {
        respondFault(FAULT_ABORTED.U, 0.U, 0.U)
      }.otherwise {
        memReq.write := false.B
        memReq.addr := Mux(curStageIs1, s1LineHpa, s2LineHpa)
        io.mem.req.valid := true.B
        when(io.mem.req.fire) { state := sLineReadWait }
      }
    }

    is(sLineReadWait) {
      when(io.mem.resp.valid) {
        when(abortReq) {
          respondFault(FAULT_ABORTED.U, 0.U, 0.U)
        }.otherwise {
          when(curStageIs1) { s1PteLine := io.mem.resp.bits.data }
            .otherwise { s2PteLine := io.mem.resp.bits.data }
          state := sPteSelect
        }
      }
    }

    is(sPteSelect) {
      val line = curPteLine
      val sel = selectPte(line, curPteAddrReg(5, 3))
      when(curStageIs1) { s1Pte := sel }.otherwise { s2Pte := sel }
      state := sPteCheck
    }

    is(sPteCheck) {
      when(!pteV) {
        respondFault(FAULT_INVALID_PTE.U, curStage, curFaultGpa)
      }.elsewhen(pteW && !pteR) {
        respondFault(FAULT_RESERVED.U, curStage, curFaultGpa)
      }.elsewhen(pteReserved) {
        respondFault(FAULT_RESERVED.U, curStage, curFaultGpa)
      }.elsewhen(pteLeaf) {
        when(pteMisaligned) {
          respondFault(FAULT_MISALIGNED.U, curStage, curFaultGpa)
        }.elsewhen(curPrivFault) {
          respondFault(FAULT_PRIVILEGE.U, curStage, curFaultGpa)
        }.elsewhen(curPermFault) {
          respondFault(FAULT_PERMISSION.U, curStage, curFaultGpa)
        }.elsewhen(curAdNeed) {
          when(!reqHwAd) {
            respondFault(FAULT_AD.U, curStage, curFaultGpa)
          }.otherwise {
            adReturn := 0.U
            adStage := curStage
            adPtePhys := curPtePhys
            adLineHpa := curLineHpa
            adLineData := curPteLine
            adMask := curAdMask
            adPteNew := curPteReg | curAdMask
            adSetD := effWrite
            adLineIdx := Mux(curStageIs1, s1PteAddr(5, 3), s2PteAddr(5, 3))
            state := sAdIssue
          }
        }.otherwise {
          when(!pteFromPwc) {
            fillPwcNow(curPteReg, curPteLine, curPtePhys, curLineHpa)
          }
          state := sLeafComplete
        }
      }.otherwise {
        when(curLevel === 0.U) {
          respondFault(FAULT_INVALID_LEVEL.U, curStage, curFaultGpa)
        }.otherwise {
          when(!pteFromPwc) {
            fillPwcNow(curPteReg, curPteLine, curPtePhys, curLineHpa)
          }
          when(curStageIs1) {
            s1GlobalWalk := s1GlobalWalk || pteG
            s1Level := s1Level - 1.U
            s1Base := Cat(ptePpn, 0.U(12.W))
          }.otherwise {
            s2GlobalWalk := s2GlobalWalk || pteG
            s2Level := s2Level - 1.U
            s2Base := Cat(ptePpn, 0.U(12.W))
          }
          state := sPwcLookup
        }
      }
    }

    is(sLeafComplete) {
      when(curStageIs1) {
        val pte = s1Pte
        val ppn = pte(37, 10)
        val gpa = leafPageAddr(ppn, curVa64, s1Level)
        val global = s1GlobalWalk || pte(5)
        when(reqS2En && !reqS2Mode48 && gpa(39)) {
          respondFault(FAULT_S2_RANGE.U, 2.U, gpa)
        }.otherwise {
          fillTlbNow(ppn, s1Level, pte, s1PteLine, s1PteAddr, s1PtePhys, global)
          when(reqS2En) {
            startStage2(gpa, reqWrite, reqExec,
              Mux(reqKind === 2.U, 2.U, 0.U))
          }.otherwise {
            when(reqKind === 2.U) {
              scanHpaReg := gpa
              scanGpaReg := gpa
              state := sScanReadIssue
            }.otherwise {
              respondSuccess(gpa, gpa)
            }
          }
        }
      }.otherwise {
        val pte = s2Pte
        val ppn = pte(37, 10)
        val hpa = leafPageAddr(ppn, curVa64, s2Level)
        val global = s2GlobalWalk || pte(5)
        fillTlbNow(ppn, s2Level, pte, s2PteLine, s2PteAddr, s2PtePhys, global)
        when(s2Return === 1.U) {
          s1LineHpa := hpa
          s1PtePhys := hpa + Cat(0.U(34.W), s1PteAddr(5, 0))
          curStage := 1.U
          state := sLineReadIssue
        }.elsewhen(s2Return === 2.U) {
          scanHpaReg := hpa
          scanGpaReg := s2GpaIn
          state := sScanReadIssue
        }.otherwise {
          respondSuccess(hpa, s2GpaIn)
        }
      }
    }

    is(sAdIssue) {
      when(abortReq) {
        respondFault(FAULT_ABORTED.U, 0.U, 0.U)
      }.otherwise {
        when(reqAdAtomic) {
          memReq.atomic := true.B
          memReq.atomicOp := AtomOp.OR.U(3.W)
          memReq.atomicSize := 3.U
          memReq.atomicData := adMask
          memReq.addr := adPtePhys
        }.otherwise {
          memReq.write := true.B
          memReq.addr := adLineHpa
          memReq.data := replacePte(adLineData, adLineIdx, adPteNew)
          memReq.strb := Fill(64, 1.U(1.W))
        }
        io.mem.req.valid := true.B
        when(io.mem.req.fire) { state := sAdWait }
      }
    }

    is(sAdWait) {
      when(io.mem.resp.valid) {
        when(abortReq) {
          respondFault(FAULT_ABORTED.U, 0.U, 0.U)
        }.otherwise {
          adCnt := adCnt + 1.U
          when(adReturn === 1.U) {
            when(reqEpoch === flushEpoch) {
              val idx = adTlbIdx
              tlbA(idx) := true.B
              tlbD(idx) := tlbD(idx) || adSetD
              tlbPte(idx) := adPteNew
              when(!reqAdAtomic) {
                tlbLine(idx) := replacePte(adLineData, adLineIdx, adPteNew)
              }
            }
            for (i <- 0 until PWC_ENTRIES) {
              when(pwcValid(i) && (pwcStage(i) === adStage) &&
                (pwcPtePhys(i) === adPtePhys)) {
                pwcValid(i) := false.B
              }
            }
            state := sTlbHitDone
          }.otherwise {
            when(adStage === 1.U) {
              s1Pte := adPteNew
              when(!reqAdAtomic) {
                s1PteLine := replacePte(adLineData, adLineIdx, adPteNew)
              }
            }.otherwise {
              s2Pte := adPteNew
              when(!reqAdAtomic) {
                s2PteLine := replacePte(adLineData, adLineIdx, adPteNew)
              }
            }
            for (i <- 0 until PWC_ENTRIES) {
              when(pwcValid(i) && (pwcStage(i) === adStage) &&
                (pwcPtePhys(i) === adPtePhys)) {
                pwcValid(i) := false.B
              }
            }
            state := sLeafComplete
          }
        }
      }
    }

    is(sTlbHitDone) {
      when(curStageIs1) {
        when(reqS2En) {
          when(!reqS2Mode48 && hitPaddr(39)) {
            respondFault(FAULT_S2_RANGE.U, 2.U, hitPaddr)
          }.otherwise {
            startStage2(hitPaddr, reqWrite, reqExec,
              Mux(reqKind === 2.U, 2.U, 0.U))
          }
        }.otherwise {
          when(reqKind === 2.U) {
            scanHpaReg := hitPaddr
            scanGpaReg := hitPaddr
            state := sScanReadIssue
          }.otherwise {
            respondSuccess(hitPaddr, hitPaddr)
          }
        }
      }.otherwise {
        val hpa = hitPaddr
        when(s2Return === 1.U) {
          s1LineHpa := hpa
          s1PtePhys := hpa + Cat(0.U(34.W), s1PteAddr(5, 0))
          curStage := 1.U
          state := sLineReadIssue
        }.elsewhen(s2Return === 2.U) {
          scanHpaReg := hpa
          scanGpaReg := s2GpaIn
          state := sScanReadIssue
        }.otherwise {
          respondSuccess(hpa, s2GpaIn)
        }
      }
    }

    is(sScanReadIssue) {
      when(abortReq) {
        respondFault(FAULT_ABORTED.U, 0.U, 0.U)
      }.otherwise {
        memReq.write := false.B
        memReq.addr := scanHpaReg
        io.mem.req.valid := true.B
        when(io.mem.req.fire) { state := sScanReadWait }
      }
    }

    is(sScanReadWait) {
      when(io.mem.resp.valid && (io.scanBeat.ready || abortReq)) {
        when(abortReq) {
          respondFault(FAULT_ABORTED.U, 0.U, 0.U)
        }.otherwise {
          transCnt := transCnt + 1.U
          respPaddr := scanHpaReg
          respGpa := scanGpaReg
          respFault := false.B
          respCode := 0.U
          respStage := 0.U
          when(scanIdx + 1.U >= scanPages) {
            state := sResp
          }.otherwise {
            scanIdx := scanIdx + 1.U
            scanVaCur := scanVaCur + 4096.U(64.W)
            startStage1()
          }
        }
      }
    }

    is(sResp) {
      val finishNow = !ctlReg(1) || abortReq
      when(finishNow) {
        val finalFault = respFault || abortReq
        val finalCode = Mux(abortReq, FAULT_ABORTED.U, respCode)
        val finalStage = Mux(abortReq, 0.U(2.W), respStage)
        val finalGpa = Mux(abortReq, 0.U(40.W), respGpa)
        when(finalFault) {
          faultFlag := true.B
          faultCodeReg := finalCode
          faultStageReg := finalStage
          doneFlag := false.B
          scanoutDoneFlag := false.B
          faultCnt := faultCnt + 1.U
          paddrLoReg := 0.U
          paddrHiReg := 0.U
          gpaLoReg := finalGpa(31, 0)
          gpaHiReg := finalGpa(39, 32)
        }.otherwise {
          doneFlag := true.B
          faultFlag := false.B
          faultCodeReg := 0.U
          faultStageReg := 0.U
          paddrLoReg := respPaddr(31, 0)
          paddrHiReg := respPaddr(39, 32)
          gpaLoReg := respGpa(31, 0)
          gpaHiReg := respGpa(39, 32)
          when(reqKind =/= 2.U) {
            transCnt := transCnt + 1.U
          }.otherwise {
            scanoutDoneFlag := true.B
          }
        }
        abortReq := false.B
        state := sIdle
      }
    }
  }

  // -------------------------------------------------------------- host writes
  when(io.hostWr) {
    switch(io.hostAddr) {
      is(CTL.U(4.W)) { ctlReg := io.hostWdata(9, 0) }
      is(DESC.U(4.W)) { descReg := io.hostWdata }
      is(VA_LO.U(4.W)) { vaLoReg := io.hostWdata }
      is(VA_HI.U(4.W)) { vaHiReg := io.hostWdata }
      is(SATP1_LO.U(4.W)) { satp1LoReg := io.hostWdata }
      is(SATP1_HI.U(4.W)) { satp1HiReg := io.hostWdata }
      is(SATP2_LO.U(4.W)) { satp2LoReg := io.hostWdata }
      is(SATP2_HI.U(4.W)) { satp2HiReg := io.hostWdata }
      is(CFG.U(4.W)) { cfgReg := io.hostWdata }
      is(RANGE.U(4.W)) { rangeReg := io.hostWdata }
    }
  }

  // CMD W1P actions.
  when(cmdWr) {
    when(cmdWdata(8)) {
      faultFlag := false.B
      faultCodeReg := 0.U
      faultStageReg := 0.U
    }
    when(cmdWdata(7)) {
      when(state =/= sIdle) { abortReq := true.B }
    }
    when(cmdActionBits =/= 0.U) {
      when(cmdMulti) {
        faultFlag := true.B
        faultCodeReg := FAULT_BAD_DESC.U
        faultStageReg := 0.U
        faultCnt := faultCnt + 1.U
        doneFlag := false.B
        scanoutDoneFlag := false.B
        paddrLoReg := 0.U
        paddrHiReg := 0.U
        gpaLoReg := 0.U
        gpaHiReg := 0.U
      }.elsewhen(flushCmdBit) {
        val fStage = rangeReg(29, 28)
        val fEngEn = rangeReg(30)
        val fIncG = rangeReg(31)
        val fRangeReserved = rangeReg(27, 8) =/= 0.U
        val fPages = rangeReg(7, 0)
        val fPagesOk = (fPages >= 1.U) && (fPages <= MAX_PAGES.U)
        val fVa = vaReg
        val fVaAligned = fVa(11, 0) === 0.U
        val fVaLow = fVa(63, 48) === 0.U
        val fVaStart = Cat(0.U(1.W), fVa(47, 12))
        val fVaEnd = fVaStart + fPages.pad(37)
        val fVaEndOk = (fVaEnd <= (BigInt(1) << 36).U(37.W))
        val isVaFlush = cmdWdata(5)
        val fVaOk = !isVaFlush ||
          (fVaAligned && fVaLow && fPagesOk && fVaEndOk)
        val fEngOk = !fEngEn || (descEngine <= ENGINE_SCANOUT.U)
        when((fStage === 3.U) || fRangeReserved || !fVaOk || !fEngOk) {
          faultFlag := true.B
          faultCodeReg := Mux(!fEngOk, FAULT_BAD_DESC.U, FAULT_BAD_RANGE.U)
          faultStageReg := 0.U
          faultCnt := faultCnt + 1.U
          doneFlag := false.B
          scanoutDoneFlag := false.B
          paddrLoReg := 0.U
          paddrHiReg := 0.U
          gpaLoReg := 0.U
          gpaHiReg := 0.U
        }.otherwise {
          flushEpoch := flushEpoch + 1.U
          when(flushPending) {
            pendAll := true.B
            pendAsid := false.B
            pendVmid := false.B
            pendVa := false.B
          }.otherwise {
            pendStage := fStage
            pendEngineEn := fEngEn
            pendEngine := descEngine
            pendIncludeGlobal := fIncG
            when(cmdWdata(2)) {
              pendAll := true.B
            }.elsewhen(cmdWdata(3)) {
              pendAsid := true.B
              pendAsidVal := descAsid
            }.elsewhen(cmdWdata(4)) {
              pendVmid := true.B
              pendVmidVal := descVmid
            }.otherwise {
              pendVa := true.B
              pendVaVal := fVa
              pendVaPages := fPages
              pendVaAsid := descAsid
              pendVaVmid := descVmid
            }
          }
        }
      }.elsewhen(cmdWdata(6)) {
        fencePending := true.B
      }.elsewhen(cmdWdata(0) || cmdWdata(1)) {
        when((state =/= sIdle) || flushPending || fencePending) {
          faultFlag := true.B
          faultCodeReg := FAULT_BUSY.U
          faultStageReg := 0.U
          faultCnt := faultCnt + 1.U
          doneFlag := false.B
          scanoutDoneFlag := false.B
          paddrLoReg := 0.U
          paddrHiReg := 0.U
          gpaLoReg := 0.U
          gpaHiReg := 0.U
        }.otherwise {
          val isScan = cmdWdata(1)
          reqKind := Mux(isScan, 2.U, 1.U)
          reqEnabled := ctlReg(0)
          reqVa := vaReg
          reqSatp1 := satp1Reg
          reqSatp2 := satp2Reg
          reqAccess := Mux(isScan, ACCESS_READ.U(3.W), descAccess)
          reqWrite := Mux(isScan, false.B, descAccess === ACCESS_WRITE.U)
          reqExec := Mux(isScan, false.B, descAccess === ACCESS_EXEC.U)
          reqUser := Mux(isScan, false.B, descUser)
          reqEngine := Mux(isScan, ENGINE_SCANOUT.U(3.W), descEngine)
          reqAsid := descAsid
          reqVmid := descVmid
          reqCtx := descCtx
          reqSum := Mux(isScan, true.B, ctlReg(8))
          reqMxr := Mux(isScan, false.B, ctlReg(9))
          reqHwAd := ctlReg(3)
          reqAdAtomic := ctlReg(4)
          reqS2En := ctlReg(5)
          reqNested := ctlReg(6)
          reqSharedTag := ctlReg(7)
          reqEpoch := flushEpoch
          reqCfg := cfgReg
          reqRange := rangeReg
          scanPages := rangeReg(7, 0)
          scanIdx := 0.U
          scanVaCur := vaReg
          respFault := false.B
          respCode := 0.U
          respStage := 0.U
          respPaddr := 0.U
          respGpa := 0.U
          doneFlag := false.B
          scanoutDoneFlag := false.B
          state := sStart
        }
      }
    }
  }

  // ------------------------------------------------------------- host reads
  val stateCat = Mux(state === sIdle, 0.U(3.W),
    Mux(state === sStart, 1.U(3.W),
      Mux(state === sAdIssue || state === sAdWait, 3.U(3.W),
        Mux(state === sScanReadIssue || state === sScanReadWait, 4.U(3.W),
          Mux(state === sResp, 5.U(3.W), 2.U(3.W))))))
  val busy = (state =/= sIdle) || flushPending || fencePending
  val irq = faultFlag && ctlReg(2)

  val statusWord = Cat(
    faultCodeReg,
    paddrHiReg,
    0.U(3.W),
    stateCat,
    faultStageReg,
    scanoutDoneFlag,
    irq,
    faultFlag,
    doneFlag,
    ctlReg(1),
    !busy,
    busy,
    ctlReg(0)
  )
  val diagWord = Cat(flushCnt, adCnt, faultCnt, transCnt, gpaHiReg)

  io.busy := busy
  io.hwAd := ctlReg(3)
  io.hwAdAtomic := ctlReg(4)
  io.hostSatp1 := satp1Reg
  io.hostCtl := ctlReg
  io.irq := irq
  io.hostRdata := MuxLookup(io.hostAddr, 0.U(32.W))(Seq(
    CAP.U(4.W) -> CAP_VALUE.U(32.W),
    CTL.U(4.W) -> ctlReg.pad(32),
    CMD.U(4.W) -> 0.U(32.W),
    DESC.U(4.W) -> descReg,
    VA_LO.U(4.W) -> vaLoReg,
    VA_HI.U(4.W) -> vaHiReg,
    SATP1_LO.U(4.W) -> satp1LoReg,
    SATP1_HI.U(4.W) -> satp1HiReg,
    SATP2_LO.U(4.W) -> satp2LoReg,
    SATP2_HI.U(4.W) -> satp2HiReg,
    CFG.U(4.W) -> cfgReg,
    RANGE.U(4.W) -> rangeReg,
    STATUS.U(4.W) -> statusWord,
    RESULT_LO.U(4.W) -> paddrLoReg,
    GPA_LO.U(4.W) -> gpaLoReg,
    DIAG.U(4.W) -> diagWord
  ))
}
