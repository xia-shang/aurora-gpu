package aurora

import chisel3._
import chisel3.util._

/** One memory transaction: a full 64-byte cache line (read) or a strobed write. */
class AuroraMemReq(c: AuroraConfig) extends Bundle {
  val write = Bool()
  val addr = UInt(c.addrBits.W)
  val data = UInt(c.dataBits.W)
  val strb = UInt((c.dataBits / 8).W)
  val id = UInt(4.W)
  // Atomic sideband. `atomic` marks a read-modify-write; the backing memory
  // performs the RMW in one indivisible step and returns the old value in
  // `resp.data(63,0)` (little-endian low/high words). `write` is false on
  // atomic requests. `atomicSize` encodes 0=1B/1=2B/2=4B/3=8B; the RTL emits
  // 4-byte atomics (`atomicSize=2`) and the bounded 64-bit global atomic
  // subset (`atomicSize=3`).
  val atomic = Bool()
  val atomicOp = UInt(3.W)
  val atomicSize = UInt(2.W)
  val atomicData = UInt(64.W)
  val atomicCmp = UInt(64.W)
  val atomicSigned = Bool()
  // G3.5d bounded sector-fill sideband: bit s selects the 32-byte sector at
  // line offset 32*s. The external 64-byte line ABI is unchanged: a fill read
  // still moves one 512-bit line, while this mask selects which sectors the
  // cache may install and return. Writes/atomics carry the touched sectors.
  val sectorMask = UInt(MemSector.count(c).W)
  // G4.2g.2 per-request cache-policy sideband (only consumed when
  // `AuroraConfig.l2PolicySideband` is enabled; every existing master drives
  // 0=inherit global). 0 inherit, 1 default, 2 evict-first,
  // 3 no-allocate/write-through, 4..7 reserved and rejected loudly by the L2.
  val cachePolicy = UInt(3.W)
}

class AuroraMemResp(c: AuroraConfig) extends Bundle {
  val data = UInt(c.dataBits.W)
  val id = UInt(4.W)
  // Sectors backed by this response. A partial fill reports only the sectors
  // the responder installed/authorized; requesters must not install other
  // sectors from the full 512-bit payload (they may hold stale cache state).
  val sectorMask = UInt(MemSector.count(c).W)
}

/** Shared sector-mask geometry helpers (64-byte lines / 32-byte sectors). */
object MemSector {
  def count(c: AuroraConfig): Int = math.max((c.dataBits / 8) / 32, 1)
  def full(c: AuroraConfig): UInt = ((BigInt(1) << count(c)) - 1).U(count(c).W)
}

/** Simple pipelined memory port. One request may be outstanding per master. */
class AuroraMemPort(c: AuroraConfig) extends Bundle {
  val req = Decoupled(new AuroraMemReq(c))
  val resp = Flipped(Decoupled(new AuroraMemResp(c)))
}

/** S5.4 opt-in write-back L1D evidence counters (present only when
  * `AuroraConfig.l1WriteBack` is enabled; default CU/L1 block ABI unchanged). */
class L1WbStats extends Bundle {
  val writeHits = UInt(32.W)
  val dirtySectors = UInt(32.W)
  val evictionWritebacks = UInt(32.W)
  val evictionSectors = UInt(32.W)
  val flushWritebacks = UInt(32.W)
  val flushSectors = UInt(32.W)
  val writebackReqs = UInt(32.W)
  val writebackBytes = UInt(32.W)
  val flushCount = UInt(32.W)
  val dirtyLineCount = UInt(32.W)
}

/** L1D access used by the SIMT load/store unit.
  *
  * Word mode (`line=false`, the default) is the original contract: `addr` is
  * the lane byte address, `data`/`strb` carry one 32-bit store, and
  * [[L1Resp.data]] returns one word. Line mode (`line=true`) is the coalescer
  * path: `addr` is a 64-byte line base, `lineData`/`lineStrb` carry a full
  * strobed line write, and [[L1Resp.lineData]] returns the full 512-bit line
  * on a load (filling L1D once for the whole group).
  */
class L1Req(c: AuroraConfig) extends Bundle {
  val write = Bool()
  val addr = UInt(c.addrBits.W)
  val data = UInt(32.W)
  val strb = UInt(4.W)
  val line = Bool()
  val lineData = UInt(c.dataBits.W)
  val lineStrb = UInt((c.dataBits / 8).W)
  // Atomic RMW sideband (see [[AuroraMemReq]]). 4- and 8-byte atomics use
  // the low 32/64 bits of `atomicData`/`atomicCmp`.
  val atomic = Bool()
  val atomicOp = UInt(3.W)
  val atomicSize = UInt(2.W)
  val atomicData = UInt(64.W)
  val atomicCmp = UInt(64.W)
  val atomicSigned = Bool()
  /** S5.3 shader in-instruction cache-policy sideband (0 inherit, 1 default,
    * 2 evict-first, 3 no-allocate; 4..7 reserved and faulted before issue in
    * the opt-in shaderCachePolicy profile). */
  val cachePolicy = UInt(3.W)
}

class L1Resp(c: AuroraConfig) extends Bundle {
  val data = UInt(32.W)
  // High word of a 64-bit atomic's pre-update value (little-endian).
  val dataHi = UInt(32.W)
  // Echo of `L1Req.line` and, for a line read, the filled 512-bit line.
  val line = Bool()
  val lineData = UInt(c.dataBits.W)
}

class ICacheReq(c: AuroraConfig) extends Bundle {
  /** Virtual PC, kept for debug/tracing only. */
  val pc = UInt(32.W)
  /** Translated physical address the L1I indexes/tags/fetches with. */
  val paddr = UInt(c.addrBits.W)
}

class ICacheResp extends Bundle {
  val inst = UInt(64.W)
  val fault = Bool()
}

class SmemReq(c: AuroraConfig) extends Bundle {
  val write = Bool()
  val addr = UInt(log2Ceil(c.smemBytes).W)
  val data = UInt(32.W)
  val strb = UInt(4.W)
  // Shared atomic RMW sideband (ATOMS). `atomicSize` 2=32-bit, 3=64-bit;
  // 64-bit operands/compare values are little-endian register pairs.
  val atomic = Bool()
  val atomicOp = UInt(3.W)
  val atomicSize = UInt(2.W)
  val atomicData = UInt(64.W)
  val atomicCmp = UInt(64.W)
  val atomicSigned = Bool()
}

class SmemResp extends Bundle {
  val data = UInt(32.W)
  // High word of a 64-bit shared atomic's pre-update value.
  val dataHi = UInt(32.W)
}

/** Launch descriptor broadcast by the command processor to a CU.
  *
  * `gridDim`/`blockDim` keep their legacy 1-D meaning (total workgroups and
  * total threads per workgroup). `gridX/Y/Z` and `blockX/Y/Z` carry the real
  * 3-D shape: each grid axis is 1..65535, the total is 1..2^32-1 workgroups;
  * each block axis is 1..128, the product is 1..128 threads. For a legacy
  * 1-D launch the y/z axes are 1 and x equals the legacy total.
  */
class KernelLaunch(c: AuroraConfig) extends Bundle {
  val codeAddr = UInt(32.W)
  val constAddr = UInt(c.addrBits.W)
  val wgId = UInt(32.W)
  val gridDim = UInt(16.W)
  val blockDim = UInt(10.W)
  val gridX = UInt(16.W)
  val gridY = UInt(16.W)
  val gridZ = UInt(16.W)
  val blockX = UInt(10.W)
  val blockY = UInt(10.W)
  val blockZ = UInt(10.W)
  val entryPc = UInt(32.W)
  /** A2f: this dispatch resumes a mid-workgroup checkpoint spilled to the
    * context's configured spill window. When set the CU restores the full
    * SIMT checkpoint from memory before executing the same workgroup again. */
  val checkpointRestore = Bool()
  /** Pipeline-statistics launch kind (0 none, 1 compute, 2 vertex,
    * 3 fragment) for the hardware CU-launch counter path. */
  val kind = UInt(2.W)
}

/** One workgroup's completion.
  *
  * G7.6b: a faulted completion also carries the CU's precise first-fault
  * record: the faulting instruction PC, the first faulting lane and its warp,
  * the virtual address (0 when the fault is not address-related) and the
  * access type (0 none, 1 load, 2 store, 3 fetch). The fields are meaningful
  * only when `fault` is set; a non-fault completion drives them to zero.
  */
class WgDone extends Bundle {
  val wgId = UInt(32.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
  val faultPc = UInt(32.W)
  /** Lane index within the warp (0..lanes-1). */
  val faultLane = UInt(6.W)
  /** Warp index within the CU (0..warpsPerCU-1). */
  val faultWarp = UInt(4.W)
  /** Faulting virtual address; 0 when the fault has no memory operand. */
  val faultAddr = UInt(64.W)
  /** 0 none, 1 load, 2 store, 3 fetch. */
  val faultAccess = UInt(2.W)
}
