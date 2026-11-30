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
}

class AuroraMemResp(c: AuroraConfig) extends Bundle {
  val data = UInt(c.dataBits.W)
  val id = UInt(4.W)
}

/** Simple pipelined memory port. One request may be outstanding per master. */
class AuroraMemPort(c: AuroraConfig) extends Bundle {
  val req = Decoupled(new AuroraMemReq(c))
  val resp = Flipped(Decoupled(new AuroraMemResp(c)))
}

/** Word-granular L1 access used by the SIMT load/store unit. */
class L1Req(c: AuroraConfig) extends Bundle {
  val write = Bool()
  val addr = UInt(c.addrBits.W)
  val data = UInt(32.W)
  val strb = UInt(4.W)
}

class L1Resp(c: AuroraConfig) extends Bundle {
  val data = UInt(32.W)
}

class ICacheReq(c: AuroraConfig) extends Bundle {
  val pc = UInt(32.W)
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
}

class SmemResp extends Bundle {
  val data = UInt(32.W)
}

/** Launch descriptor broadcast by the command processor to a CU. */
class KernelLaunch(c: AuroraConfig) extends Bundle {
  val codeAddr = UInt(32.W)
  val constAddr = UInt(c.addrBits.W)
  val wgId = UInt(32.W)
  val gridDim = UInt(16.W)
  val blockDim = UInt(10.W)
  val entryPc = UInt(32.W)
}

/** One workgroup's completion. */
class WgDone extends Bundle {
  val wgId = UInt(32.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
}
