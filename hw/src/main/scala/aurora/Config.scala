package aurora

import chisel3._

/** Central configuration for the Aurora GPU. */
case class AuroraConfig(
    numCU: Int = 2,
    warpsPerCU: Int = 4,
    lanes: Int = 32,
    sublanes: Int = 8,
    gprs: Int = 32,
    uregs: Int = 16,
    preds: Int = 8,
    smemBytes: Int = 32 * 1024,
    l1Bytes: Int = 16 * 1024,
    l2Bytes: Int = 256 * 1024,
    addrBits: Int = 40,
    dataBits: Int = 512,
    fbWidth: Int = 256,
    fbHeight: Int = 256,
    useMMA: Boolean = true,
    /** Instantiate the Sv39 MMU/TLB in every CU and translate global LSU
      * accesses. When false the RTL keeps the original physical-address path
      * (no MMU state, no extra memory master, no added latency). */
    useMmu: Boolean = false,
    /** Instantiate the conservative lane coalescer in the SIMT global LSU
      * (docs/03-memory-model.md §3.2). When false the LSU keeps the original
      * serialised one-lane-per-L1-request path and none of the line-mode
      * logic is elaborated. */
    coalesce: Boolean = true
) {
  require(warpsPerCU > 0 && (warpsPerCU & (warpsPerCU - 1)) == 0, "warpsPerCU must be a power of two")
  require(lanes % sublanes == 0)
  def lanesPerCycle: Int = sublanes
}

object AuroraConfig {
  val default: AuroraConfig = AuroraConfig()
}
