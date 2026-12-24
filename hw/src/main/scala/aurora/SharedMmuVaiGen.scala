package aurora

import circt.stage.ChiselStage

/** Elaborate the opt-in Batch-15 residual shared MMU/TLB service (Sv48,
  * hardware A/D and precise PWC VA-range invalidation under `vaiommu`) for
  * the directed Verilator differential in `tests/memres/`. */
object SharedMmuVaiGen extends App {
  val out = args.headOption.getOrElse("build/rtl-shared-mmu-vai")
  println(s"[aurora] elaborating SharedMmuVai -> $out")
  val c = AuroraConfig.default.copy(
    numCU = 2, clusterCUs = 1, warpsPerCU = 2, useMmu = true,
    sharedMmu = true, tlbInvalidation = true, atsPri = true, vaiommu = true)
  ChiselStage.emitSystemVerilogFile(new SharedMmu(c, 1 + c.numCU),
    Array("--target-dir", out))
}
