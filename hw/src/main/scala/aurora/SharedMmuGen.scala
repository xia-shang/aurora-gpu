package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone shared GPU MMU/TLB service (three ports: CP,
  * CU0, CU1) for the directed differential bench in `tests/shared_mmu/`. */
object SharedMmuGen extends App {
  val out = args.headOption.getOrElse("build/rtl-shared-mmu")
  println(s"[aurora] elaborating SharedMmu -> $out")
  val c = AuroraConfig.default.copy(
    numCU = 2, clusterCUs = 1, warpsPerCU = 2, useMmu = true, sharedMmu = true)
  ChiselStage.emitSystemVerilogFile(new SharedMmu(c, 1 + c.numCU),
    Array("--target-dir", out))
}
