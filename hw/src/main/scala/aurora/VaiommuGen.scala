package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone bounded G4.4.4d Vaiommu service for the directed
  * Verilator bench in `tests/vaiommu/`. */
object VaiommuGen extends App {
  val out = args.headOption.getOrElse("build/rtl-vaiommu-unit")
  println(s"[aurora] elaborating Vaiommu -> $out")
  val c = AuroraConfig.default.copy(
    useMmu = true, sharedMmu = true, tlbInvalidation = true, atsPri = true,
    vaiommu = true)
  ChiselStage.emitSystemVerilogFile(new Vaiommu(c),
    Array("--target-dir", out))
}
