package aurora

import circt.stage.ChiselStage

/** Elaborate the opt-in G4.4.4d extended ATS/PRI service (AtsPriVai) for the
  * directed Verilator differential in `tests/vaiommu/`. */
object AtsPriVaiGen extends App {
  val out = args.headOption.getOrElse("build/rtl-atspri-vai-unit")
  println(s"[aurora] elaborating AtsPriVai -> $out")
  val c = AuroraConfig.default.copy(
    useMmu = true, sharedMmu = true, tlbInvalidation = true, atsPri = true,
    vaiommu = true)
  ChiselStage.emitSystemVerilogFile(new AtsPriVai(c),
    Array("--target-dir", out))
}
