package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone bounded ATS/PRI page-request/invalidation service
  * for the directed Verilator bench in `tests/atspr/`. */
object AtsPriGen extends App {
  val out = args.headOption.getOrElse("build/rtl-atspr-unit")
  println(s"[aurora] elaborating AtsPri -> $out")
  val c = AuroraConfig.default.copy(
    atsPri = true, useMmu = true, sharedMmu = true, tlbInvalidation = true)
  ChiselStage.emitSystemVerilogFile(new AtsPri(c),
    Array("--target-dir", out))
}
