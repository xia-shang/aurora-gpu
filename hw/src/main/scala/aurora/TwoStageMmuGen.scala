package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone bounded two-stage MMU for `tests/two_stage/`. */
object TwoStageMmuGen extends App {
  val out = args.headOption.getOrElse("build/rtl-two-stage")
  println(s"[aurora] elaborating TwoStageMmu -> $out")
  ChiselStage.emitSystemVerilogFile(new TwoStageMmu(AuroraConfig.default),
    Array("--target-dir", out))
}
