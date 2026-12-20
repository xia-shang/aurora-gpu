package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone bounded coherent I/O coordinator for the
  * directed Verilator bench in `tests/cohio/`. */
object CohIoCoordinatorGen extends App {
  val out = args.headOption.getOrElse("build/rtl-coh-io-unit")
  println(s"[aurora] elaborating CohIoCoordinator -> $out")
  val c = AuroraConfig.default.copy(cohIo = true)
  ChiselStage.emitSystemVerilogFile(new CohIoCoordinator(c),
    Array("--target-dir", out))
}
