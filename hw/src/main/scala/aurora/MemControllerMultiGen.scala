package aurora

import circt.stage.ChiselStage

/** Elaborate the opt-in S5.1 multi-outstanding bank-aware controller for the
  * standalone calibration bench (`tests/memctl/run.sh --multi`). */
object MemControllerMultiGen extends App {
  val out = args.headOption.getOrElse("build/rtl-memctl-multi")
  val c = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
    warpsPerCU = 2, memCtl = true, memCtlMulti = true)
  println(s"[aurora] elaborating MemControllerMulti -> $out")
  ChiselStage.emitSystemVerilogFile(
    new MemControllerMulti(c),
    Array("--target-dir", out))
}
