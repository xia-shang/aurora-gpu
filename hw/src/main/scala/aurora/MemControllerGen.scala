package aurora

import circt.stage.ChiselStage

/** Elaborate the G4.2g standalone bounded [[MemController]] bench model.
  *
  * Run from `tests/memctl/run.sh`. The controller geometry is independent of
  * the cache topology; it keeps the default 40-bit address and 512-bit line
  * ABI so the bench exercises exactly the integrated port contract.
  */
object MemControllerGen extends App {
  val out = args.headOption.getOrElse("build/rtl-memctl")
  val c = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
    warpsPerCU = 2, memCtl = true)
  println(s"[aurora] elaborating MemController -> $out")
  ChiselStage.emitSystemVerilogFile(
    new MemController(c),
    Array("--target-dir", out))
}
