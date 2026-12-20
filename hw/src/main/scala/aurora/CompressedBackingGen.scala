package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone bounded [[CompressedBacking]] unit bench model.
  *
  * Run from `tests/l2comp/run.sh`. The sidecar sits on the 64-byte beat port
  * used by both 64 B and 128 B L2 line modes, so the bench exercises the
  * exact integrated external ABI.
  */
object CompressedBackingGen extends App {
  val out = args.headOption.getOrElse("build/rtl-l2comp")
  val c = AuroraConfig.default.copy(numCU = 1, clusterCUs = 1,
    warpsPerCU = 2, l2CompBacking = true)
  println(s"[aurora] elaborating CompressedBacking -> $out")
  ChiselStage.emitSystemVerilogFile(
    new CompressedBacking(c),
    Array("--target-dir", out))
}
