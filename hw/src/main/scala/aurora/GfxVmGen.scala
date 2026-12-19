package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone graphics memory translator for the directed
  * bench in `tests/gfx_vm/`. */
object GfxVmGen extends App {
  val out = args.headOption.getOrElse("build/rtl-gfx-vm")
  println(s"[aurora] elaborating GfxMemTranslator -> $out")
  val c = AuroraConfig.default.copy(
    numCU = 1, clusterCUs = 1, warpsPerCU = 2, useMmu = false,
    sharedMmu = false)
  ChiselStage.emitSystemVerilogFile(new GfxMemTranslator(c),
    Array("--target-dir", out))
}
