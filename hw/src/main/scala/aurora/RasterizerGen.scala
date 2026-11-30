package aurora

import circt.stage.ChiselStage

/** Elaboration entry point for the standalone rasterizer.
  *
  * Usage from the `hw` directory (or through scripts/sbt.sh):
  * {{{
  *   runMain aurora.RasterizerGen build/rtl-raster
  * }}}
  */
object RasterizerGen extends App {
  val out = args.headOption.getOrElse("build/rtl-raster")
  println(s"[aurora] elaborating Rasterizer -> $out")
  ChiselStage.emitSystemVerilogFile(new Rasterizer(AuroraConfig.default), Array("--target-dir", out))
}
