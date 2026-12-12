package aurora

import circt.stage.ChiselStage

/** Elaborate the G6.6b/c texture unit and its cache on their own.
  *
  * `TextureUnit.sv` is the sampler datapath + cache used by `tests/tmu/tmu_tb`.
  * `TextureCache.sv` is emitted separately so the directed MSHR merge/full
  * tests can drive more than one outstanding lookup, which the single-
  * outstanding sampler cannot produce.
  */
object TmuGen extends App {
  val out = args.headOption.getOrElse("build/rtl-tmu")
  val c = SimConfig()
  println(s"[aurora] elaborating TextureUnit/TextureCache -> $out " +
    s"(lanes=${c.lanes}, addrBits=${c.addrBits}, dataBits=${c.dataBits})")
  ChiselStage.emitSystemVerilogFile(new TextureUnit(c), Array("--target-dir", out))
  ChiselStage.emitSystemVerilogFile(new TextureCache(c), Array("--target-dir", out))
}
