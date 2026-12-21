package aurora

import circt.stage.ChiselStage

/** Elaborate the G6.6b/c texture unit and its cache on their own.
  *
  * `TextureUnit.sv` is the sampler datapath + cache used by `tests/tmu/tmu_tb`.
  * `TextureCache.sv` is emitted separately so the directed MSHR merge/full
  * tests can drive more than one outstanding lookup, which the single-
  * outstanding sampler cannot produce.
  */
/** Elaborate the opt-in G6.6q.4b texture unit with descriptor-provided
  * address-translation ports for the standalone `tests/texmmu` bench. */
object TexMmuGen extends App {
  val out = args.headOption.getOrElse("build/rtl-texmmu-unit")
  val c = SimConfig().copy(useMmu = true, textureMmu = true, sharedMmu = false,
    sharedL1t = false, sharedL0t = false, tmuSlices = 1)
  println(s"[aurora] elaborating TextureUnit(textureMmu) -> $out")
  ChiselStage.emitSystemVerilogFile(new TextureUnit(c),
    Array("--target-dir", out))
}

object TmuGen extends App {
  val out = args.headOption.getOrElse("build/rtl-tmu")
  val c = SimConfig()
  println(s"[aurora] elaborating TextureUnit/TextureCache -> $out " +
    s"(lanes=${c.lanes}, addrBits=${c.addrBits}, dataBits=${c.dataBits})")
  ChiselStage.emitSystemVerilogFile(new TextureUnit(c), Array("--target-dir", out))
  ChiselStage.emitSystemVerilogFile(new TextureCache(c), Array("--target-dir", out))
  // Standalone shared L1T cache for the directed/randomized multi-requester
  // bench (four tagged requester ports, bounded 16 KiB 2-way / 4 MSHR).
  val cs = SimConfig().copy(sharedL1t = true, sharedL1tBytes = 16 * 1024,
    sharedL1tWays = 2, sharedL1tMshrEntries = 4)
  println(s"[aurora] elaborating SharedTextureCache (4 requester ports) -> $out " +
    s"(bytes=${cs.sharedL1tBytes}, ways=${cs.sharedL1tWays}, " +
    s"mshrs=${cs.sharedL1tMshrEntries})")
  ChiselStage.emitSystemVerilogFile(new SharedTextureCache(cs, 4),
    Array("--target-dir", out))
  // G6.6q.3 standalone shared read-only L0 cache over a tagged L1T-style
  // downstream port (four requester ports, default 2 KiB 2-way / 2 MSHR).
  val cl0 = SimConfig().copy(sharedL1t = true, sharedL0t = true,
    sharedL0tBytes = 2 * 1024, sharedL0tWays = 2, sharedL0tMshrEntries = 2)
  println(s"[aurora] elaborating SharedL0TextureCache (4 requester ports) -> $out " +
    s"(bytes=${cl0.sharedL0tBytes}, ways=${cl0.sharedL0tWays}, " +
    s"mshrs=${cl0.sharedL0tMshrEntries})")
  ChiselStage.emitSystemVerilogFile(new SharedL0TextureCache(cl0, 4),
    Array("--target-dir", out))
  // G6.6s standalone multi-slice texture requester unit bench (four slices
  // sharing one sampler/cache, private per-CU 4 KiB cache geometry).
  val csl = SimConfig().copy(tmuSlices = 4, warpsPerCU = 4, sharedL1t = false)
  println(s"[aurora] elaborating TmuSliceUnit (${csl.tmuSlices} slices) -> $out")
  ChiselStage.emitSystemVerilogFile(new TmuSliceUnit(csl),
    Array("--target-dir", out))
}
