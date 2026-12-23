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
  // G6.9g/rptmux standalone physical 4-TMU/SM sampler replication bench.
  val cphy = SimConfig().copy(tmuSlices = 4, warpsPerCU = 4,
    physicalTmus = 4, sharedL1t = false, sharedL0t = false)
  println(s"[aurora] elaborating TmuPhysicalUnit (4 physical TMUs) -> $out")
  ChiselStage.emitSystemVerilogFile(new TmuPhysicalUnit(cphy),
    Array("--target-dir", out))
  // G6.9g/rptmux scale-out shared hierarchy benches: 8 tagged requesters on
  // each shared cache (wide 2-CU equivalent), keeping default 4-port benches
  // and the default top profile unchanged.
  val cs8 = SimConfig().copy(sharedL1t = true, sharedL1tBytes = 16 * 1024,
    sharedL1tWays = 2, sharedL1tMshrEntries = 4)
  ChiselStage.emitSystemVerilogFile(new SharedTextureCache8(cs8),
    Array("--target-dir", out))
  val cl08 = SimConfig().copy(sharedL1t = true, sharedL0t = true,
    sharedL0tBytes = 2 * 1024, sharedL0tWays = 2, sharedL0tMshrEntries = 2)
  ChiselStage.emitSystemVerilogFile(new SharedL0TextureCache8(cl08),
    Array("--target-dir", out))
  val cl0i8 = SimConfig().copy(sharedL0i = true, sharedL0iBytes = 2 * 1024,
    sharedL0iWays = 2, sharedL0iMshrEntries = 2)
  ChiselStage.emitSystemVerilogFile(new SharedL0InstructionCache8(cl0i8),
    Array("--target-dir", out))
  // G6.6q.4 closure: 16-requester scale-out wrappers (bounded maximum port
  // count) for elaboration/config evidence; default 4-port and 8-port
  // benches keep their exact module names/contracts.
  println(s"[aurora] elaborating 16-requester shared cache wrappers -> $out")
  ChiselStage.emitSystemVerilogFile(new SharedTextureCache16(cs8),
    Array("--target-dir", out))
  ChiselStage.emitSystemVerilogFile(new SharedL0TextureCache16(cl08),
    Array("--target-dir", out))
  ChiselStage.emitSystemVerilogFile(new SharedL0InstructionCache16(cl0i8),
    Array("--target-dir", out))
}

/** 8-port scale-out wrappers with distinct SV module names so the default
  * 4-port standalone benches keep their exact module contract. */
class SharedTextureCache8(c: AuroraConfig)
    extends SharedTextureCache(c, 8) {
  override def desiredName = "SharedTextureCache8"
}
class SharedL0TextureCache8(c: AuroraConfig)
    extends SharedL0TextureCache(c, 8) {
  override def desiredName = "SharedL0TextureCache8"
}
class SharedL0InstructionCache8(c: AuroraConfig)
    extends SharedL0InstructionCache(c, 8) {
  override def desiredName = "SharedL0InstructionCache8"
}

/** 16-port scale-out wrappers (maximum bounded shared-cache requester ports). */
class SharedTextureCache16(c: AuroraConfig)
    extends SharedTextureCache(c, 16) {
  override def desiredName = "SharedTextureCache16"
}
class SharedL0TextureCache16(c: AuroraConfig)
    extends SharedL0TextureCache(c, 16) {
  override def desiredName = "SharedL0TextureCache16"
}
class SharedL0InstructionCache16(c: AuroraConfig)
    extends SharedL0InstructionCache(c, 16) {
  override def desiredName = "SharedL0InstructionCache16"
}
