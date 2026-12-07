package aurora

import circt.stage.ChiselStage

/** Elaborate the block-level pilot blocks (`L2`, `GpuMcu`) on their own.
  *
  * This is the other half of the block-elaboration flow described in
  * docs/20-block-elaboration.md: [[Generator]] emits an `AuroraTop.sv` whose
  * `L2`/`GpuMcu` instances are blackbox references, and this app emits the
  * real module bodies into `{out}/{L2,GpuMcu}.sv`. Simulation and synthesis
  * consume all three files (plus `thirdparty/picorv32/picorv32.v` for the MCU
  * firmware processor).
  *
  * The blocks are elaborated with [[SimConfig]], the same configuration the
  * top uses, so the port widths of the block SV match the blackbox instance.
  *
  * Usage:
  *   runMain aurora.GenBlocks [outDir] [all|l2|mcu]
  *
  * `l2`/`mcu` regenerate a single block, which is the incremental path: a
  * changed L2 only needs `GenBlocks <dir> l2` plus the cheap blackbox top,
  * not a re-elaboration of the whole GPU.
  */
object GenBlocks extends App {
  val positional = args.filterNot(_.startsWith("--"))
  val out = positional.headOption.getOrElse("build/rtl-blocks")
  val which = positional.drop(1).headOption.getOrElse("all")
  val config = SimConfig()
  println(s"[aurora] elaborating blocks ($which) -> $out")
  println(s"[aurora] block config: numCU=${config.numCU} " +
    s"warpsPerCU=${config.warpsPerCU} useL2=${config.useL2} " +
    s"l2Ways=${config.l2Ways} l2Mshr=${config.l2MshrEntries} " +
    s"addrBits=${config.addrBits} dataBits=${config.dataBits}")

  val emitL2 = which == "all" || which == "l2"
  val emitMcu = which == "all" || which == "mcu"
  if (!emitL2 && !emitMcu) {
    sys.error(s"GenBlocks: unknown block '$which' (expected all, l2 or mcu)")
  }
  if (emitL2) {
    val t0 = System.nanoTime()
    ChiselStage.emitSystemVerilogFile(new L2(config), Array("--target-dir", out))
    val ms = (System.nanoTime() - t0) / 1000000
    println(s"[aurora] L2 -> $out/L2.sv (${ms} ms)")
  }
  if (emitMcu) {
    val t0 = System.nanoTime()
    ChiselStage.emitSystemVerilogFile(new GpuMcu(config), Array("--target-dir", out))
    val ms = (System.nanoTime() - t0) / 1000000
    println(s"[aurora] GpuMcu -> $out/GpuMcu.sv (${ms} ms)")
  }
}
