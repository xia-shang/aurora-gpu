package aurora

import circt.stage.ChiselStage

/** Elaboration entry point for the standalone MMU.
  *
  * Usage from the `hw` directory (or through scripts/sbt.sh, which changes
  * into `hw`):
  * {{{
  *   scripts/sbt.sh hw "runMain aurora.MMUGen build/rtl-mmu"
  * }}}
  *
  * The emitted `MMU.sv` is driven by `tests/mmu/tb_mmu.cpp`; see
  * `tests/mmu/run_mmu.py`.
  */
object MMUGen extends App {
  val out = args.headOption.getOrElse("build/rtl-mmu")
  println(s"[aurora] elaborating MMU -> $out")
  ChiselStage.emitSystemVerilogFile(new MMU(AuroraConfig.default), Array("--target-dir", out))
}
