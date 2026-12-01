package aurora

import circt.stage.ChiselStage

/** Elaboration entry point for the standalone shared-memory unit testbench.
  *
  * The emitted `SharedMem.sv` is driven by `tests/atomics/tb_smem.cpp`;
  * see `tests/atomics/run_smem.py`.
  */
object SmemGen extends App {
  val out = args.headOption.getOrElse("build/rtl-smem")
  println(s"[aurora] elaborating SharedMem -> $out")
  ChiselStage.emitSystemVerilogFile(new SharedMem(AuroraConfig.default),
    Array("--target-dir", out))
}
