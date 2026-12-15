package aurora

import circt.stage.ChiselStage

/** Elaboration entry point for the RV32I + Aurora SoC.
  *
  * Usage from the `hw` directory (or through scripts/sbt.sh):
  * {{{
  *   runMain aurora.SoCGen build/rtl-soc
  * }}}
  */
object SoCGen extends App {
  val out = args.headOption.getOrElse("build/rtl-soc")
  println(s"[aurora] elaborating AuroraSoC -> $out")
  // The SoC bring-up build uses one small CU to keep the Verilator model
  // manageable; the standalone GPU keeps the default 2x4 topology. The MMU is
  // instantiated here so the SoC MMU firmware mode can exercise Sv39
  // translation end to end; translation stays off (MMU_ENABLE=0) for the
  // legacy vecadd/triangle/ring modes, which therefore see PA = VA[39:0].
  val socConfig = AuroraConfig.default.copy(
    numCU = 1, clusterCUs = 1, warpsPerCU = 2, useMMA = false, useMmu = true)
  ChiselStage.emitSystemVerilogFile(new AuroraSoC(socConfig), Array("--target-dir", out))
}
