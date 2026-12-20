package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone banked RF/operand-collector policy unit for the
  * G3.2/G3.1b directed Verilator bench (tests/rf/rf_tb.cpp). Defaults match
  * the opt-in simulation profile (2 banks, 2 collector entries); override
  * with AURORA_RF_BANKS / AURORA_OP_COLLECTOR_ENTRIES. */
object RfGen extends App {
  val out = args.headOption.getOrElse("build/rtl-rf")
  val banks = sys.env.get("AURORA_RF_BANKS").map(_.toInt).getOrElse(2)
  val entries = sys.env.get("AURORA_OP_COLLECTOR_ENTRIES")
    .map(_.toInt).getOrElse(2)
  val c = AuroraConfig.default.copy(rfBanks = banks,
    operandCollectorEntries = entries)
  println(s"[aurora] elaborating RfCollectorUnit -> $out (banks=${c.rfBanks}, " +
    s"entries=${c.operandCollectorEntries})")
  ChiselStage.emitSystemVerilogFile(
    new RfCollectorUnit(c.rfBanks, c.operandCollectorEntries),
    Array("--target-dir", out))
}
