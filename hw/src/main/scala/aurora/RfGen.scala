package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone banked RF/operand-collector policy unit for the
  * G3.2/G3.1b directed Verilator bench (tests/rf/rf_tb.cpp). Defaults match
  * the opt-in simulation profile (2 banks, 2 collector entries, 32 GPRs/lane);
  * override with AURORA_RF_BANKS / AURORA_OP_COLLECTOR_ENTRIES. */
object RfGen extends App {
  val out = args.headOption.getOrElse("build/rtl-rf")
  val banks = sys.env.get("AURORA_RF_BANKS").map(_.toInt).getOrElse(2)
  val entries = sys.env.get("AURORA_OP_COLLECTOR_ENTRIES")
    .map(_.toInt).getOrElse(2)
  val gprs = sys.env.get("AURORA_RF_GPRS").map(_.toInt).getOrElse(32)
  val lanes = if (sys.env.get("AURORA_RF_WAVE64")
      .exists(v => v == "1" || v == "true" || v == "TRUE")) 64 else 32
  val c = AuroraConfig.default.copy(rfBanks = banks,
    operandCollectorEntries = entries, gprs = gprs, lanes = lanes,
    rfWave64 = lanes == 64)
  println(s"[aurora] elaborating RfCollectorUnit -> $out (banks=${c.rfBanks}, " +
    s"entries=${c.operandCollectorEntries}, gprs=${c.gprs}, lanes=${c.lanes})")
  ChiselStage.emitSystemVerilogFile(
    new RfCollectorUnit(c.rfBanks, c.operandCollectorEntries,
      lanes = c.lanes, gprs = c.gprs),
    Array("--target-dir", out))
}

/** Elaborate the A3.4b standalone 64-GPR x 64-lane wave64 RF/collector policy
  * unit for tests/rf/rf_wave_tb.cpp. */
object RfWaveGen extends App {
  val out = args.headOption.getOrElse("build/rtl-rf-wave")
  val banks = sys.env.get("AURORA_RF_BANKS").map(_.toInt).getOrElse(2)
  val entries = sys.env.get("AURORA_OP_COLLECTOR_ENTRIES")
    .map(_.toInt).getOrElse(2)
  val gprs = sys.env.get("AURORA_RF_GPRS").map(_.toInt).getOrElse(64)
  require(gprs == 64 || gprs == 128,
    "RfWaveCollectorUnit requires AURORA_RF_GPRS=64 or 128")
  println(s"[aurora] elaborating RfWaveCollectorUnit -> $out (banks=$banks, " +
    s"entries=$entries, gprs=$gprs, lanes=64)")
  ChiselStage.emitSystemVerilogFile(
    new RfWaveCollectorUnit(banks, entries, gprs = gprs, lanes = 64),
    Array("--target-dir", out))
}
