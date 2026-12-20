package aurora

import circt.stage.ChiselStage

/** Elaborate the shared L2 on its own for the G4.2 unit testbench.
  *
  * A small 16 KiB / 4-way / 4-MSHR configuration keeps the generated
  * SystemVerilog and the Verilator build light; the geometry policy is the
  * same code the integrated `AuroraTop` uses. Run from `tests/l2/run.sh`.
  */
object L2Gen extends App {
  val out = args.headOption.getOrElse("build/rtl-l2")
  // `AURORA_L2_SLICES=2|4|8|16` elaborates the hashed sliced wrapper instead
  // of the monolithic core, so tests/l2/run.sh can exercise the same bench
  // against every geometry. The default 1 preserves the checked-in bench.
  val slices = sys.env.get("AURORA_L2_SLICES").map(_.toInt).getOrElse(1)
  val pipe = sys.env.get("AURORA_L2_PIPE")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val sectorFill = sys.env.get("AURORA_SECTOR_FILL")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val pipeDepth = sys.env.get("AURORA_L2_PIPE_DEPTH").map(_.toInt).getOrElse(4)
  val banked = sys.env.get("AURORA_L2_BANKED")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val qos = sys.env.get("AURORA_L2_QOS")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val line = sys.env.get("AURORA_L2_LINE").map(_.toInt).getOrElse(64)
  val sideband = sys.env.get("AURORA_L2_SIDEBAND")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val c = AuroraConfig.default.copy(
    numCU = 1, clusterCUs = 1,
    warpsPerCU = 2,
    l2Bytes = 16 * 1024,
    l2Ways = 4,
    l2MshrEntries = 4,
    l2Slices = slices,
    l2LineBytes = line,
    l2PolicySideband = sideband,
    l2Pipe = pipe,
    l2PipeDepth = pipeDepth,
    l2Banked = banked,
    l2Qos = qos,
    sectorFill = sectorFill)
  println(s"[aurora] elaborating L2 -> $out (${c.l2Bytes} B, " +
    s"${c.l2Ways}-way, ${c.l2MshrEntries} MSHRs, ${c.l2Slices} slice(s), " +
    s"line=${c.l2LineBytes} B sideband=${c.l2PolicySideband}, " +
    s"pipe=${c.l2Pipe} depth=${if (c.l2Pipe) c.l2PipeDepth else 1}, " +
    s"banked=${c.l2Banked}, qos=${c.l2Qos})")
  ChiselStage.emitSystemVerilogFile(
    if (slices == 1) new L2(c) else new L2Sliced(c),
    Array("--target-dir", out))
}
