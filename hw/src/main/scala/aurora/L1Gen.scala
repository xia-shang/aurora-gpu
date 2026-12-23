package aurora

import circt.stage.ChiselStage

/** Elaborate the L1D v2 on its own for the G3.5 unit testbench.
  *
  * The integrated CU keeps the 32 KiB / 2-way / 4-MSHR default; this bench
  * uses the same geometry so the per-sector/MSHR paths and counters are the
  * ones the system sees. Run from `tests/l1/run.sh`.
  */
object L1Gen extends App {
  val out = args.headOption.getOrElse("build/rtl-l1")
  val pipe = sys.env.get("AURORA_L2_PIPE")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val sectorFill = sys.env.get("AURORA_SECTOR_FILL")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val l1Line = sys.env.get("AURORA_L1_LINE").map(_.toInt).getOrElse(64)
  val l1Wb = sys.env.get("AURORA_L1_WB")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val c = AuroraConfig.default.copy(
    numCU = 1, clusterCUs = 1,
    warpsPerCU = 2,
    l1Bytes = 32 * 1024,
    l1Ways = 2,
    l1MshrEntries = 4,
    l1LineBytes = l1Line,
    l1WriteBack = l1Wb,
    l2Pipe = pipe, sectorFill = sectorFill)
  println(s"[aurora] elaborating L1D -> $out (${c.l1Bytes} B, " +
    s"${c.l1Ways}-way, ${c.l1MshrEntries} MSHRs, line=${c.l1LineBytes} B, " +
    s"sectorFill=${c.sectorFill})")
  ChiselStage.emitSystemVerilogFile(
    new L1D(c),
    Array("--target-dir", out))
}
