package aurora

import circt.stage.ChiselStage

/** Elaborate the L1I v2 on its own for the G3.5 unit testbench.
  *
  * The integrated CU uses the same 32 KiB / 2-way / 4-MSHR defaults; the bench
  * exercises the LRU, MSHR merge/full, hit-under-miss and flush paths directly.
  * Run from `tests/l1i/run.sh`.
  */
object L1IGen extends App {
  val out = args.headOption.getOrElse("build/rtl-l1i")
  val pipe = sys.env.get("AURORA_L2_PIPE")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val c = AuroraConfig.default.copy(
    numCU = 1, clusterCUs = 1,
    warpsPerCU = 2,
    l1iBytes = 32 * 1024,
    l1iWays = 2,
    l1iMshrEntries = 4,
    l2Pipe = pipe)
  println(s"[aurora] elaborating L1I -> $out (${c.l1iBytes} B, " +
    s"${c.l1iWays}-way, ${c.l1iMshrEntries} MSHRs)")
  ChiselStage.emitSystemVerilogFile(
    new L1I(c),
    Array("--target-dir", out))
}
