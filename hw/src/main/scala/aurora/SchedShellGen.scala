package aurora

import circt.stage.ChiselStage

/** Elaborate the A3.4a bounded multi-scheduler warp shell standalone for the
  * directed/randomized Verilator bench (tests/sched/sched_shell_tb.cpp).
  *
  * `AURORA_SCHEDULERS` selects 2 or 4 scheduler contexts (default 2) and
  * `AURORA_GTO=1` selects the greedy-then-oldest priority policy (default
  * round-robin). The standalone bench fixes `warps = 4`, giving two owned
  * warps per scheduler at 2 schedulers and one at 4 schedulers.
  */
object SchedShellGen extends App {
  val out = args.headOption.getOrElse("build/rtl-sched-shell")
  val schedulers = sys.env.get("AURORA_SCHEDULERS").map(_.toInt).getOrElse(2)
  val gto = sys.env.get("AURORA_GTO").exists(v => v == "1" || v == "true")
  val warps = sys.env.get("AURORA_SHELL_WARPS").map(_.toInt).getOrElse(4)
  val policy = if (gto) WarpSchedPolicy.Gto else WarpSchedPolicy.RoundRobin
  val ageBits = sys.env.get("AURORA_SHELL_AGE_BITS").map(_.toInt).getOrElse(16)
  println(s"[aurora] elaborating WarpSchedulerShell -> $out " +
    s"(warps=$warps, schedulers=$schedulers, policy=$policy, ageBits=$ageBits)")
  emit(out, warps, schedulers, policy, ageBits)
  private def emit(out: String, warps: Int, schedulers: Int,
                   policy: WarpSchedPolicy, ageBits: Int): Unit = {
    ChiselStage.emitSystemVerilogFile(
      new WarpSchedulerShell(warps, schedulers, policy, ageBits),
      Array("--target-dir", out))
  }
}
