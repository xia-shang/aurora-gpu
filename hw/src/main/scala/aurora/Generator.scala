package aurora

import chisel3._
import circt.stage.ChiselStage

object Generator extends App {
  val out = args.headOption.getOrElse("build/rtl")
  println(s"[aurora] elaborating AuroraTop -> $out")
  // The Verilator system model is one CU. It is MMA-free by default so the
  // default C++ build stays inside the host memory budget.
  //
  // `AURORA_MMA_SIM=1` opts into the MMA-enabled system model. The MMAUnit's
  // datapath is wide, so this model is meant to be built serially (see
  // scripts/build_sim.sh and docs/mma.md section 8). The G3 warp scheduler
  // requires at least two warps, so one CU x two warps is the smallest
  // MMA-enabled system model; the kernels still use a single warp.
  // The synthesizable default is 2 CUs x 4 warps.
  //
  // `AURORA_WARPS` and `AURORA_GTO` exist only for directed G3 experiments
  // (e.g. a 4-warp elaboration or an age-based scheduler build); the default
  // stays the checked-in one-CU/two-warp configuration used by every test.
  val simMma = sys.env.get("AURORA_MMA_SIM")
    .exists(v => v == "1" || v == "true" || v == "TRUE")
  val simWarps = sys.env.get("AURORA_WARPS").map(_.toInt).getOrElse(2)
  val simGto = sys.env.get("AURORA_GTO").exists(v => v == "1" || v == "true")
  // G4: build with the shared L2 instantiated (default) or with the pre-G4
  // bypass path, for area/behaviour comparison. The Verilator model also has a
  // runtime bypass (`--l2 0`), so this is only needed for an RTL A/B build.
  val simL2 = sys.env.get("AURORA_L2").forall(v => v == "1" || v == "true")
  // G4.2 associativity A/B: `AURORA_L2_WAYS=1` elaborates the direct-mapped
  // geometry, 2/4 select the set-associative build (default 4).
  val simL2Ways = sys.env.get("AURORA_L2_WAYS").map(_.toInt).getOrElse(4)
  val simConfig = AuroraConfig.default.copy(
    numCU = 1, warpsPerCU = simWarps, useMMA = simMma, gto = simGto,
    useL2 = simL2, l2Ways = simL2Ways)
  println(s"[aurora] config: numCU=${simConfig.numCU} warpsPerCU=${simConfig.warpsPerCU} " +
    s"gto=${simConfig.gto} backgroundMemory=${simConfig.backgroundMemory} " +
    s"smemBanks=${simConfig.smemBanks} useL2=${simConfig.useL2} " +
    s"l2Ways=${simConfig.l2Ways} l2Mshr=${simConfig.l2MshrEntries} " +
    s"useMMA=${simConfig.useMMA}")
  ChiselStage.emitSystemVerilogFile(new AuroraTop(simConfig), Array("--target-dir", out))
}
