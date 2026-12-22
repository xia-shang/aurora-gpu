package aurora

import chisel3._
import circt.stage.ChiselStage

/** Elaborate `AuroraTop` to SystemVerilog.
  *
  * By default the top instantiates `L2BlackBox`/`GpuMcuBlackBox`: firtool
  * emits an `AuroraTop.sv` that *references* the `L2` and `GpuMcu` modules but
  * does not contain them. Their bodies come from [[GenBlocks]]
  * (`build/rtl-blocks/{L2,GpuMcu}.sv`), so editing the L2 or MCU source only
  * re-elaborates that block plus this (cheap) top. See
  * docs/20-block-elaboration.md.
  *
  * Usage:
  *   runMain aurora.Generator [outDir] [--monolithic]
  *
  * `--monolithic` elaborates the real L2 and GpuMcu modules inside the top
  * (the pre-block-elaboration behaviour), for A/B measurement, a fallback if a
  * block split is ever suspect, and comparison of the generated port ABI.
  */
object Generator extends App {
  val monolithic = args.contains("--monolithic")
  val positional = args.filterNot(_.startsWith("--"))
  val out = positional.headOption.getOrElse("build/rtl")
  println(s"[aurora] elaborating AuroraTop -> $out" +
    (if (monolithic) " (monolithic)" else " (block blackboxes)"))
  val simConfig = SimConfig()
  println(s"[aurora] config: numCU=${simConfig.numCU} " +
    s"clusterCUs=${simConfig.clusterCUs} clusters=${simConfig.numClusters} " +
    s"warpsPerCU=${simConfig.warpsPerCU} " +
    s"schedulers=${simConfig.schedulers} " +
    s"gto=${simConfig.gto} backgroundMemory=${simConfig.backgroundMemory} " +
    s"lsuSlots=${simConfig.lsuSlots} " +
    s"smemBanks=${simConfig.smemBanks} useL2=${simConfig.useL2} " +
    s"l2Ways=${simConfig.l2Ways} l2Mshr=${simConfig.l2MshrEntries} " +
    s"l1Line=${simConfig.l1LineBytes} " +
    s"l2Line=${simConfig.l2LineBytes} " +
    s"l2CompBacking=${simConfig.l2CompBacking} " +
    s"l2Sideband=${simConfig.l2PolicySideband} " +
    s"useMMA=${simConfig.useMMA} sharedL1t=${simConfig.sharedL1t} " +
    s"sharedMmu=${simConfig.sharedMmu} mcuSharedMmu=${simConfig.mcuSharedMmu} " +
    s"sharedL0t=${simConfig.sharedL0t} sharedL0i=${simConfig.sharedL0i} " +
    s"tmuSlices=${simConfig.tmuSlices}")
  ChiselStage.emitSystemVerilogFile(
    new AuroraTop(simConfig, monolithic = monolithic),
    Array("--target-dir", out))
}
