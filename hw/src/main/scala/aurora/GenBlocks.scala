package aurora

import chisel3.RawModule
import circt.stage.ChiselStage

/** Elaborate one block at a time for the block-elaboration flow.
  *
  * This is the other half of the flow described in
  * docs/20-block-elaboration.md: [[Generator]] emits an `AuroraTop.sv` whose
  * `L2`, `GpuMcu`, `CP`, `ROP` and `CU` instances are blackbox references, and
  * this app emits the real module bodies into `{out}/{L2,GpuMcu,CP,ROP,CU}.sv`.
  * Simulation and synthesis consume all of them (plus
  * `thirdparty/picorv32/picorv32.v` for the MCU firmware processor).
  *
  * Every block is elaborated with [[SimConfig]], the same configuration the
  * top uses, so the port widths of the block SV match the blackbox instance.
  *
  * Usage:
  *   runMain aurora.GenBlocks [outDir] [all|l2|mcu|cp|rop|cu[,..]]
  *
  * `l2`, `mcu`, `cp`, `rop` and `cu` regenerate a single block, which is the
  * incremental path: a changed CP only needs `GenBlocks <dir> cp`, not a
  * re-elaboration of the whole GPU.
  *
  * Module names: `L2`, `GpuMcu` and `ROP` already carry the block name. `CP`
  * and `CU` do not (the Chisel classes are `CommandProcessor` and
  * `ComputeUnit`), so [[CPBlock]]/[[CUBlock]] only override `desiredName`,
  * which keeps `CP.sv`/`CU.sv` named after their module like the other blocks
  * while leaving the monolithic build and `CommandProcessorGen` untouched.
  */
object GenBlocks extends App {
  val positional = args.filterNot(_.startsWith("--"))
  val out = positional.headOption.getOrElse("build/rtl-blocks")
  val which = positional.drop(1).headOption.getOrElse("all")
  val config = SimConfig()
  val known = Seq("l2", "mcu", "cp", "rop", "cu")
  val requested =
    if (which == "all") known
    else which.split(",").map(_.trim).filter(_.nonEmpty).toSeq
  val unknown = requested.filterNot(known.contains)
  if (unknown.nonEmpty || requested.isEmpty) {
    sys.error(s"GenBlocks: unknown block '${unknown.mkString(",")}' " +
      s"(expected all or a comma list of ${known.mkString("/")})")
  }
  println(s"[aurora] elaborating blocks (${requested.mkString(",")}) -> $out")
  println(s"[aurora] block config: numCU=${config.numCU} " +
    s"clusterCUs=${config.clusterCUs} clusters=${config.numClusters} " +
    s"warpsPerCU=${config.warpsPerCU} schedulers=${config.schedulers} " +
    s"lsuSlots=${config.lsuSlots} " +
    s"useL2=${config.useL2} " +
    s"l2Ways=${config.l2Ways} l2Mshr=${config.l2MshrEntries} " +
    s"l2Slices=${config.l2Slices} l1Line=${config.l1LineBytes} " +
    s"l2Line=${config.l2LineBytes} " +
    s"l2CompBacking=${config.l2CompBacking} " +
    s"l2Sideband=${config.l2PolicySideband} " +
    s"useMMA=${config.useMMA} useMmu=${config.useMmu} " +
    s"sharedL1t=${config.sharedL1t} sharedL0t=${config.sharedL0t} " +
    s"sharedL0i=${config.sharedL0i} tmuSlices=${config.tmuSlices} " +
    s"addrBits=${config.addrBits} dataBits=${config.dataBits} " +
    s"cpContexts=${config.cpContexts}")

  /** Elaborate one block to `$out/$name.sv`, printing its wall time.
    *
    * The time covers JVM-side Chisel/FIRRTL work plus the firtool run; with
    * `CHISEL_FIRTOOL_PATH` pointing at a timing wrapper (docs/20 §4.2) the
    * firtool-only split is available separately.
    */
  def emit(name: String)(body: => RawModule): Unit = {
    val t0 = System.nanoTime()
    ChiselStage.emitSystemVerilogFile(body, Array("--target-dir", out))
    val ms = (System.nanoTime() - t0) / 1000000
    println(s"[aurora] $name -> $out/$name.sv ($ms ms)")
  }

  for (name <- requested) name match {
    case "l2"  =>
      if (config.l2Slices > 1) emit("L2")(new L2Sliced(config))
      else emit("L2")(new L2(config))
    case "mcu" => emit("GpuMcu")(new GpuMcu(config))
    case "cp"  => emit("CP")(new CPBlock(config))
    case "rop" => emit("ROP")(new ROP(config))
    case "cu" =>
      if (config.useMmu) {
        println("[aurora] WARNING: CU blocks contain MMU instances; the " +
          "GpuMcu block contains another one. useMmu=true needs MMU emitted " +
          "once (docs/20-block-elaboration.md §7).")
      }
      emit("CU")(new CUBlock(config))
  }
}

/** [[CommandProcessor]] under the block-flow module name `CP`. */
class CPBlock(c: AuroraConfig) extends CommandProcessor(c) {
  override def desiredName = "CP"
}

/** [[ComputeUnit]] under the block-flow module name `CU`. */
class CUBlock(c: AuroraConfig) extends ComputeUnit(c) {
  override def desiredName = "CU"
}
