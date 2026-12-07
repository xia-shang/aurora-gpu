package aurora

import circt.stage.ChiselStage

/** Elaboration entry point for the standalone device IOMMU.
  *
  * Usage from the repository root:
  * {{{
  *   scripts/sbt.sh hw "runMain aurora.DeviceIommuGen build/rtl-iommu"
  * }}}
  *
  * The emitted `DeviceIommu.sv` is driven by `tests/iommu/tb_iommu.cpp`; see
  * `tests/iommu/run_iommu.py` and `docs/mmu-integration.md` §7.
  */
object DeviceIommuGen extends App {
  val out = args.headOption.getOrElse("build/rtl-iommu")
  println(s"[aurora] elaborating DeviceIommu -> $out")
  ChiselStage.emitSystemVerilogFile(
    new DeviceIommu(AuroraConfig.default), Array("--target-dir", out))
}
