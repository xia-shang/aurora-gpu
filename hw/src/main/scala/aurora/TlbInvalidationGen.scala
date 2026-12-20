package aurora

import circt.stage.ChiselStage

/** Elaborate the standalone bounded device-TLB invalidation protocol unit for
  * the directed Verilator bench in `tests/tlb_inv/`. */
object TlbInvalidationGen extends App {
  val out = args.headOption.getOrElse("build/rtl-tlb-inv-unit")
  println(s"[aurora] elaborating TlbInvalidation -> $out")
  val c = AuroraConfig.default.copy(tlbInvalidation = true, useMmu = true)
  ChiselStage.emitSystemVerilogFile(new TlbInvalidation(c),
    Array("--target-dir", out))
}
