package aurora

import chisel3._
import chisel3.util._

/** Placeholder top level used to validate the toolchain. Replaced by the real SoC. */
class AuroraTop(c: AuroraConfig = AuroraConfig.default) extends Module {
  val io = IO(new Bundle {
    val led = Output(UInt(8.W))
  })
  val counter = RegInit(0.U(32.W))
  counter := counter + 1.U
  io.led := counter(31, 24)
}
