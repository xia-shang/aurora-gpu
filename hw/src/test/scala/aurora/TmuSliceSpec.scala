package aurora

import munit.FunSuite

/** G6.6s bounded multi-slice texture requester configuration contract. */
class TmuSliceSpec extends FunSuite {

  test("default configuration keeps one TMU slice per CU") {
    val c = AuroraConfig.default
    assertEquals(c.tmuSlices, 1)
    assertEquals(c.warpsPerCU, 4)
  }

  test("bounded multi-slice configurations accept 2 or 4 slices with default warps") {
    val two = AuroraConfig(warpsPerCU = 2, tmuSlices = 2)
    assertEquals(two.tmuSlices, 2)
    val four = AuroraConfig(warpsPerCU = 2, tmuSlices = 4)
    assertEquals(four.tmuSlices, 4)
    val fourW = AuroraConfig(warpsPerCU = 4, tmuSlices = 4)
    assertEquals(fourW.tmuSlices, 4)
  }

  test("negative configurations are rejected loudly") {
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 3)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 8)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 0)
    }
    val ok2 = AuroraConfig(tmuSlices = 2, warpsPerCU = 2)
    assertEquals(ok2.tmuSlices, 2)
    val ok4 = AuroraConfig(tmuSlices = 4, warpsPerCU = 4, sharedL1t = true)
    assertEquals(ok4.tmuSlices, 4)
    assertEquals(ok4.sharedL1t, true)
    val ok4p = AuroraConfig(tmuSlices = 4, warpsPerCU = 2, sharedL1t = false)
    assertEquals(ok4p.tmuSlices, 4)
  }
}
