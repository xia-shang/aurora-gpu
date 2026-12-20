package aurora

import munit.FunSuite

/** G6.6q.3 bounded shared read-only L0 texture-cache configuration contract. */
class SharedL0Spec extends FunSuite {

  test("default configuration keeps the L0 cache out of the hierarchy") {
    val c = AuroraConfig.default
    assertEquals(c.sharedL0t, false)
    assertEquals(c.sharedL1t, false)
    assertEquals(c.sharedL0tBytes, 2 * 1024)
    assertEquals(c.sharedL0tWays, 2)
    assertEquals(c.sharedL0tMshrEntries, 2)
  }

  test("bounded L0 geometry accepts 1/2/4 ways, 2..8 MSHRs and valid byte counts") {
    for (ways <- Seq(1, 2, 4)) {
      for (mshrs <- Seq(2, 4, 8)) {
        val bytes = 64 * ways * 8
        val c = AuroraConfig(sharedL1t = true, sharedL0t = true,
          sharedL0tBytes = bytes, sharedL0tWays = ways,
          sharedL0tMshrEntries = mshrs)
        assertEquals(c.sharedL0t, true)
        assertEquals(c.sharedL1t, true)
        assertEquals(c.sharedL0tBytes, bytes)
        assertEquals(c.sharedL0tWays, ways)
        assertEquals(c.sharedL0tMshrEntries, mshrs)
      }
    }
    val fourSlices = AuroraConfig(sharedL1t = true, sharedL0t = true,
      tmuSlices = 4, warpsPerCU = 2)
    assertEquals(fourSlices.sharedL0t, true)
    assertEquals(fourSlices.tmuSlices, 4)
  }

  test("negative L0 configurations are rejected loudly") {
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0t = true) // requires sharedL1t
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0t = true, sharedL0tWays = 3)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0t = true,
        sharedL0tMshrEntries = 1)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0t = true,
        sharedL0tMshrEntries = 9)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0t = true,
        sharedL0tBytes = 100)
    }
    intercept[IllegalArgumentException] {
      // 64 B x 2 ways x 3 sets = 384 B: non-power-of-two set count.
      AuroraConfig(sharedL1t = true, sharedL0t = true,
        sharedL0tBytes = 384)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0t = true, sharedL0tBytes = 0)
    }
  }
}
