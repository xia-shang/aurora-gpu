package aurora

import munit.FunSuite

/** G6.6q.4a bounded shared read-only L0 instruction-line cache config contract. */
class SharedL0ISpec extends FunSuite {

  test("default configuration keeps the shared L0I cache out of the hierarchy") {
    val c = AuroraConfig.default
    assertEquals(c.sharedL0i, false)
    assertEquals(c.sharedL0iHier, false)
    assertEquals(c.sharedL0iBytes, 2 * 1024)
    assertEquals(c.sharedL0iWays, 2)
    assertEquals(c.sharedL0iMshrEntries, 2)
    assertEquals(c.sharedL0t, false)
    assertEquals(c.sharedL1t, false)
  }

  test("shared L0I hierarchy is opt-in, requires sharedL0i and valid private L1I") {
    val c = AuroraConfig(sharedL0i = true, sharedL0iHier = true)
    assertEquals(c.sharedL0i, true)
    assertEquals(c.sharedL0iHier, true)
    val twoCu = AuroraConfig(numCU = 2, clusterCUs = 2,
      sharedL0i = true, sharedL0iHier = true,
      sharedL0iBytes = 4096, sharedL0iWays = 4,
      sharedL0iMshrEntries = 4, l1iBytes = 64 * 2 * 8,
      l1iMshrEntries = 2)
    assertEquals(twoCu.sharedL0iHier, true)
    assertEquals(twoCu.l1iBytes, 64 * 2 * 8)
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = false, sharedL0iHier = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iHier = true, l1iWays = 1)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iHier = true, l1iWays = 4)
    }
    intercept[IllegalArgumentException] {
      // 64 B x 2 ways x 1 set: private L1I set count must be >= 2.
      AuroraConfig(sharedL0i = true, sharedL0iHier = true, l1iBytes = 128)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iHier = true, useMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iHier = true, sharedL1t = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iHier = true, l2Pipe = true)
    }
  }

  test("bounded L0I geometry accepts 1/2/4 ways, 2..8 MSHRs and valid byte counts") {
    for (ways <- Seq(1, 2, 4)) {
      for (mshrs <- Seq(2, 4, 8)) {
        val bytes = 64 * ways * 8
        val c = AuroraConfig(sharedL0i = true, sharedL0iBytes = bytes,
          sharedL0iWays = ways, sharedL0iMshrEntries = mshrs)
        assertEquals(c.sharedL0i, true)
        assertEquals(c.sharedL0iBytes, bytes)
        assertEquals(c.sharedL0iWays, ways)
        assertEquals(c.sharedL0iMshrEntries, mshrs)
      }
    }
    val twoCu = AuroraConfig(numCU = 2, clusterCUs = 2, sharedL0i = true,
      sharedL0iBytes = 4096, sharedL0iWays = 4, sharedL0iMshrEntries = 4)
    assertEquals(twoCu.sharedL0i, true)
    assertEquals(twoCu.numCU, 2)
  }

  test("sharedHier combines the shared L0/L1T and L0I hierarchies") {
    val c = AuroraConfig(numCU = 2, clusterCUs = 2, sharedL1t = true,
      sharedL0t = true, sharedL0i = true, sharedHier = true,
      tmuSlices = 4, warpsPerCU = 2)
    assertEquals(c.sharedHier, true)
    assertEquals(c.sharedL1t, true)
    assertEquals(c.sharedL0t, true)
    assertEquals(c.sharedL0i, true)
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0t = true, sharedL0i = true,
        sharedHier = true, sharedL0iBytes = 100)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0i = true, sharedHier = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0t = true, sharedHier = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL1t = true, sharedL0t = true, sharedL0i = true,
        sharedHier = true, sharedL0iHier = true)
    }
  }

  test("negative L0I configurations and unsupported combinations are rejected loudly") {
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iWays = 3)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iMshrEntries = 1)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iMshrEntries = 9)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iBytes = 100)
    }
    intercept[IllegalArgumentException] {
      // 64 B x 2 ways x 3 sets = 384 B: non-power-of-two set count.
      AuroraConfig(sharedL0i = true, sharedL0iBytes = 384)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL0iBytes = 0)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, useMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedMmu = true, useMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL1t = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sharedL1t = true, sharedL0t = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, rfBanks = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, scalarExport = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, ropWide = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, tlbInvalidation = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, l2Pipe = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, memCtl = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, l2LineBytes = 128)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, l2Slices = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, sectorFill = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(sharedL0i = true, tmuSlices = 4)
    }
  }
}
