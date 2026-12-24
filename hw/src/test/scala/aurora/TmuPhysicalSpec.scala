package aurora

import munit.FunSuite

/** G6.9g/rptmux physical 4-TMU/SM sampler replication config contract. */
class TmuPhysicalSpec extends FunSuite {
  test("default keeps physicalTmus=1 and single shared sampler profile") {
    val c = AuroraConfig.default
    assertEquals(c.physicalTmus, 1)
    assertEquals(c.tmuSlices, 1)
    assertEquals(c.sharedL1t, false)
  }

  test("physicalTmus=4 requires four requester slots and supports private or shared caches") {
    val c = AuroraConfig(tmuSlices = 4, warpsPerCU = 4, physicalTmus = 4)
    assertEquals(c.physicalTmus, 4)
    assertEquals(c.tmuSlices, 4)
    assertEquals(c.sharedL1t, false)
    val twoCu = AuroraConfig(numCU = 2, clusterCUs = 2, warpsPerCU = 4,
      tmuSlices = 4, physicalTmus = 4)
    assertEquals(twoCu.physicalTmus, 4)
    assertEquals(twoCu.numCU, 2)
    val sharedL1 = AuroraConfig(tmuSlices = 4, warpsPerCU = 4, physicalTmus = 4,
      sharedL1t = true)
    assertEquals(sharedL1.sharedL1t, true)
    assertEquals(sharedL1.sharedL0t, false)
    val sharedL0 = AuroraConfig(tmuSlices = 4, warpsPerCU = 4, physicalTmus = 4,
      sharedL1t = true, sharedL0t = true)
    assertEquals(sharedL0.sharedL0t, true)
    val sharedHier = AuroraConfig(tmuSlices = 4, warpsPerCU = 4,
      physicalTmus = 4, sharedL1t = true, sharedL0t = true, sharedL0i = true,
      sharedHier = true)
    assertEquals(sharedHier.sharedHier, true)
    val twoCuShared = AuroraConfig(numCU = 2, clusterCUs = 2, warpsPerCU = 4,
      tmuSlices = 4, physicalTmus = 4, sharedL1t = true, sharedL0t = true)
    assertEquals(twoCuShared.numCU * twoCuShared.physicalTmus, 8)
  }

  test("negative physical 4-TMU configurations reject loudly") {
    intercept[IllegalArgumentException] {
      AuroraConfig(physicalTmus = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(physicalTmus = 4)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 2, physicalTmus = 4)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, textureMmu = true,
        useMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, ropWide = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, ropAtom = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, tlbInvalidation = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, cohIo = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, scalarExport = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, rfBanks = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, schedulers = 2,
        warpsPerCU = 4)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, sharedL0t = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, sharedL0i = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(tmuSlices = 4, physicalTmus = 4, sharedL1t = true,
        sharedL0t = true, sharedL0i = true, sharedHier = true,
        sharedL0iHier = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(numCU = 5, clusterCUs = 1, warpsPerCU = 4,
        tmuSlices = 4, physicalTmus = 4, sharedL1t = true)
    }
  }
}
