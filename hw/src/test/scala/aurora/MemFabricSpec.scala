package aurora

import munit.FunSuite

/** S5.x coarse memfabric opt-in profile configuration guards. */
class MemFabricSpec extends FunSuite {
  private def validMemFabric = AuroraConfig.default.copy(
    numCU = 1, clusterCUs = 1, warpsPerCU = 2, lsuSlots = 2,
    l1LineBytes = 128, l2LineBytes = 64,
    memCtl = true, memCtlMulti = true, cohIo = true, cohFabric = true,
    shaderCachePolicy = true, l1WriteBack = true,
    l2PolicySideband = true, l2CompBacking = true, l2CompGeneral = true,
    memFabric = true)

  test("default configuration keeps all S5.x flags off and contracts exact") {
    val c = AuroraConfig.default
    assertEquals(c.memCtlMulti, false)
    assertEquals(c.cohFabric, false)
    assertEquals(c.shaderCachePolicy, false)
    assertEquals(c.l1WriteBack, false)
    assertEquals(c.l2CompGeneral, false)
    assertEquals(c.memFabric, false)
    assertEquals(c.l1LineBytes, 64)
    assertEquals(c.l2LineBytes, 64)
  }

  test("memFabric requires the combined slice set and geometry") {
    val ok = validMemFabric
    assertEquals(ok.memFabric, true)
    val missing = Seq(
      "memCtl" -> (() => validMemFabric.copy(memCtl = false, memCtlMulti = false)),
      "memCtlMulti" -> (() => validMemFabric.copy(memCtlMulti = false)),
      "cohIo" -> (() => validMemFabric.copy(cohIo = false, cohFabric = false)),
      "cohFabric" -> (() => validMemFabric.copy(cohFabric = false)),
      "shaderCachePolicy" -> (() => validMemFabric.copy(shaderCachePolicy = false)),
      "l1WriteBack" -> (() => validMemFabric.copy(l1WriteBack = false)),
      "l2PolicySideband" -> (() => validMemFabric.copy(l2PolicySideband = false)),
      "l2CompBacking" -> (() => validMemFabric.copy(l2CompBacking = false, l2CompGeneral = false)),
      "l2CompGeneral" -> (() => validMemFabric.copy(l2CompGeneral = false)),
      "l1LineBytes" -> (() => validMemFabric.copy(l1LineBytes = 64)),
      "l2LineBytes" -> (() => validMemFabric.copy(l2LineBytes = 128)),
      "warps" -> (() => validMemFabric.copy(warpsPerCU = 4)),
      "lsuSlots" -> (() => validMemFabric.copy(lsuSlots = 1)),
      "useMmu" -> (() => validMemFabric.copy(useMmu = true)),
      "sharedL1t" -> (() => validMemFabric.copy(sharedL1t = true)),
      "l2Pipe" -> (() => validMemFabric.copy(l2Pipe = true)),
      "uniformScheduler" -> (() => validMemFabric.copy(
        uniformScheduler = true, uregs = 64)))
    for ((name, bad) <- missing) {
      val err = intercept[IllegalArgumentException] { bad() }
      assert(err.getMessage.nonEmpty, s"missing loud diagnostic for $name")
    }
  }

  test("individual S5.x opt-in flags require their base slice") {
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(memCtl = false, memCtlMulti = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(cohIo = false, cohFabric = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(l2PolicySideband = false,
        shaderCachePolicy = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(l2CompBacking = false,
        l2CompGeneral = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(l1WriteBack = true, useL2 = false)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(l1LineBytes = 128, useL2 = false)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig.default.copy(memCtl = true, l1LineBytes = 128)
    }
    val ok = AuroraConfig.default.copy(
      cohIo = true, cohFabric = true, l2PolicySideband = true,
      shaderCachePolicy = true, l2CompBacking = true, l2CompGeneral = true,
      l1WriteBack = true)
    assertEquals(ok.cohFabric, true)
  }
}
