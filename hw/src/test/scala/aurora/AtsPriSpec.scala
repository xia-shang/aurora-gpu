package aurora

import munit.FunSuite

/** G4.4.4c opt-in ATS/PRI service configuration guards. */
class AtsPriSpec extends FunSuite {
  test("default configuration keeps atsPri disabled") {
    val c = AuroraConfig.default
    assertEquals(c.atsPri, false)
    assertEquals(c.sharedMmu, false)
    assertEquals(c.tlbInvalidation, false)
  }

  test("atsPri requires the shared MMU and invalidation hierarchy") {
    val c = AuroraConfig(useMmu = true, sharedMmu = true,
      tlbInvalidation = true, atsPri = true)
    assertEquals(c.atsPri, true)
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, atsPri = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, tlbInvalidation = true, atsPri = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, textureMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, cohIo = true)
    }
    // Separate-profile conflicts now reject at configuration time as well as
    // in scripts/build_sim.sh (no silent partial profile combinations).
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, l1LineBytes = 128)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, l2LineBytes = 128)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, l2PolicySideband = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, rfBanks = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, schedulers = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, tmuSlices = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true,
        tlbInvalidation = true, atsPri = true, ropWide = true)
    }
  }
}
