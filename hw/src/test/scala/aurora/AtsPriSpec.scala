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
  }
}
