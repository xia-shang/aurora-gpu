package aurora

import munit.FunSuite

/** G4.4.4d Vaiommu / AtsPriVai configuration and source-contract guards. */
class VaiommuSpec extends FunSuite {
  test("default configuration keeps vaiommu disabled with isolated windows") {
    val c = AuroraConfig.default
    assertEquals(c.vaiommu, false)
    assertEquals(c.atsPri, false)
    assertEquals(HostRegs.VAIOMMU_BASE, 0x2a80)
    assertEquals(HostRegs.VAIOMMU_DIAG, 0x2abc)
    assertEquals(HostRegs.VAIOMMU_END, 0x2ac0)
    assertEquals(HostRegs.VAIOMMU_CAP_VALUE, 0x014040ff)
    assertEquals(HostRegs.VAIOMMU_BASE % 4, 0)
    assertEquals(HostRegs.ATSPRI_END, 0x2900)
  }

  test("vaiommu requires the declared scaffold and is a separate profile") {
    val ok = AuroraConfig(useMmu = true, sharedMmu = true,
      tlbInvalidation = true, atsPri = true, vaiommu = true)
    assertEquals(ok.vaiommu, true)
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = false, vaiommu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = false, tlbInvalidation = true,
        atsPri = true, vaiommu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = false,
        atsPri = true, vaiommu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = false, sharedMmu = false, tlbInvalidation = false,
        atsPri = false, vaiommu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = true, vaiommu = true, textureMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = true, vaiommu = true, cohIo = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = true, vaiommu = true, mcuSharedMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = true, vaiommu = true, scalarExport = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = true, vaiommu = true, l1LineBytes = 128)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = true, vaiommu = true, ropAtom = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = true, vaiommu = true, schedulers = 2)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, sharedMmu = true, tlbInvalidation = true,
        atsPri = true, vaiommu = true, tmuSlices = 2)
    }
  }
}
