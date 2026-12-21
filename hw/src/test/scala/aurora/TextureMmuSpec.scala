package aurora

import munit.FunSuite

/** G6.6q.4b opt-in descriptor-provided texture-address MMU config guards. */
class TextureMmuSpec extends FunSuite {
  test("default configuration keeps textureMmu disabled") {
    val c = AuroraConfig.default
    assertEquals(c.textureMmu, false)
    assertEquals(c.useMmu, false)
  }

  test("textureMmu requires useMmu and composes with sharedMmu") {
    val c = AuroraConfig(useMmu = true, textureMmu = true)
    assertEquals(c.textureMmu, true)
    val sh = AuroraConfig(useMmu = true, sharedMmu = true, textureMmu = true)
    assertEquals(sh.sharedMmu, true)
    assertEquals(sh.textureMmu, true)
  }

  test("unsupported textureMmu combinations are rejected loudly") {
    intercept[IllegalArgumentException] {
      AuroraConfig(textureMmu = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, textureMmu = true, sharedL0i = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, textureMmu = true, scalarExport = true)
    }
    intercept[IllegalArgumentException] {
      AuroraConfig(useMmu = true, textureMmu = true,
        operandCollectorEntries = 1)
    }
  }
}
