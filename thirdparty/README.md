# thirdparty — external toolchain discovery

The Bazel build is deliberately thin: it does not vendor Vulkan headers,
glslang, gem5, sbt or Verilator. This directory holds the hooks that locate
host- or `.tools/`-provided dependencies, plus wrappers for builds that stay
outside Bazel for good reasons.

| Path | What it does | Hermetic? |
|---|---|---|
| `vulkan/extensions.bzl` | Creates `@aurora_vulkan_headers` from `$AURORA_VULKAN_INCLUDE`, `.tools/vulkan/include` or `/usr/include` | No (host/toolchain discovery) |
| `glslang/glslang.sh` | Finds `glslangValidator` (`$AURORA_GLSLANG`, `.tools/`, `PATH`) | No (external binary) |
| `gem5/build.sh`, `gem5/smoke.sh` | `sh_binary` wrappers around `gem5/tests/{build_gem5,run_gem5}.sh` (SCons/clone) | No, `manual`/`local` |

The C/C++/Python targets themselves have no external downloads beyond the
pinned Bazel release fetched by `scripts/fetch-bazel.sh`. The one exception is
the Vulkan header repository: it is materialised locally and fails with an
actionable message when the headers are absent.
