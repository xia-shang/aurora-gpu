"""Local module extension that materialises the Vulkan headers.

Vulkan headers are not vendored in this repository. Rather than hard-code a
host path in BUILD files, the repository rule probes, in order:

  1. $AURORA_VULKAN_INCLUDE
  2. <workspace>/.tools/vulkan/include   (sw/vulkan/scripts/fetch-vulkan.sh)
  3. <workspace>/thirdparty/vulkan/include
  4. /usr/include
  5. /usr/local/include

The first directory that contains both vulkan/vulkan_core.h and
vulkan/vk_icd.h is symlinked into the external repository, which exposes a
single `//:vulkan` cc_library.
"""

_HEADER_BUILD = """\
cc_library(
    name = "vulkan",
    hdrs = glob([
        "vulkan/*.h",
        "vk_video/*.h",
    ]),
    includes = ["."],
    visibility = ["//visibility:public"],
)
"""

def _aurora_vulkan_headers_impl(repository_ctx):
    candidates = []
    env_include = repository_ctx.os.environ.get("AURORA_VULKAN_INCLUDE", "")
    if env_include:
        candidates.append(env_include)

    root = str(repository_ctx.workspace_root)
    candidates.extend([
        root + "/.tools/vulkan/include",
        root + "/thirdparty/vulkan/include",
        "/usr/include",
        "/usr/local/include",
    ])

    checked = []
    for candidate in candidates:
        if candidate in checked:
            continue
        checked.append(candidate)
        include = repository_ctx.path(candidate)
        vulkan = include.get_child("vulkan")
        if vulkan.get_child("vulkan_core.h").exists and vulkan.get_child("vk_icd.h").exists:
            repository_ctx.symlink(vulkan, "vulkan")
            # vulkan_core.h includes vk_video/*.h relative to the include root.
            vk_video = include.get_child("vk_video")
            if vk_video.exists:
                repository_ctx.symlink(vk_video, "vk_video")
            repository_ctx.file("BUILD.bazel", _HEADER_BUILD)
            return

    fail(
        "Vulkan headers not found. Run sw/vulkan/scripts/fetch-vulkan.sh, " +
        "install the Vulkan development package, or set " +
        "AURORA_VULKAN_INCLUDE=<prefix>/include. Checked: " +
        ", ".join(checked),
    )

aurora_vulkan_headers = repository_rule(
    implementation = _aurora_vulkan_headers_impl,
    environ = ["AURORA_VULKAN_INCLUDE"],
    local = True,
)

def _vulkan_impl(module_ctx):
    aurora_vulkan_headers(name = "aurora_vulkan_headers")

vulkan = module_extension(implementation = _vulkan_impl)
