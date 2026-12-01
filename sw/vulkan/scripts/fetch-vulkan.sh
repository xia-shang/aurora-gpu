#!/usr/bin/env bash
# Fetch the Vulkan build dependencies into <repo>/.tools (git-ignored).
#
#   .tools/vulkan/include/vulkan/*.h     Khronos Vulkan-Headers (pinned)
#   .tools/glslang/usr/bin/glslangValidator   GLSL -> SPIR-V front end
#   .tools/spirv-tools/usr/bin/spirv-dis      optional debugging tools
#
# Two acquisition paths are supported:
#   1. the official pinned Vulkan-Headers tarball from GitHub (default),
#   2. Debian/Ubuntu packages unpacked with `dpkg-deb -x` (works offline if the
#      .deb files are already in .tools/downloads, or with an apt mirror).
#
# The script is idempotent.  No root privileges are required.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
TOOLS="$REPO/.tools"
DL="$TOOLS/downloads"
VULKAN_HEADERS_VERSION="${VULKAN_HEADERS_VERSION:-1.3.296}"
VULKAN_TARBALL="Vulkan-Headers-${VULKAN_HEADERS_VERSION}.tar.gz"
VULKAN_URL="https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/refs/tags/v${VULKAN_HEADERS_VERSION}"

mkdir -p "$TOOLS" "$DL"

log() { printf '[fetch-vulkan] %s\n' "$*"; }
die() { printf '[fetch-vulkan] error: %s\n' "$*" >&2; exit 1; }

fetch() { # fetch URL OUTFILE
    if [ -s "$2" ]; then
        log "cached $(basename "$2")"
        return 0
    fi
    log "downloading $1"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --connect-timeout 15 -o "$2.part" "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$2.part" "$1"
    else
        return 1
    fi
    mv "$2.part" "$2"
}

# ---------------------------------------------------------------------------
# 1. Vulkan headers
# ---------------------------------------------------------------------------
if [ -f "$TOOLS/vulkan/include/vulkan/vulkan_core.h" ] &&
   [ -f "$TOOLS/vulkan/include/vulkan/vk_icd.h" ]; then
    log "Vulkan headers already present in .tools/vulkan/include"
else
    ok=0
    if fetch "$VULKAN_URL" "$DL/$VULKAN_TARBALL"; then
        rm -rf "$TOOLS/vulkan"
        mkdir -p "$TOOLS/vulkan"
        if tar -xzf "$DL/$VULKAN_TARBALL" -C "$TOOLS/vulkan" --strip-components=1; then
            if [ -f "$TOOLS/vulkan/include/vulkan/vk_icd.h" ]; then
                log "installed pinned Vulkan-Headers v${VULKAN_HEADERS_VERSION}"
                ok=1
            fi
        fi
    fi
    if [ "$ok" -eq 0 ]; then
        log "GitHub download unusable; falling back to apt packages"
        ( cd "$DL" && apt-get download libvulkan-dev )
        deb=$(ls -t "$DL"/libvulkan-dev_*.deb 2>/dev/null | head -1 || true)
        [ -n "$deb" ] || die "could not obtain libvulkan-dev"
        rm -rf "$TOOLS/vulkan-apt"
        mkdir -p "$TOOLS/vulkan-apt"
        dpkg-deb -x "$deb" "$TOOLS/vulkan-apt"
        [ -f "$TOOLS/vulkan-apt/usr/include/vulkan/vk_icd.h" ] ||
            die "apt libvulkan-dev did not provide Vulkan headers"
        log "installed Vulkan headers from $(basename "$deb")"
    fi
fi

# A stable include prefix, whichever path provided the headers.
if [ ! -e "$TOOLS/vulkan/include/vulkan/vulkan_core.h" ]; then
    [ -d "$TOOLS/vulkan-apt/usr/include/vulkan" ] ||
        die "no Vulkan headers available"
    mkdir -p "$TOOLS/vulkan/include"
    ln -sfn "$TOOLS/vulkan-apt/usr/include/vulkan" "$TOOLS/vulkan/include/vulkan"
fi

# ---------------------------------------------------------------------------
# 2. glslang (GLSL -> SPIR-V)
# ---------------------------------------------------------------------------
GLSLANG_BIN="$TOOLS/glslang/bin/glslangValidator"
if [ -x "$GLSLANG_BIN" ] && "$GLSLANG_BIN" --version >/dev/null 2>&1; then
    log "glslangValidator already present"
else
    if command -v glslangValidator >/dev/null 2>&1; then
        mkdir -p "$TOOLS/glslang/bin"
        ln -sfn "$(command -v glslangValidator)" "$GLSLANG_BIN"
        log "using system glslangValidator"
    else
        ( cd "$DL" && apt-get download glslang-tools )
        deb=$(ls -t "$DL"/glslang-tools_*.deb 2>/dev/null | head -1 || true)
        [ -n "$deb" ] || die "could not obtain glslang-tools (install it or set PATH)"
        rm -rf "$TOOLS/glslang"
        mkdir -p "$TOOLS/glslang"
        dpkg-deb -x "$deb" "$TOOLS/glslang"
        mkdir -p "$TOOLS/glslang/bin"
        ln -sfn ../usr/bin/glslangValidator "$GLSLANG_BIN"
        [ -x "$GLSLANG_BIN" ] || die "glslangValidator not runnable"
        log "installed glslang from $(basename "$deb")"
    fi
fi

# ---------------------------------------------------------------------------
# 3. spirv-tools (optional, for disassembly/debugging)
# ---------------------------------------------------------------------------
if command -v spirv-dis >/dev/null 2>&1; then
    log "spirv-dis already on PATH"
elif [ -x "$TOOLS/spirv-tools/usr/bin/spirv-dis" ]; then
    log "spirv-dis already present in .tools/spirv-tools"
else
    if ( cd "$DL" && apt-get download spirv-tools ) >/dev/null 2>&1; then
        deb=$(ls -t "$DL"/spirv-tools_*.deb 2>/dev/null | head -1 || true)
        if [ -n "$deb" ]; then
            rm -rf "$TOOLS/spirv-tools"
            mkdir -p "$TOOLS/spirv-tools"
            dpkg-deb -x "$deb" "$TOOLS/spirv-tools"
            log "installed spirv-tools (optional)"
        fi
    else
        log "spirv-tools not available (optional; continuing)"
    fi
fi

log "done.  Headers: $TOOLS/vulkan/include  glslang: $GLSLANG_BIN"
