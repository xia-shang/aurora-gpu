#!/bin/sh
# Fetch the pinned LLVM toolchain used by the opt-in G2 compiler path.
#
#   sw/vulkan/scripts/fetch-llvm.sh
#
# Installs a prebuilt LLVM 18.1.8 into .tools/llvm (gitignored).  Only the
# LLVM command-line tools are used; no LLVM library is linked into the build.
# Nothing is downloaded by CMake or by the test suite: run this once, then
# configure with -DAURORA_LLVM_DIR=<repo>/.tools/llvm.
#
# The release binary links libtinfo.so.5; on hosts that only ship libtinfo.so.6
# the script also extracts the pinned Ubuntu libtinfo5 package into the LLVM
# prefix.  See sw/vulkan/llvm/toolchain.json for the recorded versions.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
DOWNLOADS="$ROOT/.tools/downloads"
PREFIX="${AURORA_LLVM_PREFIX:-$ROOT/.tools/llvm}"

LLVM_VERSION=18.1.8
LLVM_ARCHIVE="clang+llvm-${LLVM_VERSION}-x86_64-linux-gnu-ubuntu-18.04.tar.xz"
LLVM_URL="https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VERSION}/${LLVM_ARCHIVE}"
LLVM_SHA256=54ec30358afcc9fb8aa74307db3046f5187f9fb89fb37064cdde906e062ebf36

LIBTINFO_VERSION=6.1+20181013-2ubuntu2
LIBTINFO_DEB="libtinfo5_${LIBTINFO_VERSION}_amd64.deb"
LIBTINFO_URL="http://old-releases.ubuntu.com/ubuntu/pool/main/n/ncurses/${LIBTINFO_DEB}"
LIBTINFO_SHA256=d57134b4d33bfa3e75348610e03a4d99d5e3a842e5a03bd409839c7eb56e17cb

if [ -x "$PREFIX/bin/opt" ] && "$PREFIX/bin/opt" --version >/dev/null 2>&1; then
    echo "LLVM already installed at $PREFIX:"
    "$PREFIX/bin/opt" --version | head -2
    exit 0
fi

mkdir -p "$DOWNLOADS" "$PREFIX"
archive="$DOWNLOADS/$LLVM_ARCHIVE"
if [ ! -f "$archive" ]; then
    echo "downloading $LLVM_URL"
    curl -L --fail --retry 3 -o "$archive" "$LLVM_URL"
fi
echo "$LLVM_SHA256  $archive" | sha256sum -c -

echo "extracting to $PREFIX"
tar -xJf "$archive" -C "$PREFIX" --strip-components=1

if ! "$PREFIX/bin/opt" --version >/dev/null 2>&1; then
    echo "prebuilt opt needs libtinfo.so.5; installing the pinned copy"
    deb="$DOWNLOADS/$LIBTINFO_DEB"
    if [ ! -f "$deb" ]; then
        curl -L --fail --retry 3 -o "$deb" "$LIBTINFO_URL"
    fi
    echo "$LIBTINFO_SHA256  $deb" | sha256sum -c -
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    dpkg-deb -x "$deb" "$tmp"
    cp -a "$tmp"/lib/x86_64-linux-gnu/libtinfo.so.5* "$PREFIX/lib/"
    rm -rf "$tmp"
    trap - EXIT
fi

"$PREFIX/bin/opt" --version
echo
echo "LLVM ready. Configure the Vulkan stack with:"
echo "  cmake -S sw/vulkan -B build/vulkan -DAURORA_LLVM_DIR=$PREFIX"
echo "then run: ctest --test-dir build/vulkan -R llvm"
