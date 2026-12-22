#!/usr/bin/env bash
# frame_cross.sh <source> <cache> <out> <version> - frame.sh's job, cross-compiled on an x86-64 Ubuntu 22.04 (WSL) set
# up by wsl_setup.sh: same ONNX Runtime and ncnn, built for aarch64 with release/local/aarch64-toolchain.cmake; the
# Frame's tests run through qemu.
set -euo pipefail
SRC=$1 CACHE=$2 OUT=$3 VERSION=$4
command -v aarch64-linux-gnu-g++ >/dev/null || { echo "aarch64-linux-gnu-g++ missing: run release/local/wsl_setup.sh" >&2; exit 1; }
command -v qemu-aarch64-static >/dev/null || { echo "qemu-aarch64-static missing: run release/local/wsl_setup.sh" >&2; exit 1; }
export CMAKE_TOOLCHAIN_FILE=$SRC/release/local/aarch64-toolchain.cmake
export PKG_CONFIG_LIBDIR=/usr/lib/aarch64-linux-gnu/pkgconfig:/usr/share/pkgconfig
# Tests and ncnn's own checks run aarch64 programs: qemu finds the arm64 loader and libraries in the multiarch folders.
export QEMU_LD_PREFIX=/
exec bash "$SRC/release/local/frame.sh" "$SRC" "$CACHE" "$OUT" "$VERSION" --cross
