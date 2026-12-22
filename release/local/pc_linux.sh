#!/usr/bin/env bash
# pc_linux.sh <source> <out> - the release workflow's "pc-linux" job, run inside the amd64 build container by
# release/build_local.ps1: the Linux SteamVR driver (libstdc++ linked in) as <out>/pc-linux/fht.
set -euo pipefail
SRC=$1 OUT=$2
B=/tmp/fht-build-pc-linux
rm -rf "$B"  # always fresh: git archive dates files at their commit, so make can take an older commit as up to date
cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DFHT_BUILD_TESTS=OFF -DFHT_BUILD_SETTINGS=OFF \
    -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"
cmake --build "$B" -j"$(nproc)" --target driver_fht
strip "$B/fht/bin/linux64/driver_fht.so"
rm -rf "$OUT/pc-linux"; mkdir -p "$OUT/pc-linux"
cp -r "$B/fht" "$OUT/pc-linux/"
find "$OUT/pc-linux" -type f
