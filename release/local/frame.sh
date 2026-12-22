#!/usr/bin/env bash
# frame.sh <source> <cache> <out> <version> [--cross] - the release workflow's "frame" job, run inside the arm64 build
# container by release/build_local.ps1: ONNX Runtime (aarch64) and ncnn into the cache, the build (ccache in the cache),
# the tests, then the Frame bundle as <out>/fht-frame.tar.gz. --cross: called by frame_cross.sh on x86-64, which sets
# up the cross compiler; the tests then run through qemu.
set -euo pipefail
SRC=$1 CACHE=$2 OUT=$3 VERSION=$4 CROSS=${5:-}
ORT_VERSION=$(sed -n 's/^ *ORT_VERSION: *\([0-9.]*\).*/\1/p' "$SRC/.github/workflows/release.yml")
[ -n "$ORT_VERSION" ] || { echo "ORT_VERSION not found in .github/workflows/release.yml" >&2; exit 1; }
RUN=""
if [ "$CROSS" = --cross ]; then RUN=qemu-aarch64-static
else [ "$(uname -m)" = aarch64 ] || { echo "frame.sh must run on aarch64 (got $(uname -m)); frame_cross.sh cross-compiles" >&2; exit 1; }
fi
mkdir -p "$CACHE" "$OUT"

ORT=$CACHE/ort-aarch64-$ORT_VERSION
if [ ! -f "$ORT/lib/libonnxruntime.so" ]; then
    echo "[local] ONNX Runtime $ORT_VERSION (aarch64)"
    tmp=$(mktemp -d)
    t=onnxruntime-linux-aarch64-$ORT_VERSION
    rm -rf "$ORT"; mkdir -p "$ORT"
    if curl -fsSL -o "$tmp/ort.tgz" "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/$t.tgz"; then
        tar -xzf "$tmp/ort.tgz" -C "$tmp" && cp -r "$tmp/$t/include" "$tmp/$t/lib" "$tmp/$t/LICENSE" "$ORT/"
    else
        curl -fsSL -o "$tmp/ort.nupkg" "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg"
        python3 - "$tmp/ort.nupkg" "$ORT" <<'PY'
import os, sys, zipfile
z = zipfile.ZipFile(sys.argv[1]); d = sys.argv[2]
os.makedirs(d + '/include', exist_ok=True); os.makedirs(d + '/lib', exist_ok=True)
for n in z.namelist():
    if n.endswith('/'): continue
    if n.startswith('build/native/include/'): open(d + '/include/' + os.path.basename(n), 'wb').write(z.read(n))
    if n.startswith('runtimes/linux-arm64/native/'): open(d + '/lib/' + os.path.basename(n), 'wb').write(z.read(n))
    if n == 'LICENSE.txt': open(d + '/LICENSE', 'wb').write(z.read(n))
PY
        ln -sf libonnxruntime.so "$ORT/lib/libonnxruntime.so.1"
    fi
    rm -rf "$tmp"
fi

echo "[local] ncnn"
bash "$SRC/installer/build_ncnn.sh" "$CACHE/ncnn-aarch64"

echo "[local] build"
export CCACHE_DIR=$CACHE/ccache-frame${CROSS:+-cross} CCACHE_MAXSIZE=500M CCACHE_BASEDIR=$SRC CCACHE_NOHASHDIR=1
B=/tmp/fht-build-frame
# git archive dates every file at its commit, so an older commit than the last build looks up to date to make: start
# over when the version changes (ccache keeps that quick).
[ "$(cat "$B/fht-version.txt" 2>/dev/null)" = "$VERSION" ] || rm -rf "$B"
cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DFHT_ONNXRUNTIME_DIR="$ORT" -DFHT_NCNN_DIR="$CACHE/ncnn-aarch64" \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache | tee "$B.cmake.log"
grep -q "model backends: ncnn" "$B.cmake.log" || { echo "the tracker must have ncnn (umetrack_backbone = ncnn_int8)" >&2; exit 1; }
cmake --build "$B" -j"$(nproc)"
echo "$VERSION" > "$B/fht-version.txt"

echo "[local] tests"
$RUN "$B/fht_tests"
$RUN "$B/fht_model_tests"

echo "[local] Frame bundle $VERSION"
bash "$SRC/release/make_frame_bundle.sh" "$B" "$ORT" "$CACHE/ncnn-aarch64" "$VERSION" "$OUT/fht-frame.tar.gz"
echo "$VERSION" > "$OUT/VERSION"
