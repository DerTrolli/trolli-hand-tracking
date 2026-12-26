#!/usr/bin/env bash
# package.sh <source> <cache> <out> - the release workflow's "package" job, run inside the amd64 build container by
# release/build_local.ps1: uv for both installers (cached), then release/build_release.py on the three builds in <out>
# (fht-frame.tar.gz, pc-windows/fht, pc-linux/fht). The downloads land in <out>/release.
set -euo pipefail
SRC=$1 CACHE=$2 OUT=$3
UV_VERSION=$(sed -n 's/^ *UV_VERSION: *\([0-9.]*\).*/\1/p' "$SRC/.github/workflows/release.yml")
[ -n "$UV_VERSION" ] || { echo "UV_VERSION not found in .github/workflows/release.yml" >&2; exit 1; }
for f in fht-frame.tar.gz VERSION pc-windows/fht pc-linux/fht; do
    [ -e "$OUT/$f" ] || { echo "$OUT/$f is missing: build it first" >&2; exit 1; }
done

UV=$CACHE/uv-$UV_VERSION
if [ ! -f "$UV/uv.exe" ] || [ ! -f "$UV/uv" ]; then
    echo "[local] uv $UV_VERSION"
    tmp=$(mktemp -d)
    base=https://github.com/astral-sh/uv/releases/download/$UV_VERSION
    curl -fsSL -o "$tmp/uvw.zip" "$base/uv-x86_64-pc-windows-msvc.zip"
    curl -fsSL -o "$tmp/uvl.tgz" "$base/uv-x86_64-unknown-linux-gnu.tar.gz"
    mkdir -p "$UV" "$tmp/l"
    python3 -c "import sys, zipfile; open(sys.argv[2], 'wb').write(zipfile.ZipFile(sys.argv[1]).read('uv.exe'))" "$tmp/uvw.zip" "$UV/uv.exe"
    tar -xzf "$tmp/uvl.tgz" -C "$tmp/l" --strip-components=1 && cp "$tmp/l/uv" "$UV/uv"
    rm -rf "$tmp"
fi

echo "[local] assemble"
rm -rf "$OUT/release"
python3 "$SRC/release/build_release.py" --version "$(cat "$OUT/VERSION")" --frame-bundle "$OUT/fht-frame.tar.gz" \
    --uv-windows "$UV/uv.exe" --uv-linux "$UV/uv" --pc-driver-windows "$OUT/pc-windows/fht" \
    --pc-driver-linux "$OUT/pc-linux/fht" --out "$OUT/release"
cp "$OUT/fht-frame.tar.gz" "$SRC/installer/frame_install.sh" "$OUT/release/"
ls -l "$OUT/release"
