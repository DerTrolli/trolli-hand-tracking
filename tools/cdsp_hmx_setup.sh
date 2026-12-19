#!/usr/bin/env bash
# tools/cdsp_hmx_setup.sh - Build & enable/disable the version-checked UmeFrame HMX
# extension for Steam Frame's dsp_service (never modifies /opt/steamvr).
#
# Usage:
#   sudo bash tools/cdsp_hmx_setup.sh enable   # compile hmx_kernel.c, patch copy, add drop-in, restart dsp_service
#   sudo bash tools/cdsp_hmx_setup.sh disable  # remove drop-in, restart stock dsp_service
#   bash tools/cdsp_hmx_setup.sh status        # show current status
#   bash tools/cdsp_hmx_setup.sh check         # read-only: firmware hash, kernel source (prebuilt or toolchain), SteamVR state
#   sudo bash tools/cdsp_hmx_setup.sh export DIR   # after a compile: save hmx_kernel.bin + patch.bin as prebuilt for this firmware hash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

STOCK_DIR="/opt/steamvr/drivers/cv/bin/linuxarm64"
STOCK_CDSP="$STOCK_DIR/cdsp_sm8650.mbn"
STOCK_ADSP="$STOCK_DIR/adsp_sm8650.mbn"
EXPECTED_SHA256="4f9fd567eb582c24f1f960a6525fafb0bd75733223ffa7ce8d6541cfd2a62b1c"

OUT_DIR="/var/lib/frame-hand-tracking/cdsp_hmx"
DROPIN_DIR="/etc/systemd/system/dsp_service.service.d"
DROPIN_FILE="$DROPIN_DIR/umeframe-hmx.conf"

cmd="${1:-status}"

case "$cmd" in
  status)
    echo "Stock cdsp_sm8650.mbn SHA256: $(sha256sum "$STOCK_CDSP" | awk '{print $1}')"
    if [ -f "$DROPIN_FILE" ]; then
      echo "UmeFrame HMX drop-in: ENABLED ($DROPIN_FILE)"
    else
      echo "UmeFrame HMX drop-in: DISABLED"
    fi
    if [ -f "$DROPIN_FILE" ]; then
      if [ -L "$OUT_DIR/cdsp_sm8650.mbn" ]; then echo "Patched firmware: STALE (guard fell back to stock; run enable again)"
      else echo "Patched firmware: present ($(sha256sum "$OUT_DIR/cdsp_sm8650.mbn" | cut -c1-12))"; fi
    fi
    echo "dsp_service: $(systemctl is-active dsp_service || true)"
    ;;

  check)
    ok=1
    have="$(sha256sum "$STOCK_CDSP" 2>/dev/null | awk '{print $1}' || true)"
    if [ "$have" = "$EXPECTED_SHA256" ]; then echo "firmware hash: OK"; else echo "firmware hash: MISMATCH ($have)"; ok=0; fi
    PRE="$REPO_DIR/src/cdsp/prebuilt/$EXPECTED_SHA256"
    if [ -f "$PRE/hmx_kernel.bin" ] && [ -f "$PRE/patch.bin" ]; then echo "kernel: prebuilt for this firmware (no compiler needed)"
    elif clang --target=hexagon -mv75 -c -x c /dev/null -o /dev/null 2>/dev/null && command -v ld.lld >/dev/null; then echo "kernel: will be compiled here (clang + ld.lld with hexagon v75: OK)"
    else echo "kernel: NO prebuilt and no usable clang/ld.lld for hexagon v75"; ok=0; fi
    if pgrep -x vrserver >/dev/null || pgrep -x vrcompositor >/dev/null; then echo "SteamVR: RUNNING (stop it before enable: systemctl --user stop steamvr.service)"; else echo "SteamVR: not running"; fi
    [ $ok = 1 ] && echo "check: PASS" || { echo "check: FAIL"; exit 1; }
    ;;

  export)
    DEST="${2:?usage: export DIR}"
    [ -f "$OUT_DIR/hmx_kernel.bin" ] && [ -f "$OUT_DIR/patch.bin" ] || { echo "nothing to export: run enable once on a machine with the toolchain"; exit 1; }
    mkdir -p "$DEST/$EXPECTED_SHA256"; cp "$OUT_DIR/hmx_kernel.bin" "$OUT_DIR/patch.bin" "$DEST/$EXPECTED_SHA256/"
    echo "[cdsp_hmx] exported to $DEST/$EXPECTED_SHA256 (put it in src/cdsp/prebuilt/ of the repo to skip the compiler)"
    ;;

  disable)
    rm -f "$DROPIN_FILE"
    rmdir "$DROPIN_DIR" 2>/dev/null || true
    systemctl daemon-reload
    systemctl restart dsp_service
    echo "[cdsp_hmx] Disabled UmeFrame HMX extension; stock dsp_service active."
    ;;

  enable)
    if [ -z "${FHT_HMX_FORCE:-}" ] && { pgrep -x vrserver >/dev/null || pgrep -x vrcompositor >/dev/null; }; then
      echo "[cdsp_hmx] SteamVR is running (head tracking uses the same DSP). Take the headset off, then:"
      echo "  systemctl --user stop steamvr.service && sudo bash $0 enable && systemctl --user start steamvr.service"
      echo "  (FHT_HMX_FORCE=1 overrides this check)"
      exit 1
    fi
    ACTUAL_SHA256="$(sha256sum "$STOCK_CDSP" | awk '{print $1}')"
    if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
      echo "[cdsp_hmx] ERROR: cdsp_sm8650.mbn SHA256 mismatch!"
      echo "  expected: $EXPECTED_SHA256"
      echo "  actual:   $ACTUAL_SHA256"
      echo "  Refusing to patch unknown firmware version."
      exit 1
    fi

    WORK="$(mktemp -d /tmp/fht_hmx_build.XXXXXX)"
    trap 'rm -rf "$WORK"' EXIT

    PRE="$REPO_DIR/src/cdsp/prebuilt/$EXPECTED_SHA256"
    if [ -f "$PRE/hmx_kernel.bin" ] && [ -f "$PRE/patch.bin" ] && [ -f "$PRE/SHA256SUMS" ] && (cd "$PRE" && sha256sum -c --quiet SHA256SUMS); then
      echo "[cdsp_hmx] Using the prebuilt kernel for this firmware (no compiler needed)"
      cp "$PRE/hmx_kernel.bin" "$PRE/patch.bin" "$WORK/"
      KERNEL_SZ="$(stat -c%s "$WORK/hmx_kernel.bin")"
      [ "$KERNEL_SZ" -le 45056 ] || { echo "[cdsp_hmx] ERROR: prebuilt kernel too large"; exit 1; }
    else
    echo "[cdsp_hmx] Compiling Hexagon v75 HMX kernel..."
    clang --target=hexagon -mv75 -mhvx -mhvx-length=128b -O3 -fno-unroll-loops \
      -ffreestanding -fno-builtin -fno-stack-protector -Wall -Wextra \
      -I "$REPO_DIR/src/cdsp" \
      -c "$REPO_DIR/src/cdsp/hmx_kernel.c" -o "$WORK/hmx_kernel.o"

    ld.lld --oformat=binary \
      -T "$REPO_DIR/src/cdsp/hmx_kernel.ld" -e _hmx_entry \
      -o "$WORK/hmx_kernel.bin" "$WORK/hmx_kernel.o"

    KERNEL_SZ="$(stat -c%s "$WORK/hmx_kernel.bin")"
    # Keep strictly below htid 0 stack top (0x8702c200; 44 KB leaves 4.5 KB stack headroom)
    echo "[cdsp_hmx] Compiled hmx_kernel.bin ($KERNEL_SZ bytes; limit 45056 bytes)"
    if [ "$KERNEL_SZ" -gt 45056 ]; then
      echo "[cdsp_hmx] ERROR: hmx_kernel.bin exceeds 44 KB safe zone below htid 0 stack!"
      exit 1
    fi

    cat << 'EOF' > "$WORK/patch.s"
.globl _p
_p:
  call _hmx_entry
EOF
    cat << 'EOF' > "$WORK/patch.ld"
_hmx_entry = 0x87020000;
SECTIONS { . = 0x870005b8; .text : { *(.text*) } }
EOF
    clang --target=hexagon -mv75 -c "$WORK/patch.s" -o "$WORK/patch.o"
    ld.lld --oformat=binary -T "$WORK/patch.ld" -e _p -o "$WORK/patch.bin" "$WORK/patch.o"
    fi
    mkdir -p "$OUT_DIR"; cp "$WORK/hmx_kernel.bin" "$WORK/patch.bin" "$OUT_DIR/"   # kept for "export"

    mkdir -p "$OUT_DIR"
    [ -L "$OUT_DIR/cdsp_sm8650.mbn" ] && unlink "$OUT_DIR/cdsp_sm8650.mbn"   # the guard's link to the stock file: never write through it
    python3 - "$STOCK_CDSP" "$WORK/patch.bin" "$WORK/hmx_kernel.bin" "$OUT_DIR/cdsp_sm8650.mbn" << 'PY'
import sys
stock, patch_p, kern_p, out_p = sys.argv[1:5]
mbn = bytearray(open(stock, "rb").read())
patch = open(patch_p, "rb").read()
kern = open(kern_p, "rb").read()
assert len(patch) == 4, f"bad patch len {len(patch)}"
# Verify target gap 0x87020000..+len(kern) is 100% zeroed
off = 0x54 + 0x20000
assert all(b == 0 for b in mbn[off:off + len(kern)]), "0x87020000 gap not zero!"
mbn[0x54 + 0x5b8 : 0x54 + 0x5bc] = patch
mbn[off : off + len(kern)] = kern
open(out_p, "wb").write(mbn)
PY
    ln -sf "$STOCK_ADSP" "$OUT_DIR/adsp_sm8650.mbn"
    chmod 755 "$OUT_DIR" "$OUT_DIR/cdsp_sm8650.mbn"

    # Boot guard: runs before every dsp_service start. If Valve's firmware changed (SteamOS update), the patched copy is
    # stale, so the work folder is pointed back at the stock file and dsp_service runs unpatched (the tracker then falls
    # back to the CPU by itself). Re-run "enable" after the update to patch the new firmware.
    cat << EOF > "$OUT_DIR/guard.sh"
#!/bin/sh
STOCK="$STOCK_CDSP"; WANT="$EXPECTED_SHA256"; OUT="$OUT_DIR"
have=\$(sha256sum "\$STOCK" 2>/dev/null | cut -d' ' -f1)
if [ "\$have" != "\$WANT" ]; then
  ln -sf "\$STOCK" "\$OUT/cdsp_sm8650.mbn"
  logger -t umeframe-hmx "firmware hash changed: running stock dsp_service firmware (NPU off); run cdsp_hmx_setup.sh enable again"
fi
exit 0
EOF
    chmod 755 "$OUT_DIR/guard.sh"

    mkdir -p "$DROPIN_DIR"
    cat << EOF > "$DROPIN_FILE"
[Service]
WorkingDirectory=$OUT_DIR
ExecStartPre=+$OUT_DIR/guard.sh
ExecStart=
ExecStart=$STOCK_DIR/dsp_service
EOF
    systemctl daemon-reload
    systemctl restart dsp_service
    sleep 1
    echo "[cdsp_hmx] Enabled! dsp_service status: $(systemctl is-active dsp_service)"
    ;;

  *)
    echo "Usage: $0 {enable|disable|status}"
    exit 1
    ;;
esac
