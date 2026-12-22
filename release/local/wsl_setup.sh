#!/usr/bin/env bash
# wsl_setup.sh - run as root in the WSL Ubuntu 22.04 that release/build_local.ps1 builds in (it does this itself, once):
# the release workflow's build tools, plus what cross-compiling the Frame programs needs (the aarch64 compiler, arm64
# FreeType and EGL from Ubuntu's ports archive) and qemu to run the Frame's tests. Leaves everything else alone; safe to
# run again.
set -euo pipefail
. /etc/os-release
[ "${VERSION_ID:-}" = "22.04" ] || { echo "This needs Ubuntu 22.04 (this is ${PRETTY_NAME:-unknown})" >&2; exit 1; }
[ "$(dpkg --print-architecture)" = amd64 ] || { echo "This needs an x86-64 Ubuntu" >&2; exit 1; }
export DEBIAN_FRONTEND=noninteractive

# arm64 packages come from ports.ubuntu.com; the existing (amd64) sources are pinned to amd64 so apt doesn't look
# for arm64 there.
if ! dpkg --print-foreign-architectures | grep -qx arm64; then
    if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then  # deb822 sources: pin each stanza without Architectures
        python3 - /etc/apt/sources.list.d/ubuntu.sources <<'PY'
import sys
p = sys.argv[1]; stanzas = open(p).read().split('\n\n')
out = [s if ('Types:' not in s or 'Architectures:' in s) else s.rstrip('\n') + '\nArchitectures: amd64' for s in stanzas]
open(p, 'w').write('\n\n'.join(out))
PY
    fi
    if [ -f /etc/apt/sources.list ]; then
        sed -i -E 's/^deb (https?:)/deb [arch=amd64] \1/' /etc/apt/sources.list
    fi
    cat > /etc/apt/sources.list.d/fht-arm64-ports.list <<EOF
deb [arch=arm64] http://ports.ubuntu.com/ubuntu-ports $VERSION_CODENAME main universe
deb [arch=arm64] http://ports.ubuntu.com/ubuntu-ports $VERSION_CODENAME-updates main universe
deb [arch=arm64] http://ports.ubuntu.com/ubuntu-ports $VERSION_CODENAME-security main universe
EOF
    dpkg --add-architecture arm64
fi
apt-get update
apt-get install -y --no-install-recommends \
    cmake g++ make patchelf file git ccache curl ca-certificates python3 pkg-config libfreetype-dev libegl-dev \
    g++-aarch64-linux-gnu libfreetype-dev:arm64 libegl-dev:arm64 qemu-user-static
echo "[fht] WSL build tools ready"
