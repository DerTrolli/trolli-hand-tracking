# Build environment for release/build_local.ps1: Ubuntu 22.04 (glibc 2.35), as the release workflow's runners, so the
# programs run on the Frame and on older Linux PCs. Built twice: --platform linux/arm64 (Frame) and linux/amd64 (PC).
FROM ubuntu:22.04
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       cmake g++ make patchelf file git libfreetype-dev libegl-dev ccache curl ca-certificates python3 \
    && rm -rf /var/lib/apt/lists/*
