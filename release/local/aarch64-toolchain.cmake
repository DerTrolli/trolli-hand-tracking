# Cross-compiling for the Frame (aarch64) on an x86-64 Ubuntu 22.04 (WSL) with the multiarch arm64 libraries that
# release/local/wsl_setup.sh installs. Used by release/local/frame_cross.sh through the CMAKE_TOOLCHAIN_FILE variable, so
# installer/build_ncnn.sh cross-builds ncnn too.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
set(CMAKE_LIBRARY_ARCHITECTURE aarch64-linux-gnu)
# Tools run on the build machine; libraries and headers come from the arm64 multiarch folders.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
# Test programs run through qemu (try_run and the like).
find_program(FHT_QEMU_AARCH64 qemu-aarch64-static)
if(FHT_QEMU_AARCH64)
  set(CMAKE_CROSSCOMPILING_EMULATOR "${FHT_QEMU_AARCH64}")
endif()
