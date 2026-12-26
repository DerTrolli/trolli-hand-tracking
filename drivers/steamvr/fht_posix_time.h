// clock_gettime for the Windows build of the driver (gaze, touch and mode readers share memory with Linux-only
// programs and find nothing on Windows, but their timestamps must still compile).
#pragma once
#include <chrono>
#include <ctime>
#ifdef _WIN32
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#define CLOCK_MONOTONIC_RAW 4
inline int clock_gettime(int, timespec* ts) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    ts->tv_sec = static_cast<time_t>(ns / 1000000000);
    ts->tv_nsec = static_cast<long>(ns % 1000000000);
    return 0;
}
#endif
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
