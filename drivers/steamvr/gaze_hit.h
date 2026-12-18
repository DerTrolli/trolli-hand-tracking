// gaze_hit.h: how far away the thing you're looking at is, so the gaze laser can start just in front of it
// and no beam shows. gazehit writes it, the UmeFrame driver reads it.
//
// /dev/shm/gazepinch-hit, 24 bytes, little-endian, seqlocked (seq odd while writing):
//   0 u32 magic 'GZH1'   4 u32 seq   8 f64 t (CLOCK_MONOTONIC_RAW s)   16 f32 distance (m, from the head)
//   20 u32 flags (bit 0: an overlay was hit)
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>

#include "fht_posix_time.h"
#ifndef _WIN32  // POSIX shared memory: the Frame and Linux only; on Windows these readers just find nothing
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace gazepinch {

inline double now_raw() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return double(ts.tv_sec) + ts.tv_nsec * 1e-9;
}

constexpr uint32_t kHitMagic = 0x31485A47;  // "GZH1"
constexpr size_t kHitSize = 24;

class HitReader {
public:
    static constexpr const char* kPath = "/dev/shm/gazepinch-hit";
    explicit HitReader(const char* path = kPath) : path_(path) {}
    ~HitReader() {
#ifndef _WIN32
        if (map_) ::munmap(const_cast<unsigned char*>(map_), kHitSize);
#endif
    }
    // Distance to the hit if there is a fresh one (at most max_age_s old).
    bool distance(float& out, double max_age_s = 0.15) {
        if (!map_ && !try_open()) return false;
        uint32_t magic;
        std::memcpy(&magic, map_, 4);
        if (magic != kHitMagic) return false;
        for (int i = 0; i < 4; ++i) {
            uint32_t s1, s2, flags;
            double t;
            float d;
            std::memcpy(&s1, map_ + 4, 4);
            if (s1 & 1u) continue;
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(&t, map_ + 8, 8);
            std::memcpy(&d, map_ + 16, 4);
            std::memcpy(&flags, map_ + 20, 4);
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(&s2, map_ + 4, 4);
            if (s1 != s2) continue;
            const double age = now_raw() - t;
            if (!(flags & 1u) || !std::isfinite(d) || d <= 0 || age < -0.05 || age > max_age_s) return false;
            out = d;
            return true;
        }
        return false;
    }

private:
    bool try_open() {
#ifdef _WIN32
        return false;
#else
        timespec now{};
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (now.tv_sec == last_try_) return false;
        last_try_ = now.tv_sec;
        const int fd = ::open(path_, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st {};
        if (::fstat(fd, &st) != 0 || size_t(st.st_size) < kHitSize) {
            ::close(fd);
            return false;
        }
        void* m = ::mmap(nullptr, kHitSize, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        map_ = static_cast<const unsigned char*>(m);
        return true;
    
#endif
    }
    const char* path_;
    const unsigned char* map_ = nullptr;
    time_t last_try_ = -1;
};

class HitWriter {
public:
    bool open(const char* path = HitReader::kPath) {
#ifdef _WIN32
        return false;
#else
        const int fd = ::open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) return false;
        if (::ftruncate(fd, kHitSize) != 0) {
            ::close(fd);
            return false;
        }
        void* m = ::mmap(nullptr, kHitSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        map_ = static_cast<unsigned char*>(m);
        std::memcpy(&seq_, map_ + 4, 4);
        seq_ &= ~1u;
        std::memcpy(map_, &kHitMagic, 4);
        return true;
    
#endif
    }
    ~HitWriter() {
#ifndef _WIN32
        if (map_) ::munmap(map_, kHitSize);
#endif
    }
    void write(bool hit, float distance, double t = now_raw()) {
        const uint32_t odd = seq_ + 1, even = seq_ + 2, flags = hit ? 1u : 0u;
        std::memcpy(map_ + 4, &odd, 4);
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(map_ + 8, &t, 8);
        std::memcpy(map_ + 16, &distance, 4);
        std::memcpy(map_ + 20, &flags, 4);
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(map_ + 4, &even, 4);
        seq_ = even;
    }

private:
    unsigned char* map_ = nullptr;
    uint32_t seq_ = 0;
};

// Where the gaze laser should start, so the beam is (nearly) invisible: a fraction of the way to the hit,
// never closer than the normal start, never past 3 cm in front of the panel.
inline float beam_start(float normal_start_m, bool have_hit, float hit_m, float frac) {
    if (!have_hit || frac <= 0) return normal_start_m;
    const float s = std::fmin(hit_m * frac, hit_m - 0.03f);
    return std::fmax(normal_start_m, s);
}

}  // namespace gazepinch
