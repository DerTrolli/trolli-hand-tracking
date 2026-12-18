// touch_shm.h: the two shared-memory files between UmeFrame's driver and touchd (hand touch).
// Header-only, Linux only. Seqlocked: the writer makes seq odd, writes, makes it even again.
//
//   /dev/shm/fht-touch-tips    driver -> touchd   Tips   (the index fingertips, every pose update)
//   /dev/shm/fht-touch-planes  touchd -> driver   Planes (the panel under each fingertip)
//
// Space: SteamVR raw tracking space (TrackingUniverseRawAndUncalibrated), metres. Index 0 = left hand, 1 = right.
// Time: CLOCK_MONOTONIC_RAW seconds (touch::now_s()).
#pragma once

#include <atomic>
#include <cstddef>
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

namespace touch {

inline double now_s() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return double(ts.tv_sec) + ts.tv_nsec * 1e-9;
}

// ---- driver -> touchd
struct TipHand {
    double t;          // pose time
    uint32_t flags;    // kTip*
    uint32_t state;    // touch::State of the driver's state machine (for the dot's colour)
    float tip[3];      // the TOUCH POINT (beta 5): the index tip moved back (tip_back_m) and toward the finger pad (tip_pad_m)
                       // by touch::pad_point. touchd's ray and the dot use it; in Hover the driver's laser hits its projection
    float dir[3];      // unit direction the index finger points (distal joint -> tip)
    float depth;       // signed distance in front of the current plane (m), NaN if none
    float pad;         // unused, always 0 (struct padding). Beta 5 considered it for the click target and did not need it:
                       // the target is the projection of `tip` on the plane in Hover, the only state where touchd shows a dot
};
enum : uint32_t { kTipTracked = 1u, kTipExtended = 2u, kTipEnabled = 4u,  // enabled: touch on for this hand
                  kTipPinch = 8u };  // the tracker's real index pinch is down (beta 5): touchd also finds the panel then
struct Tips {
    uint32_t magic;    // kTipsMagic
    uint32_t seq;
    TipHand hand[2];
};
constexpr uint32_t kTipsMagic = 0x31545446;  // "FTT1"
static_assert(sizeof(TipHand) == 48 && sizeof(Tips) == 104, "fixed layout");

// ---- touchd -> driver
struct PlaneHand {
    double t;          // when touchd measured it
    uint32_t flags;    // kPlaneValid: a panel is under/near the fingertip
    uint32_t overlay;  // touchd's index of the overlay (to notice a change of panel)
    float point[3];    // hit point on the panel
    float normal[3];   // unit normal, pointing out of the panel toward the user
    float up[3];       // unit panel "up" (the overlay's +v direction, in the plane)
    float pad;
};
enum : uint32_t { kPlaneValid = 1u,
                  kPlanePinchOnly = 2u,  // (beta 6) a pinch may grab here, a finger may not press: window handles, edge margin
                  kPlaneHeld = 4u,       // (beta 6) touchd holds the plane of a press / scroll / hold / grab until it ends
                  kPlaneMargin = 8u,    // (beta 6) the finger is just past the panel's edge: a press there may only tap
                  kPlaneTapOnly = 16u }; // (beta 6b) a keyboard: a press may only tap (a held key would auto-repeat)
struct Planes {
    uint32_t magic;    // kPlanesMagic
    uint32_t seq;
    PlaneHand hand[2];
};
constexpr uint32_t kPlanesMagic = 0x31505446;  // "FTP1"
static_assert(sizeof(PlaneHand) == 56 && sizeof(Planes) == 120, "fixed layout");

// A seqlocked struct T (first fields: u32 magic, u32 seq) in /dev/shm.
template <class T, uint32_t Magic>
class Shm {
public:
    explicit Shm(const char* path) : path_(path) {}
    ~Shm() { close_map(); }
    Shm(const Shm&) = delete;
    Shm& operator=(const Shm&) = delete;

    // Writer: creates (or reuses) the file. Returns false if it can't (then write() does nothing).
    bool open_writer() {
#ifdef _WIN32
        return false;
#else
        close_map();
        const int fd = ::open(path_, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd < 0) return false;
        if (::ftruncate(fd, sizeof(T)) != 0) { ::close(fd); return false; }
        void* m = ::mmap(nullptr, sizeof(T), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        map_ = static_cast<unsigned char*>(m);
        writer_ = true;
        uint32_t magic = Magic;
        std::memcpy(map_, &magic, 4);
        return true;
    
#endif
    }
    void write(const T& v) {
        if (!map_ || !writer_) return;
        auto* seq = reinterpret_cast<std::atomic<uint32_t>*>(map_ + 4);
        const uint32_t s = seq->load(std::memory_order_relaxed);
        seq->store(s | 1u, std::memory_order_relaxed);  // odd: writing
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(map_ + 8, reinterpret_cast<const unsigned char*>(&v) + 8, sizeof(T) - 8);
        std::atomic_thread_fence(std::memory_order_release);
        seq->store((s | 1u) + 1u, std::memory_order_release);
    }

    // Reader: (re)opens as needed, at most once a second, and notices a writer that recreated the file.
    bool read(T& out) {
        if (!map_ && !try_open_reader()) return false;
        struct stat st {};
        if (::stat(path_, &st) != 0 || st.st_ino != ino_) {
            close_map();
            if (!try_open_reader()) return false;
        }
        uint32_t magic;
        std::memcpy(&magic, map_, 4);
        if (magic != Magic) return false;
        auto* seq = reinterpret_cast<const std::atomic<uint32_t>*>(map_ + 4);
        for (int tries = 0; tries < 8; ++tries) {
            const uint32_t s1 = seq->load(std::memory_order_acquire);
            if (s1 & 1u) continue;
            T tmp;
            std::memcpy(&tmp, map_, sizeof(T));
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq->load(std::memory_order_relaxed) == s1) {
                out = tmp;
                return true;
            }
        }
        return false;
    }

private:
    bool try_open_reader() {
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
        if (::fstat(fd, &st) != 0 || size_t(st.st_size) < sizeof(T)) { ::close(fd); return false; }
        void* m = ::mmap(nullptr, sizeof(T), PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        map_ = static_cast<unsigned char*>(m);
        ino_ = st.st_ino;
        writer_ = false;
        return true;
    
#endif
    }
    void close_map() {
#ifndef _WIN32
        if (map_) ::munmap(map_, sizeof(T));
#endif
        map_ = nullptr;
    }

    const char* path_;
    unsigned char* map_ = nullptr;
    bool writer_ = false;
    ino_t ino_ = 0;
    time_t last_try_ = -1;
};

using TipsShm = Shm<Tips, kTipsMagic>;
using PlanesShm = Shm<Planes, kPlanesMagic>;
constexpr const char* kTipsPath = "/dev/shm/fht-touch-tips";
constexpr const char* kPlanesPath = "/dev/shm/fht-touch-planes";

}  // namespace touch
