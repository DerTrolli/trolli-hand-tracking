// Backend time spread for the tracker's 10 s log (measurement only): p50 / p95 of the time each frame set took, plus
// how often each hand was in the sent packets. Lets a before/after test (e.g. image backbone on CPU vs NPU) compare
// more than the 10 s average and maximum. Lock-free: the tracking thread adds, the stats loop takes and clears.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace fht {

class TimeHist {
public:
    static constexpr int kBinUs = 250;     // 0.25 ms bins
    static constexpr int kBins = 400;      // up to 100 ms; slower sets land in the last bin
    void add(int64_t us) {
        int b = us <= 0 ? 0 : static_cast<int>(us / kBinUs);
        if (b >= kBins) b = kBins - 1;
        bins_[static_cast<size_t>(b)].fetch_add(1, std::memory_order_relaxed);
    }
    // Percentiles (0-100) of what was added since the last take, as the upper edge of the bin in ms; clears.
    // n = sets counted. Returns false when nothing was added.
    bool take(double& p50, double& p95, uint64_t& n) {
        std::array<uint32_t, kBins> c{};
        n = 0;
        for (int i = 0; i < kBins; ++i) {
            c[static_cast<size_t>(i)] = bins_[static_cast<size_t>(i)].exchange(0, std::memory_order_relaxed);
            n += c[static_cast<size_t>(i)];
        }
        if (!n) return false;
        p50 = edge(c, n, 0.50);
        p95 = edge(c, n, 0.95);
        return true;
    }

private:
    static double edge(const std::array<uint32_t, kBins>& c, uint64_t n, double q) {
        // smallest bin whose cumulative count reaches q of n (nearest-rank)
        uint64_t need = static_cast<uint64_t>(q * static_cast<double>(n) + 0.999999);
        if (need < 1) need = 1;
        uint64_t sum = 0;
        for (int i = 0; i < kBins; ++i) {
            sum += c[static_cast<size_t>(i)];
            if (sum >= need) return (i + 1) * kBinUs / 1000.0;
        }
        return kBins * kBinUs / 1000.0;
    }
    std::array<std::atomic<uint32_t>, kBins> bins_{};
};

// Share of sent packets that carried each hand, since the last take.
class HandShare {
public:
    void add(bool left, bool right) {
        packets_.fetch_add(1, std::memory_order_relaxed);
        if (left) left_.fetch_add(1, std::memory_order_relaxed);
        if (right) right_.fetch_add(1, std::memory_order_relaxed);
    }
    std::string take() {
        uint64_t p = packets_.exchange(0), l = left_.exchange(0), r = right_.exchange(0);
        if (!p) return "";
        char b[96];
        std::snprintf(b, sizeof b, "left %.0f%%, right %.0f%% of %llu packets", 100.0 * l / p, 100.0 * r / p,
                      static_cast<unsigned long long>(p));
        return b;
    }

private:
    std::atomic<uint64_t> packets_{0}, left_{0}, right_{0};
};

}  // namespace fht
