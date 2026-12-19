// Trolli hand finder, the parts without ONNX Runtime (so they build and are tested everywhere): the picture going in
// and the boxes coming out. The network is frame-hand-tests train/finder.py: a small CenterNet-style net trained on the
// Frame's own lower cameras (grey, the whole picture squeezed to S x S, S = 384 so far). Output: 6 x S/8 x S/8 =
// hand heat (logit), side (logit, 1 = right hand), log box width, log box height, centre dx, dy (grid cells).
// Both functions mirror finder.py exactly (cv2.resize INTER_AREA to uint8, then /255; finder.decode), so a model
// trained there means the same thing here. tests/test_finder.cpp checks them against numbers from Python.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace fht::finder {

// Ordered: a window asking for more than the setting allows runs as what it allows.
enum class Mode { Off = 0, Shadow = 1, Assist = 2, Replace = 3 };
inline const char* mode_name(Mode m) {
    return m == Mode::Replace ? "replace" : m == Mode::Assist ? "assist" : m == Mode::Shadow ? "shadow" : "off";
}
inline Mode parse_mode(const std::string& s) {  // unknown -> Off
    if (s == "shadow") return Mode::Shadow;
    if (s == "assist") return Mode::Assist;
    if (s == "replace") return Mode::Replace;
    return Mode::Off;
}

// The window file: what it asks for, until when (unix seconds), and the step name (letters, digits, - and _ only).
struct Window {
    Mode mode = Mode::Off;
    double until = 0;
    std::string step;
};
inline bool parse_window(const std::string& text, Window& w) {
    std::istringstream in(text);
    std::string mode;
    double until = 0;
    w = Window{};
    if (!(in >> mode >> until)) return false;
    w.mode = parse_mode(mode);
    w.until = until;
    std::string step;
    in >> step;
    for (char c : step)
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_') w.step += c;
    w.step = w.step.substr(0, 32);
    return w.mode != Mode::Off || mode == "off";  // "off" is a real window too: it switches an always-on finder off
}
// What actually runs. An open window (until in (now, now + max_s]) decides, capped by the setting; an "off" window
// switches the finder off for its time. Without an open window: off, or with trolli_finder_always the setting itself.
inline Mode effective_mode(Mode allowed, const Window& w, bool have_window, double now, double max_s, bool always = false) {
    if (allowed == Mode::Off) return Mode::Off;
    const bool open = have_window && w.until > now && w.until - now <= max_s;
    if (open) return w.mode == Mode::Off ? Mode::Off : std::min(allowed, w.mode);
    return always ? allowed : Mode::Off;
}

struct Box {
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // source image pixels
    float score = 0;                       // hand heat 0-1
    float p_right = 0.5f;                  // 0 = left hand, 1 = right hand
    float cx() const { return 0.5f * (x0 + x1); }
    float cy() const { return 0.5f * (y0 + y1); }
    float long_side() const { return std::max(x1 - x0, y1 - y0); }
    bool contains(float x, float y, float grow = 0) const {
        float gx = grow * (x1 - x0), gy = grow * (y1 - y0);
        return x >= x0 - gx && x <= x1 + gx && y >= y0 - gy && y <= y1 + gy;
    }
};

// One axis of OpenCV's INTER_AREA (computeResizeAreaTab): for each output cell, the source cells it covers and how
// much of each (weights sum to scale = src / dst). Only for shrinking (src >= dst), which is all we need.
struct AreaTab {
    std::vector<int> src, dst;
    std::vector<float> w;
};
inline AreaTab area_tab(int ssize, int dsize) {
    AreaTab t;
    double scale = static_cast<double>(ssize) / dsize;
    for (int dx = 0; dx < dsize; ++dx) {
        double fsx1 = dx * scale, fsx2 = fsx1 + scale;
        double cellw = std::min(scale, ssize - fsx1);
        int sx1 = static_cast<int>(std::ceil(fsx1)), sx2 = static_cast<int>(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        if (sx1 - fsx1 > 1e-3) {
            t.dst.push_back(dx), t.src.push_back(sx1 - 1), t.w.push_back(static_cast<float>((sx1 - fsx1) / cellw));
        }
        for (int sx = sx1; sx < sx2; ++sx) t.dst.push_back(dx), t.src.push_back(sx), t.w.push_back(static_cast<float>(1.0 / cellw));
        if (fsx2 - sx2 > 1e-3)
            t.dst.push_back(dx), t.src.push_back(sx2),
                t.w.push_back(static_cast<float>(std::min(std::min(fsx2 - sx2, 1.0), cellw) / cellw));
    }
    return t;
}

// Grey image (stride in bytes) -> size x size floats 0-1, like cv2.resize(img, (size, size), INTER_AREA) on uint8
// (rounded to whole grey levels, as finder.py's cache was) and / 255. `rows` is scratch space (kept between calls).
inline void resize_area(const uint8_t* src, int /*w: in xt*/, int h, int stride, int size, float* dst, std::vector<float>& rows,
                        const AreaTab& xt, const AreaTab& yt) {
    // Horizontal pass: every source row -> size columns. The table is ordered by output column, so each column is
    // summed in a register and written once (no zero-fill; same summation order as before, so the same floats).
    rows.resize(static_cast<size_t>(h) * size);
    const size_t nk = xt.src.size();
    for (int y = 0; y < h; ++y) {
        const uint8_t* s = src + static_cast<size_t>(y) * stride;
        float* r = rows.data() + static_cast<size_t>(y) * size;
        size_t k = 0;
        while (k < nk) {
            const int d = xt.dst[k];
            float acc = 0.0f;
            for (; k < nk && xt.dst[k] == d; ++k) acc += xt.w[k] * s[xt.src[k]];
            r[d] = acc;
        }
    }
    // Vertical pass, then round like OpenCV's saturate_cast<uchar> (round half to even).
    std::vector<float> acc(static_cast<size_t>(size));
    int cur = -1;
    auto flush = [&](int dy) {
        for (int x = 0; x < size; ++x) {
            float v = std::nearbyint(acc[x]);
            dst[static_cast<size_t>(dy) * size + x] = std::clamp(v, 0.0f, 255.0f) / 255.0f;
        }
    };
    for (size_t k = 0; k < yt.src.size(); ++k) {
        if (yt.dst[k] != cur) {
            if (cur >= 0) flush(cur);
            cur = yt.dst[k];
            std::fill(acc.begin(), acc.end(), 0.0f);
        }
        const float* r = rows.data() + static_cast<size_t>(yt.src[k]) * size;
        float wk = yt.w[k];
        for (int x = 0; x < size; ++x) acc[x] += wk * r[x];
    }
    if (cur >= 0) flush(cur);
}

inline float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// Network output (6 x g x g, one picture) -> boxes in source pixels, best first: local maxima of the heat (3x3) at or
// above `thr`, at most `top` (finder.decode). img_w/img_h: the source picture the S x S input was squeezed from.
inline std::vector<Box> decode(const float* out, int g, float thr, int top, float img_w, float img_h) {
    const size_t n = static_cast<size_t>(g) * g;
    std::vector<float> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = sigmoid(out[i]);
    struct Peak {
        float s;
        int x, y;
    };
    std::vector<Peak> peaks;
    for (int y = 0; y < g; ++y)
        for (int x = 0; x < g; ++x) {
            float v = p[static_cast<size_t>(y) * g + x];
            if (!(v >= thr) || !std::isfinite(out[static_cast<size_t>(y) * g + x])) continue;  // NaN never counts
            bool peak = true;
            for (int dy = -1; dy <= 1 && peak; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    int yy = y + dy, xx = x + dx;
                    if (yy < 0 || yy >= g || xx < 0 || xx >= g) continue;
                    if (p[static_cast<size_t>(yy) * g + xx] > v) {
                        peak = false;
                        break;
                    }
                }
            if (peak) peaks.push_back({v, x, y});
        }
    std::stable_sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) { return a.s > b.s; });
    if (static_cast<int>(peaks.size()) > top) peaks.resize(static_cast<size_t>(top));
    std::vector<Box> res;
    for (const Peak& k : peaks) {
        size_t i = static_cast<size_t>(k.y) * g + k.x;
        float lw = out[2 * n + i], lh = out[3 * n + i], dx = out[4 * n + i], dy = out[5 * n + i];
        if (!std::isfinite(lw) || !std::isfinite(lh) || !std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(out[n + i]))
            continue;
        float cx = k.x + 0.5f + dx, cy = k.y + 0.5f + dy;
        float bw = std::exp(std::min(lw, 6.0f)), bh = std::exp(std::min(lh, 6.0f));
        Box b;
        b.x0 = (cx - bw / 2) / g * img_w;
        b.y0 = (cy - bh / 2) / g * img_h;
        b.x1 = (cx + bw / 2) / g * img_w;
        b.y1 = (cy + bh / 2) / g * img_h;
        b.score = k.s;
        b.p_right = sigmoid(out[n + i]);
        res.push_back(b);
    }
    return res;
}

// Assist safety for boxes that would become new hands (per camera, one call per search of that camera):
//   seen: the box also showed in this camera's previous search (centres closer than half the box's long side, that
//         search at most max_gap_s ago), so one-off flashes never start a hand;
//   still: the box has stayed within still_px of where it first showed for more than still_s, which a real hand
//         almost never does (a pale object at the rim did, Dec 18 false-alarm check).
enum GateFlag : uint8_t { kSeen = 1, kStill = 2 };
struct Gate {
    double max_gap_s = 1.5, still_px = 2, still_s = 5;
    struct Spot {
        float x, y;
        double since, last;
    };
    std::vector<Box> prev;
    double prev_t = -1e9;
    std::vector<Spot> spots;
    std::vector<uint8_t> check(const std::vector<Box>& boxes, double t) {
        std::vector<uint8_t> flags(boxes.size(), 0);
        bool recent = t - prev_t <= max_gap_s && t >= prev_t;
        // a spot not seen within max_gap_s is gone; past 16 spots the longest unseen go first
        spots.erase(std::remove_if(spots.begin(), spots.end(), [&](const Spot& sp) { return t - sp.last > max_gap_s || t < sp.last; }),
                    spots.end());
        for (size_t i = 0; i < boxes.size(); ++i) {
            const Box& b = boxes[i];
            if (recent)
                for (const Box& p : prev)
                    if (std::hypot(p.cx() - b.cx(), p.cy() - b.cy()) < 0.5f * std::max(b.long_side(), p.long_side())) {
                        flags[i] |= kSeen;
                        break;
                    }
            Spot* hit = nullptr;
            for (Spot& sp : spots)
                if (std::hypot(sp.x - b.cx(), sp.y - b.cy()) <= still_px) {
                    hit = &sp;
                    break;
                }
            if (hit) {
                hit->last = t;
                if (t - hit->since > still_s) flags[i] |= kStill;
            } else {
                spots.push_back({b.cx(), b.cy(), t, t});
            }
        }
        while (spots.size() > 16)
            spots.erase(std::min_element(spots.begin(), spots.end(),
                                         [](const Spot& a, const Spot& b) { return a.last < b.last; }));
        prev = boxes;
        prev_t = t;
        return flags;
    }
    // A box over a hand being followed is a hand, whatever it did: its still spot (if any) is dropped, so a hand held
    // very still and then lost can be found again at once.
    void forget(const Box& b) {
        spots.erase(std::remove_if(spots.begin(), spots.end(),
                                   [&](const Spot& sp) { return std::hypot(sp.x - b.cx(), sp.y - b.cy()) <= still_px; }),
                    spots.end());
    }
};

}  // namespace fht::finder
