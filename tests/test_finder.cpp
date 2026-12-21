// Trolli hand finder (patch 0007), the parts without ONNX Runtime: picture squeeze vs OpenCV, decode vs
// train/finder.py, the time window. Data: frame-hand-tests umeframe/finder/gen_testdata.py (copied to tests/data/finder).
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "backends/finder/finder_core.h"

using namespace fht::finder;

static int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

template <class T>
static std::vector<T> read_file(const std::string& name) {
    std::ifstream f(std::string(FHT_FINDER_DATA) + "/" + name, std::ios::binary | std::ios::ate);
    if (!f) {
        std::printf("FAIL: missing test data %s (run umeframe/finder/gen_testdata.py)\n", name.c_str());
        ++failures;
        return {};
    }
    std::vector<T> v(static_cast<size_t>(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    return v;
}

static std::vector<std::vector<double>> read_boxes(const std::string& name) {
    std::ifstream f(std::string(FHT_FINDER_DATA) + "/" + name);
    std::vector<std::vector<double>> r;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::vector<double> b;
        double v;
        while (in >> v) b.push_back(v);
        if (b.size() == 6) r.push_back(b);
    }
    return r;
}

static void test_squeeze(int w, int h, int s, int stride_pad) {
    std::vector<uint8_t> pic = read_file<uint8_t>("pic_" + std::to_string(w) + "x" + std::to_string(h) + ".raw");
    std::vector<uint8_t> want = read_file<uint8_t>("squeeze_" + std::to_string(w) + "x" + std::to_string(h) + "_" + std::to_string(s) + ".u8");
    if (pic.size() != static_cast<size_t>(w) * h || want.size() != static_cast<size_t>(s) * s) {
        CHECK(false);
        return;
    }
    // Same picture with padding at the end of every row (camera buffers have a stride).
    int stride = w + stride_pad;
    std::vector<uint8_t> padded(static_cast<size_t>(stride) * h, 77);
    for (int y = 0; y < h; ++y) std::copy_n(pic.data() + static_cast<size_t>(y) * w, w, padded.data() + static_cast<size_t>(y) * stride);
    std::vector<float> got(static_cast<size_t>(s) * s), rows;
    resize_area(padded.data(), w, h, stride, s, got.data(), rows, area_tab(w, s), area_tab(h, s));
    int worst = 0, off = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        int d = std::abs(static_cast<int>(std::lround(got[i] * 255)) - want[i]);
        worst = std::max(worst, d);
        off += d > 0;
    }
    std::printf("squeeze %dx%d -> %d (stride +%d): %d of %zu pixels differ from OpenCV, by at most %d\n", w, h, s, stride_pad,
                off, got.size(), worst);
    CHECK(worst <= 1);
    CHECK(off * 1000 <= static_cast<int>(got.size()));  // rounding ties only: under 0.1% of pixels
}

static void test_decode() {
    std::vector<float> out = read_file<float>("decode_out.f32");
    auto want = read_boxes("decode.txt");
    if (out.size() != 6u * 48 * 48) {
        CHECK(false);
        return;
    }
    auto got = decode(out.data(), 48, 0.3f, 4, 1056, 1024);
    CHECK(got.size() == want.size());
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
        const Box& b = got[i];
        double d[6] = {b.x0, b.y0, b.x1, b.y1, b.score, b.p_right};
        for (int k = 0; k < 6; ++k) CHECK(std::fabs(d[k] - want[i][static_cast<size_t>(k)]) < (k < 4 ? 0.05 : 1e-4));
    }
    std::printf("decode: %zu boxes, Python %zu\n", got.size(), want.size());
    // Nothing above the threshold: nothing found.
    std::vector<float> quiet(6u * 48 * 48, -8.0f);
    CHECK(decode(quiet.data(), 48, 0.3f, 4, 1056, 1024).empty());
    // A plateau of two equal neighbours: both are maxima (as with torch's max_pool == p), best first stays stable.
    quiet[5 * 48 + 5] = quiet[5 * 48 + 6] = 2.0f;
    CHECK(decode(quiet.data(), 48, 0.3f, 4, 1056, 1024).size() == 2);
    // top caps the count
    for (int k = 0; k < 10; ++k) quiet[static_cast<size_t>(40 * 48 + 4 * k)] = 1.0f + k * 0.1f;
    auto capped = decode(quiet.data(), 48, 0.3f, 4, 1056, 1024);
    CHECK(capped.size() == 4);
    CHECK(capped.size() == 4 && capped[0].score >= capped[3].score);
    // Box maths: centre cell (10, 20), size e^1 cells, offset (0.25, -0.25), side logit 2 -> right
    std::vector<float> one(6u * 48 * 48, -8.0f);
    size_t n = 48 * 48, i = 20 * 48 + 10;
    one[i] = 3.0f;
    one[n + i] = 2.0f;
    one[2 * n + i] = one[3 * n + i] = 1.0f;
    one[4 * n + i] = 0.25f;
    one[5 * n + i] = -0.25f;
    auto b = decode(one.data(), 48, 0.3f, 4, 480, 480);
    CHECK(b.size() == 1);
    if (b.size() == 1) {
        double cx = (10 + 0.5 + 0.25) * 10, cy = (20 + 0.5 - 0.25) * 10, half = std::exp(1.0) / 2 * 10;
        CHECK(std::fabs(b[0].cx() - cx) < 1e-3 && std::fabs(b[0].cy() - cy) < 1e-3);
        CHECK(std::fabs((b[0].x1 - b[0].x0) / 2 - half) < 1e-3);
        CHECK(b[0].p_right > 0.85f);
        CHECK(b[0].contains(b[0].x1 + 1, b[0].cy(), 0.15f) && !b[0].contains(b[0].x1 + 20, b[0].cy(), 0.15f));
    }
    // NaN in the output never becomes a box
    std::vector<float> bad = one;
    bad[i] = std::nanf("");
    CHECK(decode(bad.data(), 48, 0.3f, 4, 480, 480).empty());
    bad = one;
    bad[2 * n + i] = std::nanf("");
    CHECK(decode(bad.data(), 48, 0.3f, 4, 480, 480).empty());
    // huge log sizes are capped at e^6 cells like finder.decode
    one[2 * n + i] = 50.0f;
    b = decode(one.data(), 48, 0.3f, 4, 480, 480);
    CHECK(b.size() == 1 && std::fabs((b[0].x1 - b[0].x0) - std::exp(6.0) * 10) < 0.1);
}

static void test_window() {
    Window w;
    CHECK(parse_window("shadow 1000 right", w) && w.mode == Mode::Shadow && w.until == 1000 && w.step == "right");
    CHECK(parse_window("assist 1000.5", w) && w.mode == Mode::Assist && w.step.empty());
    CHECK(parse_window("off 1000", w) && w.mode == Mode::Off);  // a real window: switches an always-on finder off
    CHECK(!parse_window("bogus 1000", w));
    CHECK(!parse_window("", w));
    CHECK(!parse_window("shadow soon", w));
    CHECK(parse_window("shadow 5 ri\"ght;$(x)", w) && w.step == "rightx");
    CHECK(parse_window("shadow 5 " + std::string(80, 'a'), w) && w.step.size() == 32);
    Window open{Mode::Assist, 1030, "x"};
    CHECK(effective_mode(Mode::Off, open, true, 1000, 120) == Mode::Off);         // setting off: never
    CHECK(effective_mode(Mode::Shadow, open, true, 1000, 120) == Mode::Shadow);   // capped by the setting
    CHECK(effective_mode(Mode::Assist, open, true, 1000, 120) == Mode::Assist);
    CHECK(effective_mode(Mode::Assist, open, false, 1000, 120) == Mode::Off);     // no file
    CHECK(effective_mode(Mode::Assist, open, true, 1030, 120) == Mode::Off);      // closed at "until"
    CHECK(effective_mode(Mode::Assist, open, true, 1031, 120) == Mode::Off);
    CHECK(effective_mode(Mode::Assist, open, true, 800, 120) == Mode::Off);       // too far ahead: refused
    CHECK(effective_mode(Mode::Assist, open, true, 910, 120) == Mode::Assist);
    Window shadow{Mode::Shadow, 1030, ""};
    CHECK(effective_mode(Mode::Assist, shadow, true, 1000, 120) == Mode::Shadow);
    CHECK(parse_mode("assist") == Mode::Assist && parse_mode("Shadow") == Mode::Off && parse_mode("") == Mode::Off);
    // replace: the strongest mode; capped by what the setting allows.
    Window rep{Mode::Replace, 1030, "only"};
    CHECK(parse_mode("replace") == Mode::Replace && std::string(mode_name(Mode::Replace)) == "replace");
    CHECK(parse_window("replace 1000.5 only_left", w) && w.mode == Mode::Replace && w.step == "only_left");
    CHECK(effective_mode(Mode::Replace, rep, true, 1000, 120) == Mode::Replace);
    CHECK(effective_mode(Mode::Assist, rep, true, 1000, 120) == Mode::Assist);
    CHECK(effective_mode(Mode::Shadow, rep, true, 1000, 120) == Mode::Shadow);
    CHECK(effective_mode(Mode::Replace, open, true, 1000, 120) == Mode::Assist);
    // trolli_finder_always: no window -> the setting; an open window still decides; setting off stays off.
    Window none{}, off{Mode::Off, 1030, "base"};
    CHECK(effective_mode(Mode::Replace, none, false, 1000, 120, true) == Mode::Replace);
    CHECK(effective_mode(Mode::Replace, rep, true, 1031, 120, true) == Mode::Replace);   // window over: back to the setting
    CHECK(effective_mode(Mode::Replace, rep, true, 800, 120, true) == Mode::Replace);    // window too far ahead: ignored
    CHECK(effective_mode(Mode::Replace, shadow, true, 1000, 120, true) == Mode::Shadow); // a test steps it down
    CHECK(effective_mode(Mode::Replace, off, true, 1000, 120, true) == Mode::Off);       // an off window switches it off
    CHECK(effective_mode(Mode::Replace, off, true, 1031, 120, true) == Mode::Replace);
    CHECK(effective_mode(Mode::Off, none, false, 1000, 120, true) == Mode::Off);
    CHECK(effective_mode(Mode::Replace, off, true, 1000, 120) == Mode::Off);             // not always: as before
    CHECK(effective_mode(Mode::Replace, none, false, 1000, 120) == Mode::Off);
}

static Box box_at(float cx, float cy, float side) {
    Box b;
    b.x0 = cx - side / 2, b.x1 = cx + side / 2, b.y0 = cy - side / 2, b.y1 = cy + side / 2, b.score = 0.9f;
    return b;
}

static void test_gate() {
    // A hand moving across the picture: seen from the 2nd search on, never still.
    Gate g;
    for (int i = 0; i < 30; ++i) {
        auto f = g.check({box_at(200 + 6.0f * i, 300, 120)}, 0.25 * i);
        CHECK((f[0] & kSeen) == (i > 0 ? kSeen : 0));
        CHECK(!(f[0] & kStill));
    }
    // One-off flash after a gap: not seen.
    CHECK(g.check({box_at(800, 600, 100)}, 20.0)[0] == 0);
    // A box that jumps far between searches: not seen.
    Gate j;
    j.check({box_at(100, 100, 80)}, 0);
    CHECK(!(j.check({box_at(400, 400, 80)}, 0.25)[0] & kSeen));
    // A still object at the rim (1 px jitter): seen, and still once past 5 s.
    Gate s;
    uint8_t last = 0;
    bool still_early = false;
    for (int i = 0; i <= 28; ++i) {
        double t = 0.25 * i;
        last = s.check({box_at(1000 + (i % 2), 700 - (i % 3 == 0), 90)}, t)[0];
        if (t <= 5.0 && (last & kStill)) still_early = true;
    }
    CHECK(!still_early);
    CHECK((last & kStill) && (last & kSeen));
    // ...and it stays ignored while a moving hand next to it isn't.
    auto two = s.check({box_at(1000, 700, 90), box_at(500, 500, 120)}, 7.25);
    CHECK((two[0] & kStill) && !(two[1] & kStill));
    // A gap longer than max_gap_s forgets the still spot.
    CHECK(!(s.check({box_at(1000, 700, 90)}, 10.0)[0] & kStill));
    // A followed hand's spot is forgotten: the same place isn't still right after.
    s.forget(box_at(1000, 700, 90));
    s.check({box_at(1000, 700, 90)}, 10.25);
    CHECK(!(s.check({box_at(1000, 700, 90)}, 10.5)[0] & kStill));
    // Other settings: 10 px / 1 s.
    Gate q;
    q.still_px = 10, q.still_s = 1;
    uint8_t lq = 0;
    for (int i = 0; i <= 6; ++i) lq = q.check({box_at(300 + (i % 2) * 8, 300, 80)}, 0.25 * i)[0];
    CHECK(lq & kStill);
    // Hundreds of moving boxes never grow the list past 16.
    Gate m;
    for (int i = 0; i < 500; ++i) m.check({box_at(10.0f * (i % 90), 5.0f * (i % 7), 50)}, 0.01 * i);
    CHECK(m.spots.size() <= 16);
}

int main() {
    test_squeeze(1056, 1024, 384, 0);
    test_squeeze(1056, 1024, 384, 64);
    test_squeeze(640, 480, 384, 0);
    test_squeeze(1056, 1024, 64, 32);
    test_squeeze(640, 480, 64, 0);
    test_decode();
    test_window();
    test_gate();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all finder tests passed\n");
    return 0;
}
