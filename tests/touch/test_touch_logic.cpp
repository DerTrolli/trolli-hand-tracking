// Tests for touch_logic.h and touch_shm.h. Build and run from the repo root:
//   g++ -std=c++20 -Wall -Wextra -Werror -I touch touch/test_touch_logic.cpp -o /tmp/test_touch_logic && /tmp/test_touch_logic
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "touch_logic.h"
#include "touch_shm.h"

using namespace touch;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) {                                                              \
            ++g_fail;                                                               \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
        }                                                                           \
    } while (0)

// The panel: point (0,1.2,-1), normal +z (toward the user), up +y, so right = +x and depth = z + 1.
static constexpr Vec3 kPoint{0, 1.2f, -1.0f};
static constexpr float kHz = 90.0f;

struct Frame {
    double t;
    Output o;
    Vec3 tip;
};
struct Run {
    std::vector<Frame> f;
    int clicks() const {  // rising edges of click
        int n = 0;
        bool prev = false;
        for (auto& x : f) {
            if (x.o.click && !prev) ++n;
            prev = x.o.click;
        }
        return n;
    }
    bool saw(State s) const {
        for (auto& x : f)
            if (x.o.state == s) return true;
        return false;
    }
};

// A scripted finger: tip(t) with depth d (m, in front of the panel) and in-plane x, y.
struct Pose3 {
    float x, y, d;
};
struct Sim {
    Toucher tc;
    std::mt19937 rng{12345};
    float jitter_sigma = 0;  // metres, on depth only
    std::function<bool(double)> tracked = [](double) { return true; };
    std::function<bool(double)> extended = [](double) { return true; };
    std::function<bool(double)> plane_fresh = [](double) { return true; };  // does touchd refresh the plane now
    double plane_t = -1e9;
    std::function<bool(double)> pinch_only = [](double) { return false; };  // (beta 6) touchd's pinch-only flag

    Run run(double dur, const std::function<Pose3(double)>& path) {
        Run r;
        std::normal_distribution<float> g(0.0f, 1.0f);
        const int n = int(dur * kHz);
        for (int i = 0; i <= n; ++i) {
            const double t = 10.0 + i / double(kHz);  // not 0: stale plane_t must work
            const double s = t - 10.0;
            Pose3 p = path(s);
            if (jitter_sigma > 0) p.d += g(rng) * jitter_sigma;
            Input in;
            in.t = t;
            in.tracked = tracked(s);
            in.extended = extended(s);
            in.tip = {p.x, kPoint.y + p.y, kPoint.z + p.d};
            if (plane_fresh(s)) plane_t = t;
            in.plane_valid = true;
            in.plane_point = kPoint;
            in.plane_normal = {0, 0, 1};
            in.plane_up = {0, 1, 0};
            in.plane_t = plane_t;
            in.pinch_only = pinch_only(s);
            r.f.push_back({s, tc.update(in), in.tip});
        }
        return r;
    }
};

static float smooth(float a, float b, double t, double t0, double t1) {
    if (t <= t0) return a;
    if (t >= t1) return b;
    const float k = float((t - t0) / (t1 - t0));
    return a + (b - a) * k * k * (3 - 2 * k);
}

// Approach from 15 cm (the edge of the hover zone) to depth `d_press`, 0.3 s in.
static float approach(double t, float d_press) { return smooth(0.15f, d_press, t, 0.0, 0.3); }

// A tap: hover at 12 cm, in to d_min by ts+0.25, pulled back to 12 cm by ts+0.4.
static float tap_depth(double t, double ts, float d_min) {
    return t < ts + 0.25 ? smooth(0.12f, d_min, t, ts, ts + 0.25) : smooth(d_min, 0.12f, t, ts + 0.25, ts + 0.40);
}

static Vec3 laser_target(const Output& o, const Toucher& tc) { return o.laser_origin + o.laser_dir * tc.p.laser_back_m; }

static void test_tap() {
    std::puts("tap: approach + pull-back, click at the aim point, for d_min -4 mm .. 55 mm");
    for (float dmin : {-0.004f, 0.0f, 0.02f, 0.032f, 0.045f, 0.055f}) {
        Sim s;
        auto r = s.run(1.0, [dmin](double t) { return Pose3{0.10f, 0.05f, tap_depth(t, 0.2, dmin)}; });
        CHECK(r.clicks() == 1);
        CHECK(!r.saw(State::Scroll) && !r.saw(State::Hold));
        int frames = 0;
        Vec3 first{};
        bool have = false;
        for (auto& x : r.f)
            if (x.o.click) {
                ++frames;
                const Vec3 tgt = laser_target(x.o, s.tc);
                if (!have) { first = tgt; have = true; }
                CHECK(length(tgt - first) < 1e-5f);                       // frozen during the click
                CHECK(std::fabs(tgt.z - kPoint.z) < 1e-4f);               // on the plane
                CHECK(std::fabs(tgt.x - 0.10f) < 1e-4f && std::fabs(tgt.y - (kPoint.y + 0.05f)) < 1e-4f);  // under the finger
                CHECK(x.o.engaged && std::fabs(x.o.laser_dir.z + 1.0f) < 1e-6f);
                // The click only starts with the pull-back (or the zone exit), never on the way in.
                CHECK(x.tip.z - kPoint.z > std::min(dmin + s.tc.p.pull_m, s.tc.p.release_m) - 1e-4f);
            }
        CHECK(frames >= 5 && frames <= 6);  // click_s 60 ms at 90 Hz
        CHECK(r.f.back().o.state == State::Hover);  // 12 cm is inside the hover zone
        CHECK(r.f.back().o.engaged);
    }
    // Three taps a second apart: three clicks.
    Sim s;
    auto r = s.run(3.0, [](double t) { return Pose3{0.0f, 0.0f, tap_depth(t, std::floor(t) + 0.2, 0.03f)}; });
    CHECK(r.clicks() == 3);
}

// No click that is a tap's: every click frame is a Scroll (drag) or Hold frame, never Contact.
static bool no_tap_click(const Run& r) {
    for (auto& x : r.f)
        if (x.o.click && x.o.state != State::Scroll && x.o.state != State::Hold) return false;
    return true;
}

static void test_tap_rejects() {
    std::puts("not a tap: too slow, wandering, never pulled back");
    {   // in the zone for 1.2 s, then pulled back: too slow for a tap, and 5 cm is too shallow for a hold. No click.
        Sim s;
        auto r = s.run(2.5, [](double t) { return Pose3{0, 0, t < 0.3 ? approach(t, 0.05f) : (t < 1.5 ? 0.05f : smooth(0.05f, 0.2f, t, 1.5, 1.7))}; });
        CHECK(r.clicks() == 0 && !r.saw(State::Hold));
    }
    {   // pushing in and wandering 6 cm sideways in the zone: a scroll, not a tap
        Sim s;
        auto r = s.run(1.5, [](double t) {
            return Pose3{smooth(0.0f, 0.06f, t, 0.35, 0.55), 0.0f, t < 0.3 ? approach(t, 0.02f) : (t < 0.7 ? 0.02f : smooth(0.02f, 0.2f, t, 0.7, 0.85))};
        });
        CHECK(r.saw(State::Scroll));
        CHECK(no_tap_click(r));  // drag mode: the drag's click is fine, a tap's is not
        Sim st;
        st.tc.p.scroll_mode = ScrollMode::Stick;
        auto rs = st.run(1.5, [](double t) {
            return Pose3{smooth(0.0f, 0.06f, t, 0.35, 0.55), 0.0f, t < 0.3 ? approach(t, 0.02f) : (t < 0.7 ? 0.02f : smooth(0.02f, 0.2f, t, 0.7, 0.85))};
        });
        CHECK(rs.clicks() == 0 && rs.saw(State::Scroll));
    }
    {   // arrives and stays at 5 cm (above hold_m): after tap_max_s the press is dropped, never a click
        Sim s;
        auto r = s.run(3.0, [](double t) { return Pose3{0, 0, t < 0.3 ? approach(t, 0.05f) : 0.05f}; });
        CHECK(r.clicks() == 0 && !r.saw(State::Hold) && !r.saw(State::Scroll));
        CHECK(r.f.back().o.state == State::Hover);
    }
}

static void test_no_false_taps() {
    std::puts("negatives: rest, slow drift, moving away, jitter, passing sideways");
    {   // finger resting at 4 cm for 3 s (it was there from the start): nothing, not even a Contact
        Sim s;
        auto r = s.run(3.0, [](double) { return Pose3{0, 0, 0.04f}; });
        CHECK(r.clicks() == 0 && !r.saw(State::Contact) && !r.saw(State::Hold));
        CHECK(r.f.back().o.state == State::Hover);
        // With jitter too.
        for (unsigned seed : {1u, 2u, 3u}) {
            Sim j;
            j.rng.seed(seed);
            j.jitter_sigma = 0.0015f;  // 2 sigma = 3 mm
            auto rj = j.run(3.0, [](double) { return Pose3{0, 0, 0.03f}; });
            CHECK(rj.clicks() == 0 && !rj.saw(State::Contact));
        }
    }
    {   // a slow drift toward the panel: 15 cm to -2 cm in 8 s (about 2 cm/s)
        Sim s;
        auto r = s.run(8.0, [](double t) { return Pose3{0, 0, 0.15f - 0.17f * float(t / 8.0)}; });
        CHECK(r.clicks() == 0 && !r.saw(State::Contact));
        // ... even a faster one that never falls approach_m (3 cm) within 0.4 s: 6 cm/s
        Sim s2;
        auto r2 = s2.run(3.0, [](double t) { return Pose3{0, 0, 0.15f - 0.06f * float(t)}; });
        CHECK(r2.clicks() == 0 && !r2.saw(State::Contact));
    }
    {   // the hand moving away from a rest position at 5 cm
        Sim s;
        auto r = s.run(3.0, [](double t) { return Pose3{0, 0, t < 1.0 ? 0.05f : smooth(0.05f, 0.30f, t, 1.0, 1.6)}; });
        CHECK(r.clicks() == 0 && !r.saw(State::Contact));
    }
    {   // passing sideways through the zone at speed (1.3 m/s at 4 cm), no approach: nothing
        Sim s;
        auto r = s.run(1.0, [](double t) { return Pose3{smooth(-0.2f, 0.2f, t, 0.3, 0.6), 0, 0.04f}; });
        CHECK(r.clicks() == 0 && !r.saw(State::Contact) && !r.saw(State::Scroll));
        // ... and with a diagonal arrival into the zone at the same time: scroll or nothing, never a tap
        Sim s2;
        auto r2 = s2.run(1.5, [](double t) {
            return Pose3{smooth(-0.2f, 0.2f, t, 0.3, 0.6), 0, t < 0.5 ? smooth(0.15f, 0.04f, t, 0.3, 0.5) : (t < 0.8 ? 0.04f : smooth(0.04f, 0.2f, t, 0.8, 0.95))};
        });
        CHECK(no_tap_click(r2));
    }
    {   // arrives at 4 cm and rests 3 s: no click for the arrival; a hold only if depth < hold_m (here 3 cm)
        Sim s;
        auto r = s.run(3.0, [](double t) { return Pose3{0, 0, t < 0.3 ? approach(t, 0.03f) : 0.03f}; });
        CHECK(r.clicks() <= 1);
        for (auto& x : r.f)
            if (x.o.click) CHECK(x.o.state == State::Hold);
    }
}

static void test_hover_jitter() {
    std::puts("hover with 3 mm depth jitter at 10 cm");
    Sim s;
    s.jitter_sigma = 0.0015f;  // 2 sigma = 3 mm
    auto r = s.run(2.0, [](double t) { return Pose3{0.0f, 0.0f, t < 0.2 ? smooth(0.2f, 0.10f, t, 0, 0.2) : 0.10f}; });
    CHECK(r.clicks() == 0);
    CHECK(!r.saw(State::Contact) && !r.saw(State::Hold));
    CHECK(r.f.back().o.state == State::Hover);
}

static void test_surface_jitter() {
    std::puts("jitter +-4 mm (sigma 2 mm) with the finger resting on the surface");
    // Arrives at the surface and rests: that is a press that becomes ONE hold (one click edge) after hold_s; the 2.5 cm
    // pull-back needed to release is far out of reach of the jitter, so never a stream of taps.
    for (unsigned seed : {1u, 2u, 3u, 4u, 5u}) {
        Sim s;
        s.rng.seed(seed);
        s.jitter_sigma = 0.002f;
        auto r = s.run(3.0, [](double t) { return Pose3{0, 0, t < 0.3 ? smooth(0.15f, 0.0f, t, 0, 0.3) : 0.0f}; });
        CHECK(r.clicks() == 1);
        bool prev = false;
        int falls = 0;
        for (auto& x : r.f) {
            if (prev && !x.o.click) ++falls;
            prev = x.o.click;
        }
        CHECK(falls == 0);
    }
}

static void test_swipe() {
    std::puts("stick mode: swipe down 10 cm in 0.25 s at 2 cm depth, then pull back: scroll + fling");
    Sim s;
    s.tc.p.scroll_mode = ScrollMode::Stick;
    auto r = s.run(3.0, [](double t) {
        const float y = smooth(0.0f, -0.10f, t, 0.5, 0.75);
        const float d = t < 0.4 ? approach(t, 0.02f) : (t < 0.8 ? 0.02f : smooth(0.02f, 0.09f, t, 0.8, 0.85));
        return Pose3{0.0f, y, d};
    });
    CHECK(r.clicks() == 0);
    CHECK(r.saw(State::Scroll));
    CHECK(r.saw(State::Fling));
    float max_y = -2, max_ax = 0;
    Vec3 first{};
    bool have = false;
    for (auto& x : r.f) {
        if (x.o.state == State::Scroll) {
            max_y = std::max(max_y, x.o.stick_y);
            max_ax = std::max(max_ax, std::fabs(x.o.stick_x));
            CHECK(x.o.stick_active && x.o.engaged);
            CHECK(!x.o.click);
            const Vec3 tgt = laser_target(x.o, s.tc);
            if (!have) { first = tgt; have = true; }
            CHECK(length(tgt - first) < 1e-5f);  // laser frozen at p0 while scrolling
        }
    }
    CHECK(max_y > 0.5f && max_y <= 1.0f);  // natural: finger down -> stick y > 0
    CHECK(max_ax < 0.05f);
    // Fling: stick_active, decaying monotonically, ends at 0 / inactive.
    float prev = 2;
    bool fl_ok = true;
    int fl = 0;
    for (auto& x : r.f)
        if (x.o.state == State::Fling) {
            ++fl;
            if (x.o.stick_y > prev + 1e-6f) fl_ok = false;
            prev = x.o.stick_y;
            CHECK(x.o.stick_active);
        }
    CHECK(fl_ok && fl > 20);
    CHECK(!r.f.back().o.stick_active && r.f.back().o.stick_y == 0.0f);
    // A lift beyond the hover zone ends the laser override (the stick keeps running):
    Sim s2;
    s2.tc.p.scroll_mode = ScrollMode::Stick;
    auto r2 = s2.run(2.0, [](double t) {
        const float y = smooth(0.0f, -0.10f, t, 0.5, 0.75);
        const float d = t < 0.4 ? approach(t, 0.02f) : (t < 0.8 ? 0.02f : smooth(0.02f, 0.25f, t, 0.8, 0.85));
        return Pose3{0.0f, y, d};
    });
    bool saw_fling_free = false;
    for (auto& x : r2.f)
        if (x.o.state == State::Fling && !x.o.engaged && x.o.stick_active) saw_fling_free = true;
    CHECK(saw_fling_free);
    CHECK(r2.clicks() == 0);
    // Un-natural sign flips y.
    Sim s3;
    s3.tc.p.scroll_mode = ScrollMode::Stick;
    s3.tc.p.scroll_natural = false;
    auto r3 = s3.run(1.0, [](double t) {
        const float y = smooth(0.0f, -0.10f, t, 0.5, 0.75);
        return Pose3{0.0f, y, t < 0.4 ? approach(t, 0.02f) : 0.02f};
    });
    float min_y = 2;
    for (auto& x : r3.f)
        if (x.o.state == State::Scroll) min_y = std::min(min_y, x.o.stick_y);
    CHECK(min_y < -0.5f);
    // Right swipe (finger right): natural -> stick x < 0.
    Sim s4;
    s4.tc.p.scroll_mode = ScrollMode::Stick;
    auto r4 = s4.run(1.0, [](double t) {
        return Pose3{smooth(0.0f, 0.10f, t, 0.5, 0.75), 0.0f, t < 0.4 ? approach(t, 0.02f) : 0.02f};
    });
    float min_x = 2;
    for (auto& x : r4.f)
        if (x.o.state == State::Scroll) min_x = std::min(min_x, x.o.stick_x);
    CHECK(min_x < -0.5f);
    // A scroll also ends when the finger leaves the zone (depth > release_m) without the 4 cm pull-back: d_min 5 cm.
    Sim s5;
    s5.tc.p.scroll_mode = ScrollMode::Stick;
    auto r5 = s5.run(2.0, [](double t) {
        const float y = smooth(0.0f, -0.10f, t, 0.5, 1.0);
        return Pose3{0.0f, y, t < 0.4 ? approach(t, 0.05f) : (t < 0.9 ? 0.05f : smooth(0.05f, 0.09f, t, 0.9, 0.95))};
    });
    CHECK(r5.saw(State::Scroll) && r5.saw(State::Fling) && r5.clicks() == 0);
}

static void test_hold_drag() {
    std::puts("press and hold, then drag, then pull back");
    Sim s;
    auto r = s.run(2.0, [](double t) {
        const float x = smooth(0.0f, 0.06f, t, 1.2, 1.5);
        const float d = t < 0.3 ? approach(t, 0.02f) : (t < 1.7 ? 0.02f : smooth(0.02f, 0.10f, t, 1.7, 1.8));
        return Pose3{x, 0.0f, d};
    });
    CHECK(r.clicks() == 1);
    CHECK(r.saw(State::Hold));
    CHECK(!r.saw(State::Scroll));
    double click_t = -1, rel_t = -1;
    bool prev = false;
    for (auto& x : r.f) {
        if (x.o.click && !prev) click_t = x.t;
        if (!x.o.click && prev) rel_t = x.t;
        prev = x.o.click;
    }
    CHECK(click_t > 0.8 && click_t < 1.0);  // still from ~0.28 s + 0.6 s hold_s
    CHECK(rel_t > 1.7 && rel_t < 1.8);      // released on the pull-back (d_min + 2.5 cm)
    // The laser follows the finger during the drag.
    for (auto& x : r.f)
        if (x.o.state == State::Hold && x.t > 1.55) CHECK(std::fabs(laser_target(x.o, s.tc).x - x.tip.x) < 1e-4f);
    CHECK(!r.f.back().o.click);
}

static void test_stale_plane() {
    std::puts("stale plane mid-contact");
    Sim s;
    s.plane_fresh = [](double t) { return t < 0.5; };  // touchd stops refreshing at 0.5 s
    auto r = s.run(1.5, [](double t) { return Pose3{0, 0, t < 0.3 ? approach(t, 0.02f) : 0.02f}; });
    CHECK(r.clicks() == 0);
    CHECK(r.saw(State::Contact));
    CHECK(r.f.back().o.state == State::Idle && !r.f.back().o.engaged);
    // Released shortly after the plane went stale (0.5 s + 0.2 s max age).
    for (auto& x : r.f)
        if (x.t > 0.72) CHECK(x.o.state == State::Idle);
    // The same through a tap: plane goes stale just as the finger lifts -> no click.
    Sim s2;
    s2.plane_fresh = [](double t) { return t < 0.2; };
    auto r2 = s2.run(1.5, [](double t) { return Pose3{0, 0, tap_depth(t, 0.2, 0.02f)}; });
    CHECK(r2.clicks() == 0);
    // Plane comes back while the finger is still in the zone: no re-press (no fresh approach), no click.
    Sim s3;
    s3.plane_fresh = [](double t) { return t < 0.5 || t > 1.0; };
    auto r3 = s3.run(1.5, [](double t) { return Pose3{0, 0, t < 0.3 ? approach(t, 0.02f) : 0.02f}; });
    CHECK(r3.clicks() == 0);
    CHECK(r3.f.back().o.state == State::Hover);
}

static void test_tracking_lost() {
    std::puts("tracking lost");
    Sim s;  // lost at 0.45 s during Contact, back at 0.6 s with the finger lifting
    s.tracked = [](double t) { return !(t >= 0.45 && t < 0.6); };
    auto r = s.run(1.2, [](double t) { return Pose3{0, 0, t < 0.3 ? approach(t, 0.02f) : (t < 0.6 ? 0.02f : smooth(0.02f, 0.2f, t, 0.6, 0.7))}; });
    CHECK(r.clicks() == 0);
    // Lost during Hold: the click must be released at once, and it does not come back by itself.
    Sim s2;
    s2.tracked = [](double t) { return !(t >= 1.4 && t < 1.6); };
    auto r2 = s2.run(2.2, [](double t) { return Pose3{0, 0, t < 0.3 ? approach(t, 0.02f) : 0.02f}; });
    CHECK(r2.clicks() == 1);
    for (auto& x : r2.f)
        if (x.t >= 1.4 && x.t < 1.6) {  // (beta 6c: the laser lingers at the released click for linger_s, then lets go)
            CHECK(!x.o.click && x.o.state == State::Idle);
            if (x.t >= 1.4 + s2.tc.p.linger_s + 0.02) CHECK(!x.o.engaged);
        }
    // Lost during a tap's click: the click ends, no second one.
    Sim s0;
    auto r0 = s0.run(1.0, [](double t) { return Pose3{0, 0, tap_depth(t, 0.2, 0.02f)}; });
    double tc = -1;
    for (auto& x : r0.f)
        if (x.o.click) { tc = x.t; break; }
    CHECK(tc > 0);
    Sim s3;
    s3.tracked = [tc](double t) { return !(t >= tc + 0.02 && t < tc + 0.2); };
    auto r3 = s3.run(1.0, [](double t) { return Pose3{0, 0, tap_depth(t, 0.2, 0.02f)}; });
    CHECK(r3.clicks() <= 1);
    for (auto& x : r3.f)
        if (x.t >= tc + 0.02 && x.t < tc + 0.2) CHECK(!x.o.click);
    // Disabled: Off.
    Toucher t;
    Input in;
    in.enabled = false;
    CHECK(t.update(in).state == State::Off);
}

static void test_drift() {
    std::puts("slow in-plane drift under the slop during a press: still a tap");
    Sim s;
    auto r = s.run(1.2, [](double t) { return Pose3{smooth(0.0f, 0.015f, t, 0.3, 0.55), 0, tap_depth(t, 0.2, 0.02f)}; });
    CHECK(r.clicks() == 1);
    CHECK(!r.saw(State::Scroll));
}

static void test_extended() {
    std::puts("extended handling");
    // Bending while pressing must not abort.
    Sim s;
    s.extended = [](double t) { return t < 0.42; };
    auto r = s.run(1.0, [](double t) { return Pose3{0, 0, tap_depth(t, 0.2, 0.02f)}; });
    CHECK(r.saw(State::Contact));
    CHECK(r.clicks() == 1);
    // A fist near the panel never hovers or clicks.
    Sim s2;
    s2.extended = [](double) { return false; };
    auto r2 = s2.run(1.0, [](double t) { return Pose3{0, 0, tap_depth(t, 0.2, 0.0f)}; });
    CHECK(r2.clicks() == 0 && !r2.saw(State::Hover) && !r2.saw(State::Contact));
    // Extended lost in Hover -> Idle.
    Sim s3;
    s3.extended = [](double t) { return t < 0.5; };
    auto r3 = s3.run(1.0, [](double) { return Pose3{0, 0, 0.03f}; });
    CHECK(r3.f.back().o.state == State::Idle);
    // index_extended: straight vs curled.
    Vec3 wrist{0, 0, 0}, prox{0, 0, -0.10f}, inter{0, 0, -0.14f}, dist{0, 0, -0.17f}, tip{0, 0, -0.19f};
    CHECK(index_extended(tip, dist, inter, prox, wrist));
    CHECK(!index_extended(Vec3{0, -0.03f, -0.12f}, Vec3{0, -0.035f, -0.14f}, Vec3{0, -0.02f, -0.15f}, prox, wrist));
}

static void test_shm() {
    std::puts("touch_shm round trip");
    const std::string path = "/dev/shm/fht-touch-test-" + std::to_string(::getpid());
    {
        TipsShm w(path.c_str());
        CHECK(w.open_writer());
        Tips t{};
        t.magic = kTipsMagic;
        t.hand[1].t = 12.5;
        t.hand[1].flags = kTipTracked | kTipEnabled;
        t.hand[1].state = uint32_t(State::Hover);
        t.hand[1].tip[0] = 0.25f; t.hand[1].tip[1] = 1.5f; t.hand[1].tip[2] = -0.75f;
        t.hand[1].depth = 0.031f;
        w.write(t);
        TipsShm r(path.c_str());
        Tips o{};
        CHECK(r.read(o));
        CHECK(o.magic == kTipsMagic && (o.seq & 1u) == 0 && o.seq != 0);
        CHECK(o.hand[1].t == 12.5 && o.hand[1].flags == (kTipTracked | kTipEnabled));
        CHECK(o.hand[1].state == uint32_t(State::Hover) && o.hand[1].tip[2] == -0.75f && o.hand[1].depth == 0.031f);
        CHECK(o.hand[0].t == 0.0);
        t.hand[0].t = 99.0;
        w.write(t);
        CHECK(r.read(o) && o.hand[0].t == 99.0);
    }
    {
        PlanesShm w(path.c_str());  // reuse the name for the planes layout (different magic)
        ::unlink(path.c_str());
        CHECK(w.open_writer());
        Planes p{};
        p.hand[0].t = 3.0;
        p.hand[0].flags = kPlaneValid;
        p.hand[0].overlay = 7;
        p.hand[0].normal[2] = 1.0f;
        w.write(p);
        PlanesShm r(path.c_str());
        Planes o{};
        CHECK(r.read(o));
        CHECK(o.magic == kPlanesMagic && o.hand[0].overlay == 7 && o.hand[0].normal[2] == 1.0f);
        TipsShm wrong(path.c_str());
        Tips tt{};
        CHECK(!wrong.read(tt));  // wrong magic / size is refused
    }
    ::unlink(path.c_str());
}


// ---- direct frame stepping with binary-exact numbers (thresholds are compared exactly)
struct Step {
    Toucher tc;
    double t = 100.0;
    uint32_t panel = 1;
    Vec3 normal{0, 0, 1};
    bool extended = true;
    Step() {
        tc.p.hover_m = 4.0f;
        tc.p.hover_exit_m = 5.0f;
        tc.p.press_m = 1.0f;      // zone
        tc.p.release_m = 2.0f;
        tc.p.start_behind_m = 4.0f;
        tc.p.behind_max_m = 4.0f;
        tc.p.scroll_mode = ScrollMode::Stick;  // the old scroll tests; drag mode has its own
        tc.p.slop_m = 1.0f;
        tc.p.hold_s = 0.5f;
        tc.p.hold_m = 0.5f;
        tc.p.hold_depth_band_m = 0.25f;
        tc.p.tap_max_s = 0.25f;
        tc.p.click_s = 0.0625f;
        tc.p.approach_m = 0.5f;
        tc.p.approach_s = 0.5f;
        tc.p.pull_m = 0.25f;
        tc.p.scroll_pull_m = 1.0f;
        tc.p.plane_max_age_s = 1.0f;
    }
    // depth d in front of the panel (point (0,0,0), normal = `normal`), in-plane x, y; advance the clock by dt.
    Output at(double dt, float d, float x = 0, float y = 0) {
        t += dt;
        Input in;
        in.t = t;
        in.tracked = true;
        in.extended = extended;
        in.tip = {x, y, d};
        in.plane_valid = true;
        in.plane_point = {0, 0, 0};
        in.plane_normal = normal;
        in.plane_up = {0, 1, 0};
        in.plane_t = t;
        in.panel_id = panel;
        return tc.update(in);
    }
    // Arrive: one frame at 1.5 (hover), then a frame at depth d (fell >= 0.5 within the window): a press if d < 1.
    Output press(float d, float x = 0, float y = 0) {
        at(0.01, 1.5f, x, y);
        return at(0.01, d, x, y);
    }
};

static void test_thresholds_exact() {
    std::puts("exact thresholds");
    {   // depth == zone is not a press; just below is
        Step s;
        s.at(0.01, 2.0f);
        CHECK(s.at(0.01, 1.0f).state == State::Hover);
        CHECK(s.at(0.01, 0.9999f).state == State::Contact);
    }
    {   // the approach: a fall of exactly approach_m presses, a hair less does not
        Step s;
        s.at(0.01, 1.25f);
        CHECK(s.at(0.01, 0.75f).state == State::Contact);
        Step s2;
        s2.at(0.01, 1.25f);
        CHECK(s2.at(0.01, 0.7501f).state == State::Hover);
    }
    {   // a slow descent (0.03 per 1/16 s = 0.24 per window) never presses, however deep it ends
        Step s;
        float d = 3.0f;
        for (int i = 0; i < 100; ++i, d -= 0.03f) CHECK(s.at(0.0625, d).state != State::Contact);
        CHECK(d < 0.1f);  // it went through the zone and down to the surface
    }
    {   // the approach is forgotten after approach_s: a fall made 0.5625 s ago does not count
        Step s;
        s.at(0.0625, 2.0f);
        s.at(0.0625, 1.5f);
        for (int i = 0; i < 8; ++i) s.at(0.0625, 1.5f);
        CHECK(s.at(0.0625, 1.2f).state == State::Hover);  // the 2.0 sample is 0.625 s old: out of the window
    }
    {   // pull-back: depth == d_min + pull_m stays pressed, above it is a tap (click)
        Step s;
        s.press(0.5f);
        CHECK(s.at(0.01, 0.75f).state == State::Contact);
        CHECK(!s.at(0.01, 0.75f).click);
        CHECK(s.at(0.01, 0.7501f).click);
    }
    {   // a shallow tap (d_min 0.9) pulled out above the zone exit (release_m 2.0) clicks even if d_min + pull < release
        Step s;
        s.press(0.9f);
        CHECK(!s.at(0.01, 1.1f).click);
        CHECK(s.at(0.01, 1.2f).click);
    }
    {   // a pull-back exactly tap_max_s after the press is still a tap; a hair later is not
        Step s;
        s.press(0.5f);
        CHECK(s.at(0.25, 1.5f).click);
        Step s2;
        s2.press(0.5f);
        const Output no = s2.at(0.2501, 1.5f);
        CHECK(!no.click && no.state == State::Hover);
    }
    {   // the tap's click lasts exactly click_s (< click_s is down)
        Step s;
        s.press(0.5f);
        CHECK(s.at(0.125, 1.5f).click);           // click starts, tap_t0
        CHECK(s.at(0.03125, 1.5f).click);         // 31 ms in
        CHECK(!s.at(0.03125, 1.5f).click);        // exactly click_s: up
    }
    {   // hold starts exactly hold_s after the stillness began (and needs depth < hold_m)
        Step s;
        s.press(0.25f);
        CHECK(s.at(0.25, 0.25f).state == State::Contact);
        CHECK(s.at(0.125, 0.25f).state == State::Contact);
        CHECK(s.at(0.125, 0.25f).state == State::Hold);  // 0.5 s
        Step s2;    // at depth == hold_m: no hold; after tap_max_s the press is dropped
        s2.press(0.5f);
        CHECK(s2.at(0.25, 0.5f).state == State::Contact);
        CHECK(s2.at(0.125, 0.5f).state == State::Hover);
        CHECK(!s2.at(0.5, 0.5f).click);
    }
    {   // depth moving more than the band restarts the stillness
        Step s;
        s.press(0.25f);
        s.at(0.25, 0.25f);
        s.at(0.125, 0.45f);                               // 0.2 off the anchor: inside the band
        CHECK(s.at(0.125, 0.25f).state == State::Hold);   // 0.5 s since the anchor
        Step s2;    // deeper by more than the band: the stillness restarts there
        s2.press(0.45f);
        s2.at(0.3125, 0.45f);
        s2.at(0.0625, 0.15f);                             // re-anchored; 0.375 s since the press
        CHECK(s2.at(0.25, 0.15f).state == State::Contact);  // 0.625 s since the press, 0.25 s since the anchor
        CHECK(s2.at(0.25, 0.15f).state == State::Hold);
    }
    {   // slop: exactly slop_m is still Contact, beyond is Scroll
        Step s;
        s.press(0.5f);
        CHECK(s.at(0.01, 0.5f, 1.0f).state == State::Contact);
        CHECK(s.at(0.01, 0.5f, 1.0001f).state == State::Scroll);
    }
    {   // a scroll ends at d_min + scroll_pull_m
        Step s;
        s.press(0.25f);
        s.at(0.01, 0.25f, 1.5f);
        CHECK(s.tc.state() == State::Scroll);
        CHECK(s.at(0.01, 1.25f, 1.5f).state == State::Scroll);   // == d_min + 1.0
        CHECK(s.at(0.01, 1.2501f, 1.5f).state != State::Scroll);
    }
}

static void test_bad_clock() {
    std::puts("NaN/inf/backwards time");
    {   // NaN time while flinging must not freeze the stick (NaN decay never ended)
        Step s;
        s.press(0.25f);
        for (int i = 1; i <= 20; ++i) s.at(1.0 / 90, 0.25f, 0.1f * i);  // swipe
        Output o = s.at(1.0 / 90, 1.5f, 2.1f);  // pull back: fling
        CHECK(o.state == State::Fling);
        Input bad;
        bad.t = std::numeric_limits<double>::quiet_NaN();
        bad.tracked = true;
        bad.tip = {0, 0, 1};
        o = s.tc.update(bad);
        CHECK(!o.stick_active && !o.engaged && !o.click);
        CHECK(s.tc.state() == State::Idle);
        o = s.at(0.01, 1.5f);
        CHECK(std::isfinite(o.stick_x) && std::isfinite(o.stick_y) && !o.stick_active);
    }
    {   // inf time
        Step s;
        s.at(0.01, 1.5f);
        Input bad;
        bad.t = std::numeric_limits<double>::infinity();
        bad.tracked = true;
        bad.tip = {0, 0, 0.25f};
        bad.plane_valid = true;
        bad.plane_normal = {0, 0, 1};
        bad.plane_up = {0, 1, 0};
        bad.plane_t = bad.t;
        CHECK(s.tc.update(bad).state == State::Idle);
    }
    {   // time going backwards during a tap's click: no click held until the clock catches up
        Step s;
        s.press(0.5f);
        CHECK(s.at(0.125, 1.5f).click);
        Output o = s.at(-50.0, 1.5f);  // clock jumps back 50 s
        CHECK(!o.click && !o.engaged);
        for (int i = 0; i < 20; ++i) CHECK(!s.at(0.01, 1.5f).click);
    }
    {   // time going backwards in Hold: released, no click, not an instant tap/hold later
        Step s;
        s.press(0.25f);
        s.at(0.6, 0.25f);
        CHECK(s.tc.state() == State::Hold);
        Output o = s.at(-5.0, 0.25f);
        CHECK(!o.click && o.state == State::Idle);
        for (int i = 0; i < 20; ++i) CHECK(!s.at(0.01, 0.25f).click);
    }
    {   // NaN / inf inputs: tip, plane
        Step s;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        s.at(0.01, 1.5f);
        Output o = s.at(0.01, nan);
        CHECK(o.state == State::Idle && !o.engaged);
        s.normal = {nan, 0, 1};
        o = s.at(0.01, 1.5f);
        CHECK(!o.engaged && o.state == State::Idle);
        s.normal = {0, 0, std::numeric_limits<float>::infinity()};
        o = s.at(0.01, 1.5f);
        CHECK(!o.engaged);
    }
}

static void test_dt_jump() {
    std::puts("dt jump (stall) does not fake a fast swipe, and is not an approach");
    Step s;
    s.press(0.5f);
    s.at(0.01, 0.5f, 0.0f);
    // 2 s stall (plane stays fresh), finger 1.5 units away: velocity over the gap is meaningless
    s.tc.p.plane_max_age_s = 10.0f;
    Output o = s.at(2.0, 0.5f, 1.5f);
    CHECK(std::fabs(o.stick_x) < 0.5f);
    // A fall across a stall does not count as an approach (we did not see the finger arrive).
    Step s2;
    s2.at(0.01, 1.5f);
    s2.tc.p.plane_max_age_s = 10.0f;
    CHECK(s2.at(0.2, 0.25f).state == State::Hover);
}

static void test_plane_flip() {
    std::puts("plane normal flips / panel change");
    {   // hovering 2 in front; the normal flips: that is -2 'behind', not a press
        Step s;
        s.at(0.01, 3.0f);
        CHECK(s.at(0.01, 2.0f).state == State::Hover);
        s.normal = {0, 0, -1};
        const Output o = s.at(0.01, 2.0f);  // tip z=2 -> depth -2 with the flipped plane
        CHECK(o.state != State::Contact);
        CHECK(s.tc.state() != State::Contact);
        // and it stays that way while the finger stays behind the flipped plane
        for (int i = 0; i < 10; ++i) CHECK(s.at(0.01, 2.0f).state != State::Contact);
    }
    {   // normal flips during a press: release without a click
        Step s;
        s.press(0.5f);
        s.normal = {0, 0, -1};
        Output o = s.at(0.01, 1.5f);
        CHECK(!o.click && o.state != State::Contact);
        for (int i = 0; i < 10; ++i) CHECK(!s.at(0.01, 1.5f).click);
    }
    {   // panel change while hovering: the depth history is void, so a finger already in the zone does not press ...
        Step s;
        s.at(0.01, 3.0f);
        CHECK(s.at(0.01, 2.0f).state == State::Hover);
        s.panel = 2;
        CHECK(s.at(0.01, 0.5f).state != State::Contact);  // fell 1.5 but across the panel change
        // ... a fresh approach to the new panel does press
        Step s2;
        s2.at(0.01, 3.0f);
        s2.panel = 2;
        s2.at(0.01, 2.0f);
        s2.at(0.01, 2.0f);
        s2.at(0.01, 1.5f);
        CHECK(s2.at(0.01, 0.5f).state == State::Contact);
    }
    {   // panel change during a press: released, no click
        Step s;
        s.press(0.5f);
        s.panel = 2;
        const Output o = s.at(0.01, 1.5f);
        CHECK(!o.click && o.state != State::Contact);
    }
    {   // a gentle tilt (curved panel) does not count as a change
        Step s;
        s.at(0.01, 2.0f);
        s.at(0.01, 2.0f);
        s.normal = normalized({0.1f, 0, 1});
        CHECK(s.at(0.01, 2.0f).state == State::Hover);
        s.normal = normalized({0.2f, 0, 1});
        CHECK(s.at(0.01, 0.5f).state == State::Contact);
    }
}

static void test_reentry_and_interrupts() {
    std::puts("re-press after a tap, fling interrupted, hold then motion, side entry");
    {   // finger goes down again inside the tap's click window: a press right after the click, not stuck idle
        Step s;
        s.tc.p.retap_s = 0;  // (the debounce has its own test below)
        s.press(0.5f);
        CHECK(s.at(0.1, 1.5f).click);   // pull-back -> click
        s.at(0.01, 0.5f);               // pressing again while the click runs
        Output o;
        bool contact = false;
        for (int i = 0; i < 12; ++i) {
            o = s.at(0.01, 0.5f);
            contact = contact || (o.state == State::Contact && !o.click);
        }
        CHECK(contact);
    }
    {   // a fling is interrupted by a new touch: the stick stops and a press starts
        Step s;
        s.press(0.25f);
        for (int i = 1; i <= 20; ++i) s.at(1.0 / 90, 0.25f, 0.1f * i);
        Output o = s.at(1.0 / 90, 1.5f, 2.1f);
        CHECK(o.state == State::Fling && o.stick_active);
        o = s.at(1.0 / 90, 1.5f, 2.1f);
        CHECK(o.state == State::Fling);
        o = s.at(1.0 / 90, 0.5f, 2.1f);
        CHECK(o.state == State::Contact && !o.stick_active && o.stick_x == 0 && o.stick_y == 0);
    }
    {   // hold, then lots of motion: stays a drag (click down, no stick, no Scroll)
        Step s;
        s.press(0.25f);
        s.at(0.6, 0.25f);
        CHECK(s.tc.state() == State::Hold);
        for (int i = 1; i <= 30; ++i) {
            const Output o = s.at(1.0 / 90, 0.25f, 0.05f * i);
            CHECK(o.state == State::Hold && o.click && !o.stick_active);
        }
        const Output up = s.at(0.01, 1.5f, 1.5f);
        CHECK(!up.click && !up.stick_active);
    }
    {   // the hold's click goes down where the finger rested
        Step s;
        s.press(0.25f, 0.3f);
        const Output o = s.at(0.6, 0.25f, 0.3f);
        CHECK(o.state == State::Hold && o.click);
        CHECK(std::fabs(laser_target(o, s.tc).x - 0.3f) < 1e-5f);
    }
    {   // a finger entering from the side while already in the zone never presses (it did not arrive)
        Step s;
        for (int i = 0; i < 20; ++i) {
            const Output o = s.at(0.01, 0.5f, 0.1f * i);
            CHECK(o.state == State::Hover && !o.click);
        }
        // and a finger behind by more than behind_max neither hovers nor presses
        const Output deep = s.at(0.01, -5.0f);
        CHECK(deep.state == State::Idle && !deep.engaged);
    }
    {   // a tap's click after the plane vanishes during the click: released, nothing stuck
        Step s;
        s.press(0.5f);
        CHECK(s.at(0.1, 1.5f).click);
        Input in;
        in.t = s.t + 0.01;
        in.tracked = true;
        in.extended = true;
        in.tip = {0, 0, 1};
        in.plane_valid = false;
        const Output o = s.tc.update(in);
        CHECK(!o.click);  // (beta 6c: the laser lingers at the click for linger_s)
        CHECK(!s.at(s.tc.p.linger_s + 0.05, 1.5f).click);
    }
    {   // enabled turned off mid-hold: released at once, no click, no stick
        Step s;
        s.press(0.25f);
        s.at(0.6, 0.25f);
        Input in;
        in.t = s.t + 0.01;
        in.enabled = false;
        const Output o = s.tc.update(in);
        CHECK(o.state == State::Off && !o.click && !o.engaged && !o.stick_active);
        CHECK(s.at(0.01, 2.0f).state == State::Hover);  // back on: starts fresh
    }
    {   // extended lost during a press does not abort it, but a press cannot START without it
        Step s;
        s.extended = false;
        CHECK(s.press(0.5f).state != State::Contact);
        Step s2;
        s2.press(0.5f);
        s2.extended = false;
        for (int i = 0; i < 3; ++i) CHECK(s2.at(0.01, 0.5f).state == State::Contact);
        CHECK(s2.at(0.01, 1.5f).click);
    }
}


// ---- drag mode (the default) and push-through
// A finger path: arrives at depth d_press, drags along (dx, dy) between t = 0.5 and 0.75, then pulls back at t_pull.
static Pose3 drag_path(double t, float dx, float dy, float d_press, double t_pull) {
    const float x = smooth(0.0f, dx, t, 0.5, 0.75), y = smooth(0.0f, dy, t, 0.5, 0.75);
    const float d = t < 0.3 ? approach(t, d_press) : (t < t_pull ? d_press : smooth(d_press, 0.12f, t, t_pull, t_pull + 0.08));
    return Pose3{x, y, d};
}

static void test_drag_mode() {
    std::puts("drag mode: click down at p0, then the laser follows the finger 1:1; no stick, no fling, no tap");
    CHECK(Params{}.scroll_mode == ScrollMode::Drag);
    for (int variant = 0; variant < 3; ++variant) {  // down, right-and-up, a slow 6 cm drag
        Sim s;
        const float dx = variant == 1 ? 0.07f : 0.0f, dy = variant == 0 ? -0.10f : variant == 1 ? 0.05f : -0.06f;
        auto r = s.run(3.0, [&](double t) { return drag_path(t, dx, dy, 0.02f, 1.5); });
        CHECK(r.saw(State::Scroll));
        CHECK(!r.saw(State::Fling));
        CHECK(r.clicks() == 1);  // exactly one click edge: the drag's
        // The press' p0: the laser during the Contact frames.
        Vec3 p0{};
        bool have_p0 = false;
        int scroll_frames = 0, first = -1, last = -1;
        for (size_t i = 0; i < r.f.size(); ++i) {
            const auto& x = r.f[i];
            CHECK(!x.o.stick_active && x.o.stick_x == 0 && x.o.stick_y == 0);  // never a stick in drag mode
            if (x.o.state == State::Contact) {
                CHECK(!x.o.click);  // no tap click, no Contact click
                if (!have_p0) { p0 = laser_target(x.o, s.tc); have_p0 = true; }
            }
            if (x.o.state == State::Scroll) {
                ++scroll_frames;
                if (first < 0) first = int(i);
                last = int(i);
            }
        }
        CHECK(have_p0 && scroll_frames > 10);
        // Click down on the FIRST scroll frame with the laser still exactly at p0; the next frame already follows.
        const Frame& f0 = r.f[first];
        CHECK(f0.o.click && f0.o.engaged);
        CHECK(length(laser_target(f0.o, s.tc) - p0) < 1e-5f);
        // The pointer closes the slop gap to the finger over drag_catchup_s, getting closer every frame, and then
        // sits right under the finger (1:1, within 1 mm): what was under the finger stays under it.
        float worst = 0, moved = 0, prev_gap = 1e9f;
        for (int i = first + 1; i <= last; ++i) {
            const auto& x = r.f[i];
            CHECK(x.o.state == State::Scroll && x.o.click && x.o.engaged);  // held all the way
            const Vec3 la = laser_target(x.o, s.tc), fgr = x.tip - f0.tip;
            const float gap = std::hypot(la.x - x.tip.x, la.y - x.tip.y);
            if (x.t - f0.t >= s.tc.p.drag_catchup_s + 1e-6) worst = std::max(worst, gap);
            else CHECK(gap <= prev_gap + 1e-4f);
            prev_gap = gap;
            moved = std::max(moved, std::hypot(fgr.x, fgr.y));
            CHECK(std::fabs((la - p0).z) < 1e-5f);  // on the plane
        }
        CHECK(worst < 1e-3f);
        CHECK(moved > 0.02f);  // it really travelled (after the 3 cm slop)
        // Released on the pull-back: the click goes up right after the last Scroll frame, with the laser still at
        // the dragged position (not under the bare finger), and no tap after it.
        const Frame& rel = r.f[last + 1];
        CHECK(!rel.o.click && rel.o.state != State::Scroll && rel.o.state != State::Contact);
        const Vec3 lr = laser_target(rel.o, s.tc), fr = rel.tip;
        CHECK(rel.o.engaged && std::hypot(lr.x - fr.x, lr.y - fr.y) < 2e-3f);
        for (size_t i = last + 1; i < r.f.size(); ++i) CHECK(!r.f[i].o.click);
        CHECK(r.f.back().o.state == State::Hover);
        // The pull-back that ends it: depth above d_min + scroll_pull_m (2 cm + 4 cm).
        CHECK(rel.tip.z - kPoint.z > 0.02f + s.tc.p.scroll_pull_m - 1e-3f);
    }
    {   // a swipe that exits the zone sideways/up fast: the press ends, no tap click is ever produced
        Sim s;
        auto r = s.run(2.0, [](double t) { return drag_path(t, 0.0f, -0.10f, 0.02f, 0.70); });  // pull-back while still moving
        CHECK(no_tap_click(r));
        for (auto& x : r.f) CHECK(!x.o.stick_active);
    }
    {   // moved past the slop in the very frame the pull-back starts: neither a tap nor a drag
        Step s;
        s.tc.p.scroll_mode = ScrollMode::Drag;
        s.press(0.25f);
        const Output o = s.at(0.01, 1.5f, 2.0f);  // pull-back and 2 > slop in one frame
        CHECK(!o.click && o.state != State::Scroll);
        for (int i = 0; i < 10; ++i) CHECK(!s.at(0.01, 1.5f, 2.0f).click);
    }
}

static void test_stick_mode_selected() {
    std::puts("stick mode selected: old behaviour (no click, stick, fling)");
    Sim s;
    s.tc.p.scroll_mode = ScrollMode::Stick;
    auto r = s.run(3.0, [](double t) { return drag_path(t, 0.0f, -0.10f, 0.02f, 0.8); });
    CHECK(r.clicks() == 0 && r.saw(State::Scroll) && r.saw(State::Fling));
    bool stick = false;
    for (auto& x : r.f) stick = stick || (x.o.state == State::Scroll && x.o.stick_active && x.o.stick_y > 0.5f);
    CHECK(stick);
}

static void test_push_through() {
    std::puts("push-through: the press survives down to -12 cm behind the plane, releases deeper");
    // Drag with the finger pushed through to -10 cm: click held the whole time.
    {
        Sim s;
        auto r = s.run(3.0, [](double t) {
            Pose3 p = drag_path(t, 0.0f, -0.10f, 0.02f, 2.0);
            if (t >= 0.6 && t < 2.0) p.d = t < 0.7 ? smooth(0.02f, -0.10f, t, 0.6, 0.7) : -0.10f;
            return p;
        });
        CHECK(r.clicks() == 1);
        bool deep = false;
        for (auto& x : r.f)
            if (x.tip.z - kPoint.z < -0.095f) {
                deep = true;
                CHECK(x.o.state == State::Scroll && x.o.click);
            }
        CHECK(deep);
        CHECK(!r.f.back().o.click);  // and it still ends on the pull-back
        for (auto& x : r.f) CHECK(!x.o.stick_active);
    }
    // Pushed to -13 cm: released (no click), and it does not come back by itself on the way out.
    {
        Sim s;
        auto r = s.run(3.0, [](double t) {
            Pose3 p = drag_path(t, 0.0f, -0.10f, 0.02f, 2.0);
            if (t >= 0.6 && t < 2.0) p.d = t < 0.7 ? smooth(0.02f, -0.13f, t, 0.6, 0.7) : -0.13f;
            if (t >= 2.0) p.d = smooth(-0.13f, 0.12f, t, 2.0, 2.3);
            return p;
        });
        bool released_deep = false;
        for (size_t i = 1; i < r.f.size(); ++i) {
            const auto& x = r.f[i];
            if (x.tip.z - kPoint.z < -0.121f) {
                CHECK(!x.o.click && x.o.state != State::Scroll);
                released_deep = true;
            }
        }
        CHECK(released_deep);
        CHECK(r.clicks() == 1);  // the drag's click, released at depth -12 cm, no further clicks
        for (auto& x : r.f) CHECK(x.o.state != State::Contact || !x.o.click);
        CHECK(r.f.back().o.state == State::Hover && !r.f.back().o.click);
    }
    // Exact limit with Step (behind_max 4, zone 1): -3.9 holds, -4.1 releases. Hold and Scroll.
    {
        Step s;
        s.tc.p.scroll_mode = ScrollMode::Drag;
        s.press(0.25f);
        s.at(0.01, 0.25f, 1.5f);  // Scroll (drag), click down
        CHECK(s.tc.state() == State::Scroll);
        for (int i = 0; i < 5; ++i) {
            const Output o = s.at(0.01, -3.9f, 1.5f + 0.1f * i);
            CHECK(o.state == State::Scroll && o.click);
        }
        const Output o = s.at(0.01, -4.1f, 2.0f);
        CHECK(!o.click && o.state == State::Idle && o.engaged);  // click up where the drag was
        Step h;
        h.press(0.25f);
        h.at(0.6, 0.25f);
        CHECK(h.tc.state() == State::Hold);
        CHECK(h.at(0.01, -3.9f).click);
        CHECK(!h.at(0.01, -4.1f).click);
        Step c;  // Contact: pushed too deep -> released, no tap
        c.press(0.25f);
        CHECK(c.at(0.01, -3.9f).state == State::Contact);
        const Output oc = c.at(0.01, -4.1f);
        CHECK(!oc.click && oc.state == State::Idle);
        for (int i = 0; i < 20; ++i) CHECK(!c.at(0.01, 3.0f - 0.1f * i).click);
    }
    // A tap whose finger pushed to -10 cm and comes back out still taps (pull measured from the plane, not from -10 cm).
    {
        Sim s;
        auto r = s.run(2.0, [](double t) {
            return Pose3{0, 0, t < 0.3 ? approach(t, 0.02f) : (t < 0.4 ? smooth(0.02f, -0.10f, t, 0.3, 0.4) : smooth(-0.10f, 0.12f, t, 0.4, 0.55))};
        });
        CHECK(r.clicks() == 1);
        for (auto& x : r.f)
            if (x.o.click) CHECK(x.tip.z - kPoint.z > 0.01f);  // not clicked while still behind the plane
    }
}

static void test_from_behind() {
    std::puts("a finger arriving from behind never presses");
    {   // at -10 cm, rises to the plane and 3 cm in front, rests there: nothing
        Sim s;
        auto r = s.run(3.0, [](double t) { return Pose3{0, 0, t < 0.5 ? -0.10f : (t < 0.8 ? smooth(-0.10f, 0.02f, t, 0.5, 0.8) : 0.02f)}; });
        CHECK(!r.saw(State::Contact) && r.clicks() == 0);
    }
    {   // rises through the plane to 10 cm and comes back down slowly to 4 cm (no approach inside 0.4 s)
        Sim s;
        auto r = s.run(4.0, [](double t) { return Pose3{0, 0, t < 0.3 ? -0.10f : (t < 0.6 ? smooth(-0.10f, 0.10f, t, 0.3, 0.6) : smooth(0.10f, 0.04f, t, 0.6, 3.0))}; });
        CHECK(!r.saw(State::Contact) && r.clicks() == 0);
    }
    {   // behind by more than start_behind_m (-8 cm, inside behind_max_m) neither hovers nor presses, even when deepening
        Sim s;
        auto r = s.run(2.0, [](double t) { return Pose3{0, 0, t < 0.5 ? -0.06f : smooth(-0.06f, -0.11f, t, 0.5, 0.7)}; });
        CHECK(!r.saw(State::Contact) && !r.saw(State::Hover) && r.clicks() == 0);
    }
}

// ---------------------------------------------------------------- beta 5
static void test_pad_point() {
    std::puts("pad_point: back along the finger, then toward the pad (palm side), degenerate cases");
    // Finger along +y, proximal at the origin, distal 4 cm up, tip 6 cm up; the palm is behind the proximal joint in -y and
    // toward -z (the pad faces -z).
    const Vec3 prox{0, 0, 0}, distal{0, 0.04f, 0}, tip{0, 0.06f, 0}, palm{0, -0.05f, -0.03f};
    const Vec3 p = pad_point(tip, distal, prox, palm, 0.008f, 0.007f);
    CHECK(std::fabs(p.x) < 1e-6f && std::fabs(p.y - 0.052f) < 1e-6f && std::fabs(p.z + 0.007f) < 1e-6f);
    // Zero offsets: unchanged. Only back / only pad.
    const Vec3 q = pad_point(tip, distal, prox, palm, 0.0f, 0.0f);
    CHECK(length(q - tip) < 1e-7f);
    const Vec3 b = pad_point(tip, distal, prox, palm, 0.008f, 0.0f);
    CHECK(std::fabs(b.y - 0.052f) < 1e-6f && std::fabs(b.z) < 1e-7f);
    const Vec3 d = pad_point(tip, distal, prox, palm, 0.0f, 0.007f);
    CHECK(std::fabs(d.y - 0.06f) < 1e-6f && std::fabs(d.z + 0.007f) < 1e-6f);
    // The pad step moves exactly pad_m, perpendicular to the finger, for a tilted finger.
    const Vec3 t2{0.03f, 0.05f, 0.02f}, d2{0.02f, 0.035f, 0.012f}, pr2{0, 0, 0}, pa2{-0.01f, -0.04f, -0.04f};
    const Vec3 e = pad_point(t2, d2, pr2, pa2, 0.0f, 0.01f);
    const Vec3 fd = normalized(t2 - d2);
    CHECK(std::fabs(length(e - t2) - 0.01f) < 1e-5f && std::fabs(dot(e - t2, fd)) < 1e-6f);
    CHECK(dot(e - t2, pa2 - pr2) > 0.0f);  // toward the palm side
    // Degenerate pad direction (the palm lies on the finger's axis): only the back step.
    const Vec3 r = pad_point(tip, distal, prox, Vec3{0, -0.05f, 0}, 0.008f, 0.007f);
    CHECK(length(r - Vec3{0, 0.052f, 0}) < 1e-6f);
    // Degenerate finger (tip == distal) or NaN: the tip as given.
    CHECK(length(pad_point(tip, tip, prox, palm, 0.008f, 0.007f) - tip) < 1e-9f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(length(pad_point(tip, distal, prox, Vec3{nan, 0, 0}, 0.008f, 0.007f) - Vec3{0, 0.052f, 0}) < 1e-6f);
    CHECK(length(pad_point(tip, distal, prox, palm, nan, 0.007f) - Vec3{0, 0.06f, -0.007f}) < 1e-6f);
    CHECK(length(pad_point(tip, distal, prox, palm, 0.008f, nan) - Vec3{0, 0.052f, 0}) < 1e-6f);
    // Defaults of this beta.
    const Params dp;
    CHECK(std::fabs(dp.tip_pad_m - 0.007f) < 1e-9f && std::fabs(dp.pull_m - 0.02f) < 1e-9f &&
          std::fabs(dp.laser_back_m - 0.02f) < 1e-9f);
}

// Pinch scripts: finger tip at (x, y, depth d), pinch from t_on to t_off with the pinch point at (px, py, pd).
struct PinchSim {
    Toucher tc;
    double plane_t = -1e9;
    std::vector<Output> out;
    std::vector<Vec3> pp;
    bool pinch_only = false;
    void step(double s, Vec3 tip, bool pinch, Vec3 pinch_point, bool tracked = true, bool plane = true, uint32_t panel = 1,
              bool extended = false) {
        Input in;
        in.t = 10.0 + s;
        in.tracked = tracked;
        in.extended = extended;
        in.tip = tip;
        in.pinch = pinch;
        in.pinch_point = pinch_point;
        in.plane_valid = plane;
        in.plane_point = kPoint;
        in.plane_normal = {0, 0, 1};
        in.plane_up = {0, 1, 0};
        if (plane) plane_t = in.t;
        in.plane_t = plane_t;
        in.panel_id = panel;
        in.pinch_only = pinch_only;
        out.push_back(tc.update(in));
        pp.push_back(pinch_point);
    }
};

static void test_grab() {
    std::puts("grab: pinch near a panel, follow 1:1, release = click up");
    {   // pinch at 3 cm in front, move 20 cm to the right and up 10 cm over 1 s, release
        PinchSim s;
        const float d0 = 0.03f;
        int i = 0;
        for (; i < 30; ++i) s.step(i / 90.0, {0, 0, kPoint.z + 0.10f}, false, {0, 0, 0});  // open hand far away
        const int on = i;
        for (; i < on + 90; ++i) {
            const float k = std::min(1.0f, (i - on) / 60.0f);
            const Vec3 pt{0.2f * k, kPoint.y + 0.1f * k, kPoint.z + d0 + 0.01f * k};
            s.step(i / 90.0, pt + Vec3{0, 0.01f, 0.005f}, true, pt);
        }
        const int off = i;
        for (; i < off + 10; ++i) s.step(i / 90.0, {0.2f, kPoint.y + 0.1f, kPoint.z + 0.04f}, false, {0.2f, kPoint.y + 0.1f, kPoint.z + 0.04f});
        CHECK(s.out[on - 1].state == State::Idle && !s.out[on - 1].engaged);
        for (int j = on; j < off; ++j) {
            const Output& o = s.out[j];
            CHECK(o.state == State::Grab && o.click && o.engaged);
            const Vec3 tgt = laser_target(o, s.tc);
            CHECK(std::fabs(tgt.x - s.pp[j].x) < 1e-3f && std::fabs(tgt.y - s.pp[j].y) < 1e-3f);  // follows within 1 mm
            CHECK(std::fabs(tgt.z - kPoint.z) < 1e-4f);                                         // on the panel
            CHECK(std::fabs(o.laser_dir.z + 1.0f) < 1e-6f && !o.stick_active);
        }
        CHECK(!s.out[off].click && s.out[off].state != State::Grab);  // the release frame: click up
        // ... at the grab's last place (the pinch point of the previous frame is the same here)
        CHECK(s.out[off].engaged && std::fabs(laser_target(s.out[off], s.tc).x - 0.2f) < 1e-3f);
        for (int j = off + 1; j < i; ++j) CHECK(!s.out[j].click && s.out[j].state != State::Grab);
        // the click went down once and up once
        int downs = 0;
        bool prev = false;
        for (auto& o : s.out) { if (o.click && !prev) ++downs; prev = o.click; }
        CHECK(downs == 1);
    }
    {   // a pinch from 1 cm behind the plane grabs; from deeper than behind_max_m does not
        for (float pd : {-0.01f, -0.11f, 0.14f}) {
            PinchSim s;
            for (int i = 0; i < 5; ++i) s.step(i / 90.0, {0, 0, kPoint.z + 0.1f}, false, {0, 0, 0});
            for (int i = 5; i < 15; ++i) s.step(i / 90.0, {0, kPoint.y, kPoint.z + pd}, true, {0, kPoint.y, kPoint.z + pd});
            CHECK(s.out.back().state == State::Grab && s.out.back().click);
        }
        for (float pd : {-0.13f, 0.16f, 0.40f}) {  // too far behind / in front: passes through
            PinchSim s;
            for (int i = 0; i < 5; ++i) s.step(i / 90.0, {0, 0, kPoint.z + 0.1f}, false, {0, 0, 0});
            for (int i = 5; i < 15; ++i) s.step(i / 90.0, {0, kPoint.y, kPoint.z + pd}, true, {0, kPoint.y, kPoint.z + pd});
            CHECK(!s.out.back().engaged && !s.out.back().click && s.out.back().state != State::Grab);
        }
    }
    {   // no plane at all: not engaged
        PinchSim s;
        for (int i = 0; i < 20; ++i) s.step(i / 90.0, {0, 0, 0}, i >= 5, {0, kPoint.y, kPoint.z + 0.02f}, true, false);
        for (auto& o : s.out) CHECK(!o.engaged && !o.click && o.state != State::Grab);
    }
    {   // a pinch held from before (no edge) never grabs, even when it moves into the zone
        PinchSim s;
        for (int i = 0; i < 20; ++i) s.step(i / 90.0, {0, 0, kPoint.z + 0.5f}, true, {0, kPoint.y, kPoint.z + (i < 10 ? 0.5f : 0.02f)}, true, i >= 10);
        for (auto& o : s.out) CHECK(o.state != State::Grab && !o.click);
    }
    {   // tracking loss mid-grab: click up, nothing held; a pinch held through the loss does not re-grab
        PinchSim s;
        const Vec3 pt{0.05f, kPoint.y, kPoint.z + 0.02f};
        for (int i = 0; i < 5; ++i) s.step(i / 90.0, pt, false, pt);
        for (int i = 5; i < 15; ++i) s.step(i / 90.0, pt, true, pt);
        CHECK(s.out.back().state == State::Grab);
        s.step(15 / 90.0, pt, true, pt, false);
        CHECK(!s.out.back().click && s.out.back().state == State::Idle);
        CHECK(s.out.back().engaged);  // (beta 6c) lingers where the grab was ...
        s.step(15 / 90.0 + s.tc.p.linger_s + 0.02, pt, true, pt, false);
        CHECK(!s.out.back().engaged);  // ... then lets go
        for (int i = 16; i < 30; ++i) s.step(i / 90.0, pt, true, pt);
        for (size_t j = 15; j < s.out.size(); ++j) CHECK(!s.out[j].click && s.out[j].state != State::Grab);
        // after an opening and a new pinch it grabs again
        s.step(30 / 90.0, pt, false, pt);
        s.step(31 / 90.0, pt, true, pt);
        CHECK(s.out.back().state == State::Grab && s.out.back().click);
    }
    {   // stale plane / panel change mid-grab release it (click up) and a still-held pinch does not re-grab
        PinchSim s;
        const Vec3 pt{0, kPoint.y, kPoint.z + 0.02f};
        for (int i = 0; i < 5; ++i) s.step(i / 90.0, pt, false, pt);
        for (int i = 5; i < 10; ++i) s.step(i / 90.0, pt, true, pt);
        CHECK(s.out.back().state == State::Grab);
        s.step(10 / 90.0, pt, true, pt, true, true, 2);  // panel 2 under the hand
        CHECK(!s.out.back().click && s.out.back().state != State::Grab);
        for (int i = 11; i < 15; ++i) s.step(i / 90.0, pt, true, pt, true, true, 2);
        CHECK(!s.out.back().click && s.out.back().state != State::Grab);

        PinchSim q;  // the plane goes stale
        for (int i = 0; i < 5; ++i) q.step(i / 90.0, pt, false, pt);
        for (int i = 5; i < 10; ++i) q.step(i / 90.0, pt, true, pt);
        CHECK(q.out.back().state == State::Grab);
        for (int i = 10; i < 40; ++i) q.step(i / 90.0, pt, true, pt, true, false);  // no refresh: stale after 0.2 s
        CHECK(!q.out.back().click && q.out.back().state != State::Grab && !q.out.back().engaged);
    }
    {   // a pinch during a tap's press does nothing odd: the tap completes, no Grab, one click
        Sim s;
        // Re-implemented loop so the pinch edge lands in Contact (no extended pinch normally, but the tracker can say so).
        std::vector<Output> out;
        Toucher tc;
        bool prev = false;
        int downs = 0;
        for (int i = 0; i <= 90; ++i) {
            const double t = 10.0 + i / 90.0, ss = i / 90.0;
            Input in;
            in.t = t;
            in.tracked = in.extended = true;
            const float d = tap_depth(ss, 0.2, 0.02f);
            in.tip = {0, kPoint.y, kPoint.z + d};
            in.pinch = ss > 0.38 && ss < 0.52;
            in.pinch_point = in.tip;
            in.plane_valid = true;
            in.plane_point = kPoint;
            in.plane_normal = {0, 0, 1};
            in.plane_up = {0, 1, 0};
            in.plane_t = t;
            in.panel_id = 1;
            const Output o = tc.update(in);
            CHECK(o.state != State::Grab);
            if (o.click && !prev) ++downs;
            prev = o.click;
        }
        CHECK(downs == 1);
        // A pinch edge during a scroll press is ignored as well; the scroll goes on.
        Toucher tc2;
        bool saw_scroll = false;
        for (int i = 0; i <= 120; ++i) {
            const double t = 10.0 + i / 90.0, ss = i / 90.0;
            Input in;
            in.t = t;
            in.tracked = in.extended = true;
            in.tip = {ss < 0.3 ? 0.0f : 0.2f * float(ss - 0.3), kPoint.y, kPoint.z + (ss < 0.3 ? approach(ss, 0.02f) : 0.02f)};
            in.pinch = ss > 0.7;
            in.pinch_point = in.tip;
            in.plane_valid = true;
            in.plane_point = kPoint;
            in.plane_normal = {0, 0, 1};
            in.plane_up = {0, 1, 0};
            in.plane_t = t;
            in.panel_id = 1;
            const Output o = tc2.update(in);
            CHECK(o.state != State::Grab);
            if (o.state == State::Scroll) saw_scroll = true;
        }
        CHECK(saw_scroll);
        (void)s;
    }
    {   // a pinch edge right after Hover with an extended finger grabs too (no `extended` needed, but allowed)
        PinchSim s;
        const Vec3 pt{0, kPoint.y, kPoint.z + 0.05f};
        for (int i = 0; i < 10; ++i) s.step(i / 90.0, pt, false, pt, true, true, 1, true);
        CHECK(s.out.back().state == State::Hover);
        s.step(10 / 90.0, pt, true, pt, true, true, 1, true);
        CHECK(s.out.back().state == State::Grab && s.out.back().click);
        // the numbers of the older states are unchanged
        CHECK(uint32_t(State::Off) == 0 && uint32_t(State::Idle) == 1 && uint32_t(State::Hover) == 2 &&
              uint32_t(State::Contact) == 3 && uint32_t(State::Scroll) == 4 && uint32_t(State::Hold) == 5 &&
              uint32_t(State::Fling) == 6 && uint32_t(State::Grab) == 7);
    }
}

// (beta 6) Pinch-only spots (window handles, past a panel's edge): a finger hovers (the laser shows the handle) but never
// presses; a pinch still grabs; a press that started before the spot became pinch-only carries on.
static void test_pinch_only() {
    std::puts("pinch-only: no press, hover yes, grab yes, a running press carries on");
    for (float dmin : {-0.004f, 0.0f, 0.03f, 0.055f}) {
        Sim s;
        s.pinch_only = [](double) { return true; };
        auto r = s.run(1.0, [dmin](double t) { return Pose3{0.10f, 0.05f, tap_depth(t, 0.2, dmin)}; });
        CHECK(r.clicks() == 0);
        CHECK(!r.saw(State::Contact) && !r.saw(State::Scroll) && !r.saw(State::Hold));
        CHECK(r.saw(State::Hover));
        bool engaged = false;
        for (auto& x : r.f) engaged |= x.o.engaged;
        CHECK(engaged);
    }
    {   // a swipe on a pinch-only spot: nothing
        Sim s;
        s.pinch_only = [](double) { return true; };
        auto r = s.run(1.2, [](double t) {
            return Pose3{smooth(-0.05f, 0.10f, t, 0.35, 0.8), 0.f, t < 0.35 ? approach(t, 0.02f) : t < 0.9 ? 0.02f : smooth(0.02f, 0.12f, t, 0.9, 1.1)};
        });
        CHECK(r.clicks() == 0 && !r.saw(State::Scroll));
    }
    {   // the same tap, flag off: one click (the flag is what stops it)
        Sim s;
        auto r = s.run(1.0, [](double t) { return Pose3{0.10f, 0.05f, tap_depth(t, 0.2, 0.03f)}; });
        CHECK(r.clicks() == 1);
    }
    {   // the flag comes up mid-press (finger slid onto a handle): the press carries on, the tap still clicks
        Sim s;
        s.pinch_only = [](double t) { return t > 0.40; };
        auto r = s.run(1.0, [](double t) { return Pose3{0.10f, 0.05f, tap_depth(t, 0.2, 0.03f)}; });
        CHECK(r.clicks() == 1);
    }
    {   // a pinch on a pinch-only spot grabs and follows
        PinchSim s;
        s.pinch_only = true;
        int i = 0;
        for (; i < 10; ++i) s.step(i / 90.0, {0, 0, kPoint.z + 0.10f}, false, {0, 0, 0});
        for (; i < 40; ++i) {
            const Vec3 pt{0.001f * float(i - 10), kPoint.y, kPoint.z + 0.03f};
            s.step(i / 90.0, pt, true, pt);
        }
        CHECK(s.out.back().state == State::Grab && s.out.back().click && s.out.back().engaged);
        CHECK(std::fabs(laser_target(s.out.back(), s.tc).x - 0.029f) < 1e-3f);
    }
}

// (beta 6b) Debounce: no new press within retap_s of a tap's click (run K: one "a" typed twice); after it, a fresh approach
// presses as usual. Tap-only presses (past a panel's edge) click on a tap but never drag or hold.
static void test_retap_and_tap_only() {
    std::puts("retap debounce, tap-only presses");
    {
        Step s;
        s.press(0.5f);
        CHECK(s.at(0.1, 1.5f).click);
        bool contact = false;
        for (int i = 0; i < 5; ++i) { const Output q = s.press(0.5f); contact |= q.state == State::Contact && !q.click; }  // 0.10 s
        CHECK(!contact);
        s.at(0.2, 1.5f);  // 0.3 s after the click
        CHECK(s.press(0.5f).state == State::Contact);
        CHECK(s.at(0.05, 1.5f).click);  // and it taps
    }
    {   // the real-size tap train: taps 0.5 s apart all count
        Sim sm;
        auto r = sm.run(3.0, [](double t) { return Pose3{0.0f, 0.0f, tap_depth(t, std::floor(t * 2) / 2 + 0.05, 0.03f)}; });
        CHECK(r.clicks() >= 5);
    }
    for (int kind = 0; kind < 3; ++kind) {
        Step s;
        s.tc.p.scroll_mode = ScrollMode::Drag;
        auto in_tap_only = [&](double dt, float d, float x) {
            s.t += dt;
            Input in;
            in.t = s.t; in.tracked = true; in.extended = true; in.tip = {x, 0, d};
            in.plane_valid = true; in.plane_point = {0, 0, 0}; in.plane_normal = {0, 0, 1}; in.plane_up = {0, 1, 0};
            in.plane_t = s.t; in.panel_id = 1; in.tap_only = true;
            return s.tc.update(in);
        };
        in_tap_only(0.01, 1.5f, 0);
        Output o = in_tap_only(0.01, 0.5f, 0);
        CHECK(o.state == State::Contact);
        int clicks = 0;
        bool scrolled = false, held = false;
        if (kind == 0) {  // tap: click
            o = in_tap_only(0.1, 1.5f, 0);
            clicks += o.click;
        } else if (kind == 1) {  // slide past the slop: cancelled, no click, no scroll
            for (int i = 0; i < 20; ++i) {
                o = in_tap_only(0.01, 0.5f, 0.1f * i);
                clicks += o.click; scrolled |= o.state == State::Scroll;
            }
        } else {  // rest: no hold, no click
            for (int i = 0; i < 100; ++i) {
                o = in_tap_only(0.01, 0.3f, 0);
                clicks += o.click; held |= o.state == State::Hold;
            }
        }
        CHECK(clicks == (kind == 0 ? 1 : 0) && !scrolled && !held);
    }
}

// (beta 6c) After any click goes up, the laser stays at the click's spot for linger_s, whatever the finger does.
static void test_linger() {
    std::puts("linger: the laser stays at a released click");
    {   // a drag released by pulling back, then the finger moves 20 cm sideways at once
        Step s;
        s.tc.p.scroll_mode = ScrollMode::Drag;
        s.press(0.5f);
        for (int i = 1; i <= 10; ++i) s.at(0.01, 0.5f, 0.3f * i);  // a drag: 3 units right
        Output last = s.at(0.01, 0.5f, 3.0f);
        CHECK(last.click && last.state == State::Scroll);
        const Vec3 spot = last.laser_origin;
        Output o = s.at(0.01, 3.0f, 3.0f);  // pulled back: click up
        CHECK(!o.click);
        for (int i = 0; i < 10; ++i) {  // 0.1 s: the finger far away, the laser still at the spot
            o = s.at(0.01, 3.0f, 10.0f + i);
            CHECK(!o.click && o.engaged && length(o.laser_origin - spot) < 1e-4f);
        }
        o = s.at(0.1, 3.0f, 20.0f);  // after linger_s: follows the finger again
        CHECK(!o.click && length(o.laser_origin - spot) > 1.0f);
    }
    {   // a new press during the linger takes over at once
        Step s;
        s.tc.p.retap_s = 0;
        s.press(0.5f);
        CHECK(s.at(0.1, 1.5f).click);
        for (int i = 0; i < 7; ++i) s.at(0.01, 1.5f);  // click ends (click_s), linger starts
        const Output o = s.press(0.5f, 2.0f);
        CHECK(o.state == State::Contact && std::fabs(o.laser_origin.x - 2.0f) < 1e-4f);
    }
}

int main() {
    test_linger();
    test_retap_and_tap_only();
    test_pinch_only();
    test_tap();
    test_tap_rejects();
    test_no_false_taps();
    test_hover_jitter();
    test_surface_jitter();
    test_swipe();
    test_hold_drag();
    test_drag_mode();
    test_stick_mode_selected();
    test_push_through();
    test_from_behind();
    test_stale_plane();
    test_tracking_lost();
    test_drift();
    test_extended();
    test_shm();
    test_thresholds_exact();
    test_bad_clock();
    test_dt_jump();
    test_plane_flip();
    test_reentry_and_interrupts();
    test_pad_point();
    test_grab();
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
