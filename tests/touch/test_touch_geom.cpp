// Tests for touch_geom.h. Build and run from the repo root:
//   g++ -std=c++20 -Wall -Wextra -Werror -I touch touch/test_touch_geom.cpp -o /tmp/test_touch_geom && /tmp/test_touch_geom
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <algorithm>
#include <vector>

#include "touch_geom.h"

using namespace touch;
using namespace touch::geom;

static int g_checks = 0, g_failed = 0, g_tests = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(c)) { ++g_failed; std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } \
    } while (0)
#define NEAR(a, b, eps) CHECK(std::fabs(double(a) - double(b)) <= (eps))
static void vnear(Vec3 a, Vec3 b, float eps, int line) {
    ++g_checks;
    if (length(a - b) > eps) { ++g_failed; std::printf("  FAIL line %d: (%g %g %g) vs (%g %g %g)\n", line, a.x, a.y, a.z, b.x, b.y, b.z); }
}
#define VNEAR(a, b, eps) vnear(a, b, eps, __LINE__)

struct Test { const char* name; void (*fn)(); };
static std::vector<Test>& tests() { static std::vector<Test> t; return t; }
struct Reg { Reg(const char* n, void (*f)()) { tests().push_back({n, f}); } };
#define TEST(name) static void name(); static Reg reg_##name(#name, name); static void name()

// A simulated panel: origin o, unit axes right r, up u, normal n (r x u = n), size w x h metres. UV: u0..1 along
// right, v along up (v_flip: v grows downward). Ray intersection is analytic, like ComputeOverlayIntersection.
struct Panel {
    Vec3 o, r, u, n;
    float w = 1.6f, h = 1.0f;
    bool v_flip = false, clip = true;
    Hit intersect(Vec3 org, Vec3 dir) const {
        const float dn = dot(dir, n);
        if (std::fabs(dn) < 1e-6f) return {};
        const float t = dot(o - org, n) / dn;
        if (t < 0) return {};
        const Vec3 p = org + dir * t;
        const float x = dot(p - o, r) / w + 0.5f, y = dot(p - o, u) / h + 0.5f;
        if (clip && (x < 0 || x > 1 || y < 0 || y > 1)) return {};
        // Like OpenVR the raw normal is whatever; tests pass it in unflipped via make_hit (flip toward origin).
        return make_hit(p, n, x, v_flip ? 1.f - y : y, t, org);
    }
};
static Panel make_panel(Vec3 o, Vec3 n, Vec3 up_hint, bool v_flip = false) {
    Panel p;
    p.o = o;
    p.n = normalized(n);
    p.r = normalized(cross(up_hint, p.n));
    p.u = cross(p.n, p.r);
    p.v_flip = v_flip;
    return p;
}

// ---------------------------------------------------------------- hits / depth
TEST(depth_sign_both_normal_orientations) {
    const Vec3 tip{0, 1.5f, -0.97f};  // 3 cm in front of a panel at z = -1 (user at +z side)
    for (const float s : {1.f, -1.f}) {  // OpenVR normal pointing toward the user, and away from the user
        const Vec3 org = tip + Vec3{0, 0, 0.15f};
        const Hit h = make_hit({0, 1.5f, -1}, Vec3{0, 0, 1} * s, 0.5f, 0.5f, 0.15f, org);
        CHECK(h.ok);
        VNEAR(h.normal, (Vec3{0, 0, 1}), 1e-6f);  // flipped to face the ray origin
        NEAR(signed_depth(h, tip), 0.03f, 1e-5);
        const Vec3 behind{0, 1.5f, -1.02f};
        NEAR(signed_depth(h, behind), -0.02f, 1e-5);
    }
}
TEST(make_hit_rejects_garbage) {
    const Vec3 org{0, 0, 1};
    CHECK(!make_hit({0, 0, 0}, {0, 0, 0}, 0, 0, 1, org).ok);                       // zero normal
    CHECK(!make_hit({NAN, 0, 0}, {0, 0, 1}, 0, 0, 1, org).ok);                     // NaN point
    CHECK(!make_hit({0, 0, 0}, {0, NAN, 1}, 0, 0, 1, org).ok);                     // NaN normal
    CHECK(!make_hit({0, 0, 0}, {0, 0, 1}, NAN, 0, 1, org).ok);                     // NaN uv
    CHECK(make_hit({0, 0, 0}, {0, 0, 2}, 0, 0, 1, org).ok);                        // non-unit normal is normalised
    NEAR(length(make_hit({0, 0, 0}, {0, 0, 2}, 0, 0, 1, org).normal), 1.0, 1e-6);
}
TEST(depth_rejection_ranges) {
    CHECK(depth_in_range(0.0f));
    CHECK(depth_in_range(-0.049f));
    CHECK(depth_in_range(-0.119f));
    CHECK(!depth_in_range(-0.121f));
    CHECK(kDepthMin == -Params{}.behind_max_m);  // touchd keeps the plane for as deep as the state machine holds a press
    CHECK(depth_in_range(0.199f));
    CHECK(!depth_in_range(0.201f));
    CHECK(!depth_in_range(NAN));
    CHECK(!depth_in_range(INFINITY));
    const Hit h = make_hit({0, 0, 0}, {0, 0, 1}, 0, 0, 1, {0, 0, 1});
    Best b;
    CHECK(!consider(b, 0, h, {0, 0, -0.13f}, {}, {}));  // too far behind
    CHECK(!consider(b, 0, h, {0, 0, 0.25f}, {}, {}));   // too far in front
    CHECK(!b.ok);
    CHECK(!consider(b, 0, Hit{}, {0, 0, 0.01f}, {}, {}));  // a miss
    CHECK(consider(b, 0, h, {0, 0, -0.10f}, {}, {}));  // pushed through, still a candidate
    CHECK(b.ok);
}
TEST(nearest_selection) {
    const Vec3 tip{0, 1.5f, -0.95f};
    const Panel far_p = make_panel({0, 1.5f, -1.10f}, {0, 0, 1}, {0, 1, 0});   // 15 cm in front... depth 0.15
    const Panel near_p = make_panel({0, 1.5f, -0.98f}, {0, 0, 1}, {0, 1, 0});  // depth 0.03
    const Panel behind = make_panel({0, 1.5f, -0.93f}, {0, 0, 1}, {0, 1, 0});  // tip 2 cm behind: depth -0.02
    const Panel too_far = make_panel({0, 1.5f, -1.40f}, {0, 0, 1}, {0, 1, 0}); // depth 0.45: rejected
    const Vec3 d{0, 0, -1}, org = tip - d * 0.15f;
    const Panel* ps[] = {&far_p, &near_p, &behind, &too_far};
    Best b;
    for (size_t i = 0; i < 4; ++i) consider(b, i, ps[i]->intersect(org, d), tip, org, d);
    CHECK(b.ok);
    CHECK(b.idx == 2);  // |-0.02| beats 0.03
    NEAR(b.depth, -0.02, 1e-5);
    Best c;  // without the "behind" one: near wins regardless of order
    for (size_t i : {3u, 1u, 0u}) consider(c, i, ps[i]->intersect(org, d), tip, org, d);
    CHECK(c.idx == 1);
    CHECK(c.org.z == org.z);  // keeps the winning ray
    Best e;  // ties keep the first
    consider(e, 7, near_p.intersect(org, d), tip, org, d);
    consider(e, 8, near_p.intersect(org, d), tip, org, d);
    CHECK(e.idx == 7);
}

// ---------------------------------------------------------------- panel up
static Vec3 up_of(const Panel& p, Vec3 tip, Vec3 dir, float v_sign, bool* ok = nullptr) {
    const Vec3 org = tip - dir * 0.15f;
    const Hit h0 = p.intersect(org, dir);
    CHECK(h0.ok);
    Vec3 up{};
    const bool r = uv_up([&](Vec3 o, Vec3 d) { return p.intersect(o, d); }, h0, org, dir, v_sign, up);
    if (ok) *ok = r;
    return up;
}
TEST(up_upright_panel) {
    const Panel p = make_panel({0, 1.5f, -1}, {0, 0, 1}, {0, 1, 0});
    bool ok = false;
    VNEAR(up_of(p, {0.1f, 1.55f, -0.97f}, {0, 0, -1}, 1, &ok), (Vec3{0, 1, 0}), 1e-3f);
    CHECK(ok);
}
TEST(up_tilted_panel) {  // leaning back 30 degrees, finger pointing obliquely
    const Vec3 n = normalized({0, std::sin(0.52f), std::cos(0.52f)});
    const Panel p = make_panel({0, 1.3f, -0.8f}, n, {0, 1, 0});
    const Vec3 want = p.u;
    CHECK(want.y > 0.8f);
    VNEAR(up_of(p, p.o + n * 0.03f + p.r * 0.1f, normalized({0.2f, -0.1f, -1}), 1), want, 1e-3f);
}
TEST(up_rolled_panel) {  // rolled 40 degrees around its normal: "up" is not world up
    const float a = 0.7f;
    const Vec3 hint{std::sin(a), std::cos(a), 0};
    const Panel p = make_panel({0.2f, 1.4f, -1}, {0, 0, 1}, hint);
    VNEAR(p.u, hint, 1e-5f);
    VNEAR(up_of(p, p.o + p.n * 0.02f, {0, 0, -1}, 1), hint, 1e-3f);
}
TEST(up_flipped_v_panel) {
    const Panel p = make_panel({0, 1.5f, -1}, {0, 0, 1}, {0, 1, 0}, /*v_flip=*/true);
    VNEAR(up_of(p, {0, 1.5f, -0.97f}, {0, 0, -1}, 1), (Vec3{0, -1, 0}), 1e-3f);   // v_sign 1: reads down
    VNEAR(up_of(p, {0, 1.5f, -0.97f}, {0, 0, -1}, -1), (Vec3{0, 1, 0}), 1e-3f);   // v_sign -1 corrects it
}
TEST(up_panel_facing_away_normal) {  // a panel seen from behind its own normal still gets the right in-plane up
    Panel p = make_panel({0, 1.5f, -1}, {0, 0, -1}, {0, 1, 0});
    VNEAR(up_of(p, {0, 1.5f, -0.97f}, {0, 0, -1}, 1), p.u, 1e-3f);
}
TEST(up_near_panel_edge_retries_other_side) {
    Panel p = make_panel({0, 1.5f, -1}, {0, 0, 1}, {0, 1, 0});
    p.h = 1.0f;  // top edge at y = 2.0; the finger is 3 mm below it: the +1 cm probe misses
    bool ok = false;
    VNEAR(up_of(p, {0, 1.997f, -0.97f}, {0, 0, -1}, 1, &ok), (Vec3{0, 1, 0}), 1e-3f);
    CHECK(ok);
}
TEST(up_fallback_when_uvs_do_not_change) {
    Panel p = make_panel({0, 1.5f, -1}, {0, 0, 1}, {0, 1, 0});
    const Vec3 tip{0, 1.5f, -0.97f}, dir{0, 0, -1}, org = tip - dir * 0.15f;
    const Hit h0 = p.intersect(org, dir);
    Vec3 up{9, 9, 9};
    CHECK(!uv_up([&](Vec3, Vec3) { Hit h = h0; return h; }, h0, org, dir, 1, up));  // constant UVs
    CHECK(!uv_up([&](Vec3, Vec3) { return Hit{}; }, h0, org, dir, 1, up));          // probes miss on both sides
    VNEAR(up, (Vec3{9, 9, 9}), 0);  // untouched on failure
    VNEAR(world_up_on_plane(h0.normal), (Vec3{0, 1, 0}), 1e-6f);
}
TEST(up_horizontal_panel) {  // a table: normal = world up
    const Panel p = make_panel({0, 0.8f, -0.5f}, {0, 1, 0}, {0, 0, -1});  // top edge toward -z
    CHECK(p.n.y > 0.99f);
    const Vec3 w = world_up_on_plane(p.n);
    NEAR(length(w), 1.0, 1e-5);
    NEAR(dot(w, p.n), 0.0, 1e-5);
    VNEAR(w, (Vec3{1, 0, 0}), 1e-5f);  // documented fallback: +x
    const Vec3 nearly = normalized({0, 1, 0.03f});  // still inside the fallback cone
    NEAR(dot(world_up_on_plane(nearly), nearly), 0.0, 1e-5);
    VNEAR(up_of(p, {0, 0.83f, -0.5f}, {0, -1, 0}, 1), (Vec3{0, 0, -1}), 1e-3f);  // UV gradient still wins
    // gradient fallback result is finite and in-plane for a straight-down finger on a horizontal panel
    const Vec3 u = reproject_up({0, 1, 0}, p.n);  // degenerate cached up
    NEAR(length(u), 1.0, 1e-5);
    NEAR(dot(u, p.n), 0.0, 1e-5);
}
TEST(reproject_up) {
    const Vec3 n = normalized({0, 0.5f, 1});
    const Vec3 u = reproject_up({0, 1, 0.3f}, n);
    NEAR(dot(u, n), 0.0, 1e-5);
    NEAR(length(u), 1.0, 1e-5);
}

// ---------------------------------------------------------------- the dot
static void check_matrix(const DotMatrix& d, Vec3 point, Vec3 n, Vec3 up) {
    const Vec3 x{d.m[0][0], d.m[1][0], d.m[2][0]}, y{d.m[0][1], d.m[1][1], d.m[2][1]}, z{d.m[0][2], d.m[1][2], d.m[2][2]};
    NEAR(length(x), 1.0, 1e-5);
    NEAR(length(y), 1.0, 1e-5);
    NEAR(length(z), 1.0, 1e-5);
    NEAR(dot(x, y), 0.0, 1e-5);
    NEAR(dot(y, z), 0.0, 1e-5);
    NEAR(dot(x, z), 0.0, 1e-5);
    VNEAR(cross(x, y), z, 1e-5f);                // right-handed
    VNEAR(z, normalized(n), 1e-5f);              // +Z = normal
    VNEAR(y, up, 1e-4f);                         // +Y = panel up
    VNEAR((Vec3{d.m[0][3], d.m[1][3], d.m[2][3]}), point + normalized(n) * 0.002f, 1e-6f);  // lifted 2 mm
}
TEST(dot_matrix_orthonormal_right_handed) {
    check_matrix(dot_matrix({1, 2, 3}, {0, 0, 1}, {0, 1, 0}), {1, 2, 3}, {0, 0, 1}, {0, 1, 0});
    const Vec3 n = normalized({0.3f, 0.4f, 0.8f});
    const Vec3 up = reproject_up({0, 1, 0}, n);
    check_matrix(dot_matrix({-0.5f, 1.2f, -2}, n, up), {-0.5f, 1.2f, -2}, n, up);
    // x points right when the panel is seen from its front: up x n
    const DotMatrix d = dot_matrix({0, 0, 0}, {0, 0, 1}, {0, 1, 0});
    NEAR(d.m[0][0], 1.0, 1e-6);
}
TEST(dot_matrix_degenerate_up) {  // up parallel to the normal: still a valid frame
    const Vec3 n{0, 0, 1};
    const DotMatrix d = dot_matrix({0, 0, 0}, n, {0, 0, 1});
    const Vec3 x{d.m[0][0], d.m[1][0], d.m[2][0]}, y{d.m[0][1], d.m[1][1], d.m[2][1]}, z{d.m[0][2], d.m[1][2], d.m[2][2]};
    NEAR(length(x), 1.0, 1e-5);
    VNEAR(cross(x, y), z, 1e-5f);
    VNEAR(z, n, 1e-6f);
}
TEST(dot_width_and_style) {
    NEAR(dot_width(0.0f), 0.004, 1e-7);
    NEAR(dot_width(-0.01f), 0.004, 1e-7);
    NEAR(dot_width(0.03f), 0.009, 1e-7);
    NEAR(dot_width(0.5f), 0.015, 1e-7);
    NEAR(dot_width(NAN), 0.015, 1e-7);
    CHECK(dot_style(uint32_t(State::Hover)).cls == 0);
    CHECK(dot_style(uint32_t(State::Contact)).cls == 1);
    CHECK(dot_style(uint32_t(State::Hold)).cls == 1);
    CHECK(dot_style(uint32_t(State::Scroll)).cls == 2);
    CHECK(dot_style(uint32_t(State::Fling)).cls == 2);
    CHECK(dot_style(uint32_t(State::Hover)).a < dot_style(uint32_t(State::Contact)).a);
    CHECK(dot_style(uint32_t(State::Grab)).cls == 3);
}
TEST(dot_target_projects_touch_point) {
    const DotTarget a = dot_target({0.1f, 1.3f, -0.96f}, {0, 1.2f, -1.0f}, {0, 0, 1});
    NEAR(a.point.x, 0.1, 1e-6); NEAR(a.point.y, 1.3, 1e-6); NEAR(a.point.z, -1.0, 1e-6); NEAR(a.depth, 0.04, 1e-6);
    const DotTarget b = dot_target({0, 1.2f, -1.02f}, {0, 1.2f, -1.0f}, {0, 0, 1});  // behind: negative depth
    NEAR(b.point.z, -1.0, 1e-6); NEAR(b.depth, -0.02, 1e-6);
    // a tilted plane: the projection lies on it and the offset is along the normal
    const Vec3 n = normalized({1, 0, 1});
    const DotTarget c = dot_target({0.5f, 0, 0.5f}, {0, 0, 0}, n);
    NEAR(dot(c.point, n), 0.0, 1e-6); NEAR(c.depth, 0.70710678, 1e-5);
}
TEST(dot_visibility) {
    CHECK(!dot_visible(uint32_t(State::Off), 0.01f));
    CHECK(!dot_visible(uint32_t(State::Idle), 0.01f));
    CHECK(!dot_visible(99, 0.01f));
    CHECK(dot_visible(uint32_t(State::Hover), 0.03f));
    // Beta 5: only Hover shows the dot (SteamVR's own cursor marks Contact / Scroll / Hold / Fling / Grab)
    for (State s : {State::Contact, State::Scroll, State::Hold, State::Fling, State::Grab}) {
        CHECK(!dot_visible(uint32_t(s), 0.03f));
        CHECK(!dot_visible(uint32_t(s), -0.01f));
    }
    CHECK(!dot_visible(uint32_t(State::Hover), 0.20f));  // above the hover range
    CHECK(!dot_visible(uint32_t(State::Hover), NAN));
}

// ---------------------------------------------------------------- config
TEST(config_defaults) {
    const Config c = parse_config("");
    CHECK(c.use_candidates && c.dot && c.v_sign == 1.f && c.hz == 60 && c.extra_keys.empty() && c.exclude.empty());
}
TEST(config_full) {
    const Config c = parse_config(
        "# a comment\n"
        "  overlays =  a.b , c.d,, e  # trailing comment\n"
        "exclude=x\r\n"
        "\tcandidates = 0\n"
        "dot = off\n"
        "v_sign = -1\n"
        "hz = 90\n");
    CHECK((c.extra_keys == std::set<std::string>{"a.b", "c.d", "e"}));
    CHECK((c.exclude == std::set<std::string>{"x"}));
    CHECK(!c.use_candidates);
    CHECK(!c.dot);
    CHECK(c.v_sign == -1.f);
    CHECK(c.hz == 90);
}
TEST(config_bad_values_keep_defaults) {
    const Config c = parse_config(
        "dot = banana\n"
        "candidates = \n"
        "v_sign = abc\n"
        "v_sign = 0\n"
        "hz = nan\n"
        "unknown = 5\n"
        "no equals sign\n"
        "= novalue\n"
        "overlays =\n");
    CHECK(c.dot && c.use_candidates && c.v_sign == 1.f && c.hz == 60 && c.extra_keys.empty());
    CHECK(parse_config("hz = 5").hz == 10);      // clamped
    CHECK(parse_config("hz = 9999").hz == 500);
    CHECK(parse_config("v_sign = -0.5").v_sign == -1.f);
    CHECK(parse_config("dot = 0").dot == false);
    CHECK(parse_config("dot = TRUE").dot == true);
    CHECK(parse_config("hz = 60x").hz == 60);   // trailing junk: ignored, not half-parsed
    CHECK(parse_config("#dot = 0").dot == true);
    CHECK(parse_config("dot = 0 = 1").dot == true);  // "0 = 1" is not a bool
    CHECK(parse_config("dot=0\ndot=1").dot == true);  // last wins
}

// ---------------------------------------------------------------- PNG
static uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }

struct Decoded {
    bool ok = false;
    int w = 0, h = 0;
    std::vector<uint8_t> pixels;  // w*h*4
};
// Walks the chunks, checks every CRC, inflates the zlib stream (stored blocks only: that's all we write),
// checks the Adler-32 and un-filters (filter 0 only).
static Decoded decode_png(const std::vector<uint8_t>& png) {
    Decoded d;
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    if (png.size() < 8 || std::memcmp(png.data(), sig, 8) != 0) return d;
    size_t pos = 8;
    std::vector<uint8_t> idat;
    bool saw_end = false, saw_ihdr = false;
    int ct = -1, depth = -1;
    while (pos + 12 <= png.size()) {
        const uint32_t len = be32(&png[pos]);
        if (pos + 12 + len > png.size()) return d;
        const uint8_t* type = &png[pos + 4];
        if (be32(&png[pos + 8 + len]) != crc32_of(type, 4 + len)) return d;  // CRC over type + data
        const uint8_t* data = &png[pos + 8];
        if (!std::memcmp(type, "IHDR", 4)) {
            if (len != 13 || saw_ihdr || pos != 8) return d;
            saw_ihdr = true;
            d.w = int(be32(data)); d.h = int(be32(data + 4));
            depth = data[8]; ct = data[9];
            if (data[10] || data[11] || data[12]) return d;
        } else if (!std::memcmp(type, "IDAT", 4)) {
            idat.insert(idat.end(), data, data + len);
        } else if (!std::memcmp(type, "IEND", 4)) {
            if (len != 0) return d;
            saw_end = true;
            pos += 12;
            break;
        }
        pos += 12 + len;
    }
    if (!saw_end || pos != png.size() || depth != 8 || ct != 6) return d;
    // zlib: CMF/FLG
    if (idat.size() < 6 || (idat[0] & 0x0f) != 8 || ((idat[0] << 8) | idat[1]) % 31 != 0) return d;
    std::vector<uint8_t> raw;
    size_t i = 2;
    for (bool last = false; !last;) {
        if (i + 5 > idat.size()) return d;
        last = idat[i] & 1;
        if (((idat[i] >> 1) & 3) != 0) return d;  // stored only
        const unsigned n = idat[i + 1] | idat[i + 2] << 8, nn = idat[i + 3] | idat[i + 4] << 8;
        if ((n ^ 0xffff) != nn) return d;
        i += 5;
        if (i + n > idat.size()) return d;
        raw.insert(raw.end(), idat.begin() + i, idat.begin() + i + n);
        i += n;
    }
    if (i + 4 != idat.size()) return d;
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) { a = (a + c) % 65521; b = (b + a) % 65521; }
    if (be32(&idat[i]) != ((b << 16) | a)) return d;
    if (raw.size() != size_t(d.h) * (size_t(d.w) * 4 + 1)) return d;
    for (int y = 0; y < d.h; ++y) {
        const uint8_t* row = &raw[size_t(y) * (size_t(d.w) * 4 + 1)];
        if (row[0] != 0) return d;
        d.pixels.insert(d.pixels.end(), row + 1, row + 1 + size_t(d.w) * 4);
    }
    d.ok = true;
    return d;
}

TEST(crc32_known_values) {
    const uint8_t s[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    CHECK(crc32_of(s, 9) == 0xCBF43926u);
    CHECK(crc32_of(s, 0) == 0);
    const uint8_t iend[] = {'I', 'E', 'N', 'D'};
    CHECK(crc32_of(iend, 4) == 0xAE426082u);
}
TEST(png_dot_valid) {
    const auto png = make_dot_png();
    const Decoded d = decode_png(png);
    CHECK(d.ok);
    CHECK(d.w == 64 && d.h == 64);
    if (!d.ok) return;
    auto a = [&](int x, int y) { return d.pixels[(size_t(y) * 64 + x) * 4 + 3]; };
    CHECK(a(32, 32) == 255);  // solid core
    CHECK(a(0, 0) == 0);      // transparent corner
    CHECK(a(32, 1) < 255);    // feathered rim
    CHECK(d.pixels[(32 * 64 + 32) * 4] == 255);  // white
    CHECK(a(31, 32) == a(32, 32) || a(31, 32) > 200);
}
TEST(png_multi_block_and_corruption) {
    const int w = 100, h = 200;  // 80200 raw bytes: two stored blocks
    std::vector<uint8_t> px(size_t(w) * h * 4);
    for (size_t i = 0; i < px.size(); ++i) px[i] = uint8_t(i * 7 + (i >> 8));
    auto png = png_encode_rgba(w, h, px);
    const Decoded d = decode_png(png);
    CHECK(d.ok);
    CHECK(d.pixels == px);
    auto bad = png;  // flip a payload byte: CRC must catch it
    bad[bad.size() / 2] ^= 1;
    CHECK(!decode_png(bad).ok);
    bad = png;
    bad[0] = 0;
    CHECK(!decode_png(bad).ok);
    const Decoded e = decode_png(png_encode_rgba(1, 1, {1, 2, 3, 4}));
    CHECK(e.ok && e.pixels == (std::vector<uint8_t>{1, 2, 3, 4}));
}

TEST(ipc_budget_window) {
    IpcBudget b(5);
    b.tick(10.0);
    CHECK(!b.exhausted() && b.last_second() == 0);
    b.count(4);
    CHECK(!b.exhausted() && b.used() == 4);
    b.count();
    CHECK(b.exhausted());
    b.tick(10.5);
    CHECK(b.exhausted());  // same window
    b.count(3);            // over-spending (housekeeping) is still counted
    b.tick(11.01);
    CHECK(!b.exhausted() && b.used() == 0 && b.last_second() == 8);
    b.count(2);
    b.tick(13.5);  // a gap of 2 s or more: the last window is empty
    CHECK(b.last_second() == 0 && b.used() == 0);
    CHECK(b.total() == 10);
    b.set_limit(0);
    CHECK(b.limit() == 1);
}
TEST(ipc_budget_log_once_a_minute) {
    IpcBudget b(1);
    CHECK(b.should_log(100.0));
    CHECK(!b.should_log(100.1));
    CHECK(!b.should_log(159.9));
    CHECK(b.should_log(160.0));
}
TEST(config_ipc_budget) {
    CHECK(parse_config("").ipc_budget == 300);
    CHECK(parse_config("ipc_budget = 150").ipc_budget == 150);
    CHECK(parse_config("ipc_budget = 1").ipc_budget == 20);
    CHECK(parse_config("ipc_budget = abc").ipc_budget == 300);
}
static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> v;
    std::string cur;
    for (char c : line) {
        if (c == ',' || c == '\n') { v.push_back(cur); cur.clear(); }
        else cur += c;
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}
TEST(record_csv) {
    const auto hdr = split_csv(record_header() + "\n");
    CHECK(hdr.size() == 43);
    CHECK(hdr[0] == "t" && hdr[1] == "mode" && hdr[2] == "ipc_calls_last_s");
    CHECK(hdr[3] == "L_flags" && hdr[22] == "L_v" && hdr[23] == "R_flags" && hdr[42] == "R_v");
    RecordHand l, r;
    l.flags = 7; l.state = 2; l.tip = {0.1f, 0.2f, 0.3f}; l.dir = {0, 0, -1}; l.driver_depth = 0.05f;
    l.hit = true; l.overlay = 3; l.point = {1, 2, 3}; l.normal = {0, 0, 1}; l.depth = 0.0123f; l.u = 0.25f; l.v = 0.75f;
    r.flags = 1;  // tracked only, no hit, NaN depth
    const std::string line = record_line(12.3456, "touch", 281, l, r);
    CHECK(line.back() == '\n');
    const auto f = split_csv(line);
    CHECK(f.size() == 43);
    CHECK(f[0] == "12.346" && f[1] == "touch" && f[2] == "281");
    CHECK(f[3] == "7" && f[4] == "2" && f[5] == "0.1000" && f[10] == "-1.0000" && f[11] == "0.0500");
    CHECK(f[12] == "1" && f[13] == "3" && f[14] == "1.0000" && f[19] == "1.0000");  // plane_flags default 1
    CHECK(f[20] == "0.0123" && f[21] == "0.2500" && f[22] == "0.7500");
    CHECK(f[23] == "1" && f[24] == "0" && f[25] == "0.0000");  // R: flags, state, tip x
    CHECK(f[31] == "" && f[32] == "0" && f[33] == "-1");       // NaN driver depth empty; no hit
    for (int i = 34; i < 43; ++i) CHECK(f[i].empty());
}

TEST(record_plane_flags) {  // (beta 6) the hit column carries the plane flags
    RecordHand l, r;
    l.hit = true; l.plane_flags = 2 | 8; l.overlay = 1;
    r.hit = true; r.plane_flags = 1 | 4; r.overlay = 0;
    const auto f = split_csv(record_line(1.0, "touch", 0, l, r));
    CHECK(f.size() == 43);
    CHECK(f[12] == "11" && f[32] == "5");  // valid bit always set
}

TEST(config_beta6) {
    const Config d = parse_config("");
    CHECK(d.pinch_only.size() == 3 && std::fabs(d.margin_m - 0.12f) < 1e-6f && d.hold_max_s == 60);
    // the built-in handle boxes: the Steam bar's grab handle, a window's resize corner and grab handle
    CHECK(is_pinch_only(d.pinch_only, "valve.steam.gamepadui.bar", 0.49f, 0.07f));   // test 7
    CHECK(is_pinch_only(d.pinch_only, "valve.steam.gamepadui.bar", 0.51f, 0.01f));   // round B
    CHECK(!is_pinch_only(d.pinch_only, "valve.steam.gamepadui.bar", 0.15f, 0.68f));  // the Steam button
    CHECK(!is_pinch_only(d.pinch_only, "valve.steam.gamepadui.bar", 0.43f, 0.79f));
    CHECK(is_pinch_only(d.pinch_only, "gamescope.gamescope-0.window.61", 0.9987f, 0.0334f));  // round B resize corner
    CHECK(is_pinch_only(d.pinch_only, "gamescope.gamescope-0.window.61", 0.5f, 0.02f));
    CHECK(!is_pinch_only(d.pinch_only, "gamescope.gamescope-0.window.61", 0.5f, 0.3f));   // page content
    CHECK(!is_pinch_only(d.pinch_only, "gamescope.gamescope-0.window.61", 0.2f, 0.02f));
    CHECK(!is_pinch_only(d.pinch_only, "valve.steam.gamepadui.main", 0.99f, 0.01f));
    CHECK(is_tap_only(d.margin_pinch_only, "gamescope.gamescope-0.window.8") && !is_tap_only(d.margin_pinch_only, "valve.steam.gamepadui.main"));
    CHECK(is_tap_only(d.tap_only, "org.framekeyboard.panel") && is_tap_only(d.tap_only, "org.framekeyboard.resizer.0") &&
          !is_tap_only(d.tap_only, "gamescope.gamescope-0.window.8"));
    CHECK(parse_config("pinch_only_defaults = 0\n").pinch_only.empty());
    const Config c = parse_config(
        "pinch_only_defaults = 0\n"
        "pinch_only = valve.steam.gamepadui.floatingfooter@0.9/0/1/0.3, system.systemui*, bad@1/2/3, @0/0/1/1, x@a/b/c/d\n"
        "margin_m = 0.5\nhold_max_s = 0.1\n");
    CHECK(c.pinch_only.size() == 2);
    if (c.pinch_only.size() == 2) {
        CHECK(c.pinch_only[0].key == "valve.steam.gamepadui.floatingfooter" && !c.pinch_only[0].whole);
        NEAR(c.pinch_only[0].u0, 0.9, 1e-6); NEAR(c.pinch_only[0].v1, 0.3, 1e-6);
        CHECK(c.pinch_only[1].key == "system.systemui*" && c.pinch_only[1].whole);
    }
    NEAR(c.margin_m, 0.3, 1e-6);   // clamped
    CHECK(c.hold_max_s == 1.0);    // clamped
    // a reversed box is normalised
    Config::PinchRule r;
    CHECK(parse_pinch_rule("k@1/0.5/0.8/0.2", r) && !r.whole);
    NEAR(r.u0, 0.8, 1e-6); NEAR(r.u1, 1.0, 1e-6); NEAR(r.v0, 0.2, 1e-6); NEAR(r.v1, 0.5, 1e-6);
    CHECK(!parse_pinch_rule("k@1/2/3/4/5", r));
    CHECK(!parse_pinch_rule("a b", r));
}

TEST(pinch_only_rules) {
    const Config c = parse_config("pinch_only = foot@0.9/0/1/0.3, valve.steam.gamepadui.barpopup.*\n");
    CHECK(is_pinch_only(c.pinch_only, "foot", 0.95f, 0.1f));
    CHECK(!is_pinch_only(c.pinch_only, "foot", 0.5f, 0.1f));
    CHECK(!is_pinch_only(c.pinch_only, "foot", NAN, 0.1f));
    CHECK(!is_pinch_only(c.pinch_only, "footer", 0.95f, 0.1f));
    CHECK(is_pinch_only(c.pinch_only, "valve.steam.gamepadui.barpopup.25380001", 0.5f, 0.5f));
    CHECK(!is_pinch_only(c.pinch_only, "valve.steam.gamepadui.bar", 0.5f, 0.5f));
    CHECK(!is_pinch_only({}, "foot", 0.95f, 0.1f));
    CHECK(key_matches("*", "anything"));
}

TEST(held_states) {
    for (uint32_t st : {3u, 4u, 5u, 7u}) CHECK(held_state(st));
    for (uint32_t st : {0u, 1u, 2u, 6u, 8u}) CHECK(!held_state(st));
    CHECK(held_state(uint32_t(State::Contact)) && held_state(uint32_t(State::Scroll)) && held_state(uint32_t(State::Hold)) &&
          held_state(uint32_t(State::Grab)) && !held_state(uint32_t(State::Fling)) && !held_state(uint32_t(State::Hover)));
}

TEST(edge_margin) {
    // Panel z = -1 facing +z, the anchor ray hit at (0.3, 1.2, -1) (the edge). Tip 5 cm in front.
    const Vec3 org{0.3f, 1.2f, -0.8f};
    const Hit h = make_hit({0.3f, 1.2f, -1}, {0, 0, 1}, 0.99f, 0.5f, 0.2f, org);
    Vec3 proj; float depth = 0;
    CHECK(in_margin(h, {0.38f, 1.2f, -0.95f}, 0.12f, proj, depth));  // 8 cm past the edge
    NEAR(depth, 0.05, 1e-5); NEAR(proj.x, 0.38, 1e-5); NEAR(proj.z, -1, 1e-5);
    CHECK(!in_margin(h, {0.45f, 1.2f, -0.95f}, 0.12f, proj, depth));  // 15 cm: too far
    CHECK(!in_margin(h, {0.35f, 1.2f, -0.70f}, 0.12f, proj, depth));  // 30 cm in front: out of depth range
    CHECK(in_margin(h, {0.35f, 1.2f, -1.10f}, 0.12f, proj, depth));   // 10 cm behind: push-through range
    CHECK(!in_margin(h, {0.35f, 1.2f, -0.95f}, 0.0f, proj, depth));   // margin off
    CHECK(!in_margin(Hit{}, {0.35f, 1.2f, -0.95f}, 0.12f, proj, depth));
}

TEST(steam_session_keys) {
    // Names as vrcompositor logged them on the Frame (2026-12-14)
    CHECK(name_id("SteamVR - valve.steam.gamepadui.floatingfooter (24230004)") == 24230004ull);
    CHECK(name_id("SteamVR - valve.steam.gamepadui.frame.menu.24230005 (24230005)  ") == 24230005ull);
    CHECK(name_id("SteamVR") == 0 && name_id("") == 0 && name_id("x (12a4)") == 0 && name_id("x ()") == 0);
    CHECK(name_id("x (123") == 0 && name_id("x 123)") == 0);
    CHECK(name_id("x (99999999999999999999)") == 0);  // too long
    const auto k = steam_popup_keys(24230004ull);
    CHECK(k.size() == size_t(2 * kPopupSuffixes));
    auto has = [&](const char* key) { return std::find(k.begin(), k.end(), std::string(key)) != k.end(); };
    CHECK(has("valve.steam.gamepadui.barpopup.24230001"));    // the Steam-button menu
    CHECK(has("valve.steam.gamepadui.frame.menu.24230005"));  // a window's More Options menu
    CHECK(has("valve.steam.gamepadui.barpopup.24230006"));    // seen as barpopup.25380006
    CHECK(!has("valve.steam.gamepadui.tooltip.24230002"));    // tooltips: no targets
    CHECK(steam_popup_keys(123).empty());
}

int main() {
    for (const auto& t : tests()) {
        const int before = g_failed;
        ++g_tests;
        t.fn();
        std::printf("%s %s\n", g_failed == before ? "ok  " : "FAIL", t.name);
    }
    std::printf("%d tests, %d checks, %d failed\n", g_tests, g_checks, g_failed);
    return g_failed ? 1 : 0;
}
