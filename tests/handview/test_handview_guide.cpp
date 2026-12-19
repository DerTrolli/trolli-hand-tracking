// Offline check of patch 0006 (guide hands) on a software GPU (lavapipe): with hand_model = solid in driver.txt, a
// packet flagged as a guide (flags & 1) is drawn as the see-through ghost in its side's color (left blue, right
// orange), a normal packet is still solid gray, and two guide hands in one picture (patch 0005) keep their colors.
// Writes PNGs to the directory given.
#include <cstddef>
#include "hv_harness.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb/stb_image_write.h"

struct Stats {
    long n = 0, opaque = 0;
    double r = 0, g = 0, b = 0, a = 0;  // sums over drawn pixels, color un-premultiplied (0-255)
    long blue = 0, orange = 0, gray = 0;
};
// Drawn pixels (alpha > 8) in columns [x0, x1).
static Stats stats(const std::vector<uint8_t>& im, uint32_t w, uint32_t x0, uint32_t x1) {
    Stats s;
    for (size_t i = 0; i < im.size(); i += 4) {
        uint32_t x = (i / 4) % w;
        if (x < x0 || x >= x1 || im[i + 3] <= 8) continue;
        double a = im[i + 3] / 255.0, r = im[i] / a, g = im[i + 1] / a, b = im[i + 2] / a;
        ++s.n, s.opaque += im[i + 3] >= 250;
        s.r += r, s.g += g, s.b += b, s.a += im[i + 3];
        if (b > r + 50 && b > g) ++s.blue;
        if (r > b + 80 && r > g + 30) ++s.orange;
        if (std::fabs(r - g) < 25 && std::fabs(g - b) < 25) ++s.gray;
    }
    return s;
}

int main(int argc, char** argv) {
    // The wire: side 8, valid 9, held 10, flags 11 (the recording app writes the guide bits to byte 11).
    static_assert(offsetof(debugview::HandPacket, flags) == 11 && offsetof(debugview::HandPacket, held) == 10, "guide flag byte");
    const char* out = argc > 1 ? argv[1] : "/tmp/t";
    int fails = 0;
    auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); fails += !ok; };
    // driver.txt as Trolli's: solid hands, always.
    Config cfg;
    cfg.parse("hand_model = solid\nhand_model_when = always\n");
    Overrides ov;
    Settings st = resolve(cfg, ov);
    check(st.look == "solid", "settings: hand_model = solid");
    check(std::fabs(st.guide_body - 0.26f) < 1e-6 && std::fabs(st.guide_edge - 0.95f) < 1e-6, "guide body 0.26, edge 0.95 by default");
    check(std::fabs(st.guide_color[0][2] - 0xE6 / 255.0f) < 1e-3 && std::fabs(st.guide_color[1][0] - 1.0f) < 1e-3,
          "guide colors 408CE6 / FF9933 by default");
    {
        Config c2;
        c2.parse("hand_model = glove\nhand_guide_color_left = 00ff00\nhand_guide_color_right = bad\nhand_guide_body = 3\n");
        Settings s2 = resolve(c2, ov);
        check(s2.guide_color[0][1] == 1.0f && s2.guide_color[0][0] == 0.0f, "hand_guide_color_left = 00ff00 is read");
        check(std::fabs(s2.guide_color[1][0] - 1.0f) < 1e-3, "a bad color keeps the default");
        check(s2.guide_body == 1.0f, "body is limited to 0-1");
    }

    Harness h;
    std::string err;
    if (!h.init(512, err)) { std::fprintf(stderr, "vk: %s\n", err.c_str()); return 1; }
    const uint32_t E = h.eye;
    Vec3 eyes[2] = {{-0.032f, 1.6f, 0}, {0.032f, 1.6f, 0}}, mid{0, 1.6f, 0};
    Vec3 up{0, 1, 0}, rt{1, 0, 0};
    const float D = 0.40f, y = 1.30f;
    auto L = [&](bool guide, float x = -0.14f) { return h.place(0, {x, y, -D}, up, rt * -1.0f, guide); };
    auto R = [&](bool guide, float x = 0.14f) { return h.place(1, {x, y, -D}, up, rt * -1.0f, guide); };
    auto quad = [&](float width) { return quad_facing({0, y + 0.1f, -D}, mid, width); };
    auto save = [&](const char* name, const std::vector<uint8_t>& im) {  // over a dark gray, as the headset's picture
        std::vector<uint8_t> o(im.size());
        for (size_t i = 0; i < im.size(); i += 4) {
            for (int k = 0; k < 3; ++k) o[i + k] = uint8_t(std::min(255, im[i + k] + 40 * (255 - im[i + 3]) / 255));
            o[i + 3] = 255;
        }
        std::string p = std::string(out) + "/" + name;
        stbi_write_png(p.c_str(), E, E, 4, o.data(), E * 4);
    };

    // 1. Two hands apart (two pictures in the viewer, here side by side in one for the PNG): the guide pair, and a normal pair.
    auto gl = h.draw({L(true)}, quad(0.6f), eyes, st), gr = h.draw({R(true)}, quad(0.6f), eyes, st);
    auto nl = h.draw({L(false)}, quad(0.6f), eyes, st), nr = h.draw({R(false)}, quad(0.6f), eyes, st);
    Stats sgl = stats(gl, E, 0, E), sgr = stats(gr, E, 0, E), snl = stats(nl, E, 0, E), snr = stats(nr, E, 0, E);
    std::printf("guide left: %ld px, mean rgb %.0f %.0f %.0f alpha %.0f, %ld opaque, %ld blue\n", sgl.n, sgl.r / sgl.n,
                sgl.g / sgl.n, sgl.b / sgl.n, sgl.a / sgl.n, sgl.opaque, sgl.blue);
    std::printf("guide right: %ld px, mean rgb %.0f %.0f %.0f alpha %.0f, %ld opaque, %ld orange\n", sgr.n, sgr.r / sgr.n,
                sgr.g / sgr.n, sgr.b / sgr.n, sgr.a / sgr.n, sgr.opaque, sgr.orange);
    std::printf("normal left: %ld px, mean rgb %.0f %.0f %.0f alpha %.0f, %ld opaque\n", snl.n, snl.r / snl.n, snl.g / snl.n,
                snl.b / snl.n, snl.a / snl.n, snl.opaque);
    check(sgl.n > 4000 && sgr.n > 4000, "guide hands are drawn (areas)");
    check(sgl.blue > sgl.n * 0.9 && sgl.b / sgl.n > sgl.r / sgl.n + 60, "left guide is blueish (hand_model = solid)");
    check(sgr.orange > sgr.n * 0.9 && sgr.r / sgr.n > sgr.b / sgr.n + 100, "right guide is orange (hand_model = solid)");
    check(sgl.a / sgl.n < 0.6 * 255 && sgr.a / sgr.n < 0.6 * 255, "guide hands are translucent (mean alpha under 0.6)");
    check(sgl.opaque < sgl.n * 0.05 && sgr.opaque < sgr.n * 0.05, "no solid pixels in a guide hand but its marks, ring and dot (under 5%)");
    check(snl.n > 4000 && snl.opaque > snl.n * 0.8, "normal hand is solid (hand_model = solid, as before)");
    check(snl.gray > snl.n * 0.9 && snr.gray > snr.n * 0.9 && snl.r / snl.n < 110, "normal hand is dark gray");
    // The guide is the same hand model shape as the solid: same silhouette (areas within 5%).
    check(std::labs(sgl.n - snl.n) < snl.n / 20, "guide silhouette = the solid hand's (generic model fitted to joints)");

    // 2. Normal after guide: the flag is per packet (last[side] = packet), nothing sticks.
    {
        debugview::HandPacket last[2];
        last[0] = L(true);
        check(is_guide(last[0]), "guide packet is a guide");
        last[0] = L(false);
        check(!is_guide(last[0]), "the next normal packet is not (the flag doesn't stick)");
        auto again = h.draw({last[0]}, quad(0.6f), eyes, st);
        Stats sa = stats(again, E, 0, E);
        check(sa.opaque > sa.n * 0.8, "and it draws solid again");
        debugview::HandPacket p = L(false);
        p.flags = 2;  // other bits are not ours
        check(!is_guide(p), "only bit 0 of flags is the guide flag");
    }

    // 2b. Own slots (Dec 18 headset demo: the guide and a tracked right hand took turns per packet): the tracked hand
    // wins while it is live, the guide shows when it isn't, and a guide packet never replaces a tracked one.
    {
        using C = std::chrono::steady_clock;
        const C::time_point t0 = C::now(), ms = t0;
        auto at = [&](int m) { return ms + std::chrono::milliseconds(m); };
        check(pick_slot(true, at(0), true, at(5), at(10)) == 0, "tracked and guide both live: the tracked hand");
        int flips = 0, prev = -1;
        for (int m = 0; m < 1000; m += 7) {     // packets interleaved: tracked at 72 Hz, guide at 60 Hz
            const int k = pick_slot(true, at(m - m % 14), true, at(m - m % 16), at(m));
            if (prev >= 0 && k != prev) ++flips;
            prev = k;
        }
        check(flips == 0, "interleaved packets: no flicker between the two");
        check(pick_slot(true, at(0), true, at(400), at(450)) == 1, "tracked hand gone 450 ms: the guide shows");
        check(pick_slot(false, at(440), true, at(400), at(450)) == 1, "tracked hand lost (valid 0): the guide shows");
        check(pick_slot(true, at(440), false, at(445), at(450)) == 0, "a guide hide (valid 0) leaves the tracked hand");
        check(pick_slot(false, at(100), false, at(200), at(250)) == 1, "neither live: the newest packet (its valid 0 hides)");
        check(pick_slot(false, at(0), false, at(0), at(500)) == 0, "nothing ever heard: slot 0 (valid 0, nothing drawn)");
    }

    // 2c. In place (flags bit 1, live position check, Dec 18): outline and marks turn GREEN, thicker; the body keeps
    // its side's color.
    {
        auto okp = [&](debugview::HandPacket p) { p.flags |= 2; return p; };
        check(is_guide_ok(okp(L(true))) && !is_guide_ok(L(true)) && !is_guide_ok(okp(L(false))),
              "in place = guide bit and ok bit (a normal hand never is)");
        auto plain = h.draw({L(true)}, quad(0.6f), eyes, st);
        auto ok = h.draw({okp(L(true))}, quad(0.6f), eyes, st);
        save("guide_in_place_left.png", ok);
        Stats sp = stats(plain, E, 0, E), so = stats(ok, E, 0, E);
        std::printf("left guide plain rgb %.0f %.0f %.0f, in place %.0f %.0f %.0f\n", sp.r / sp.n, sp.g / sp.n, sp.b / sp.n,
                    so.r / so.n, so.g / so.n, so.b / so.n);
        long green_plain = 0, green_ok = 0;
        for (auto* im : {&plain, &ok})
            for (size_t i = 0; i < im->size(); i += 4)
                if ((*im)[i + 3] > 8 && (*im)[i + 1] > (*im)[i] + 40 && (*im)[i + 1] > (*im)[i + 2] + 20)
                    ++(im == &plain ? green_plain : green_ok);
        std::printf("green pixels: plain %ld, in place %ld\n", green_plain, green_ok);
        check(green_plain < 50 && green_ok > 400, "in place: a green outline and ring appear");
        check(std::labs(so.n - sp.n) < sp.n / 10, "same silhouette in place");
        check(so.b / so.n > so.r / so.n + 20, "in place the left body stays blueish (side still readable)");
    }

    // 3. Both hands in one picture (patch 0005): guide pair, and a guide next to a normal hand.
    Quad qm = quad(0.45f);
    auto gp = h.draw({L(true, -0.07f), R(true, 0.07f)}, qm, eyes, st);
    Stats a = stats(gp, E, 0, E);
    // Left hand's side of the picture is blue, right's orange: compare by hand position in the picture.
    Stats left_half = stats(gp, E, 0, E / 2), right_half = stats(gp, E, E / 2, E);
    std::printf("merged guide pair: %ld px; left half blue %ld orange %ld, right half blue %ld orange %ld\n", a.n,
                left_half.blue, left_half.orange, right_half.blue, right_half.orange);
    check(left_half.blue > 2000 && right_half.orange > 2000, "merged pair: left blue, right orange");
    check(left_half.orange < left_half.blue / 10 && right_half.blue < right_half.orange / 10,
          "merged pair: no color bleed between the hands");
    auto mixed = h.draw({L(true, -0.07f), R(false, 0.07f)}, qm, eyes, st);
    Stats ml = stats(mixed, E, 0, E / 2), mr = stats(mixed, E, E / 2, E);
    std::printf("merged guide left + normal right: left half blue %ld (%ld opaque), right half gray %ld (%ld opaque of %ld)\n",
                ml.blue, ml.opaque, mr.gray, mr.opaque, mr.n);
    check(ml.blue > 2000 && ml.opaque < ml.n * 0.05, "merged: the guide hand keeps its ghost look");
    check(mr.n > 2000 && mr.opaque > mr.n * 0.8 && mr.gray > mr.n * 0.9, "merged: the normal hand keeps the solid look");
    auto mixed2 = h.draw({R(false, 0.07f), L(true, -0.07f)}, qm, eyes, st);  // the other draw order
    Stats ml2 = stats(mixed2, E, 0, E / 2), mr2 = stats(mixed2, E, E / 2, E);
    check(ml2.blue > 2000 && mr2.opaque > mr2.n * 0.8, "merged: the same in the other draw order");

    // 4. The same with hand_model = ghost and glove in driver.txt: the guide is the same (here: ghost and solid settings
    // of the user's own hands both leave the guide alone).
    {
        Config cg;
        cg.parse("hand_model = ghost\nhand_color = ff0000\nhand_edge_color = 00ff00\n");
        Settings sg = resolve(cg, ov);
        auto g2 = h.draw({L(true)}, quad(0.6f), eyes, sg);
        Stats s2 = stats(g2, E, 0, E);
        check(s2.blue > s2.n * 0.9, "hand_model = ghost with hand_color red: the guide is still blue");
        Config cc;
        cc.parse("hand_model = capsules\n");
        Settings sc = resolve(cc, ov);
        auto g3 = h.draw({R(true)}, quad(0.6f), eyes, sc);
        Stats s3 = stats(g3, E, 0, E);
        check(s3.orange > s3.n * 0.9, "hand_model = capsules: the guide is still an orange ghost");
    }


    // 5. Facing cues (guide hands only): a light ring on the back of the palm and a small filled dot on the palm, both
    // depth tested against the hand: the back to the eye shows the ring, the palm to the eye shows the dot, never both.
    // Right and left, open / fist / pinch, at 0.38 m and 0.63 m, and a hand 1.3x the generic size. A cue pixel is an
    // opaque, near-white pixel (the ghost itself has none). Ring or dot: the cue pixels' centroid is empty in a ring and
    // filled in a dot.
    struct Cue { long n = 0; bool filled = false; int w = 0, h = 0; };
    auto cue = [&](const std::vector<uint8_t>& im) {
        Cue c;
        double sx = 0, sy = 0;
        int x0 = 1 << 30, x1 = -1, y0 = 1 << 30, y1 = -1;
        auto is = [&](uint32_t x, uint32_t y) {
            size_t i = (size_t(y) * E + x) * 4;
            return im[i + 3] >= 250 && std::min({im[i], im[i + 1], im[i + 2]}) >= 215;
        };
        for (uint32_t y = 0; y < E; ++y)
            for (uint32_t x = 0; x < E; ++x)
                if (is(x, y)) { ++c.n, sx += x, sy += y, x0 = std::min<int>(x0, x), x1 = std::max<int>(x1, x), y0 = std::min<int>(y0, y), y1 = std::max<int>(y1, y); }
        if (c.n) {
            int cx = int(sx / c.n + 0.5), cy = int(sy / c.n + 0.5);
            c.filled = is(cx, cy) && is(cx + 1, cy) && is(cx - 1, cy) && is(cx, cy + 1) && is(cx, cy - 1);
            c.w = x1 - x0 + 1, c.h = y1 - y0 + 1;
        }
        return c;
    };
    auto cuepx = [&](const std::vector<uint8_t>& im) { return cue(im).n; };
    auto rot = [&](Vec3 p, Vec3 pivot, Vec3 axis, float ang) {  // Rodrigues
        Vec3 v = p - pivot;
        return pivot + v * std::cos(ang) + cross(axis, v) * std::sin(ang) + axis * (dot(axis, v) * (1 - std::cos(ang)));
    };
    auto setj = [&](debugview::HandPacket& hp, int j, Vec3 p) { hp.joints[j][0] = p.x, hp.joints[j][1] = p.y, hp.joints[j][2] = p.z; };
    // Bend a finger (first joint index b = its metacarpal) by the three angles (radians, towards the palm).
    auto curl = [&](debugview::HandPacket& hp, int b, int n, const float* ang, Vec3 axis, float sg) {
        for (int k = 0; k < n; ++k) {
            Vec3 pv = v3(hp.joints[b + 1 + k]);
            for (int j = b + 2 + k; j <= b + n + 1; ++j) setj(hp, j, rot(v3(hp.joints[j]), pv, axis, sg * ang[k]));
        }
    };
    enum Pose { Open, Fist, Pinch };
    // scale: the hand's size against the generic one (all joints about the wrist).
    auto pose = [&](int side, bool back, Pose ps, float D5, float scale = 1.0f) {
        const float y5 = 1.5f;
        Vec3 N = (back == (side == 0)) ? Vec3{0, 0, 1} : Vec3{0, 0, -1};  // the left model's back is its +n
        Vec3 F = up, A = cross(N, F);
        debugview::HandPacket hp = h.place(side, {0, y5, -D5}, F, A, true);
        const float sg = side == 0 ? 1.0f : -1.0f;  // positive turn about A: towards -N (left's palm); right's palm is +N
        if (ps == Fist) {
            const float a[3] = {1.45f, 1.55f, 1.0f}, t[2] = {0.5f, 0.6f};
            for (int b : {6, 11, 16, 21}) curl(hp, b, 3, a, A, sg);
            // the thumb folds over the fingers: bend its joints a little across
            curl(hp, 2, 2, t, A, sg);
        } else if (ps == Pinch) {
            const float a[3] = {0.9f, 0.9f, 0.5f};
            curl(hp, 6, 3, a, A, sg);
            const float c[3] = {1.3f, 1.4f, 1.0f};
            for (int b : {11, 16, 21}) curl(hp, b, 3, c, A, sg);
            Vec3 piv = v3(hp.joints[2]), tt = v3(hp.joints[5]), goal = v3(hp.joints[10]);
            Vec3 u = normalize(tt - piv, {0, 1, 0}), w = normalize(goal - piv, {0, 1, 0});
            Vec3 ax = normalize(cross(u, w), {0, 0, 1});
            float ang = std::acos(std::clamp(dot(u, w), -1.0f, 1.0f));
            for (int j = 3; j <= 5; ++j) setj(hp, j, rot(v3(hp.joints[j]), piv, ax, ang));
        }
        if (scale != 1.0f) {
            Vec3 w0 = v3(hp.joints[1]);
            for (int j = 0; j < 26; ++j) setj(hp, j, w0 + (v3(hp.joints[j]) - w0) * scale);
        }
        return hp;
    };
    struct Panel { const char* name; int side; bool back; Pose ps; float scale; Cue c; };
    long min_back = 1 << 30, min_palm = 1 << 30;
    for (float Dd : {0.38f, 0.63f}) {
        for (float scale : {1.0f, 1.3f}) {
            const float w5 = 0.36f * Dd / 0.38f * (scale > 1 ? 1.3f : 1.0f);
            Quad q5 = quad_facing({0, 1.6f, -Dd}, mid, w5);
            std::vector<Panel> ps;
            const char* pn[3] = {"open", "fist", "pinch"};
            for (int p = 0; p < 3; ++p)
                for (int side : {1, 0})
                    for (bool back : {true, false}) ps.push_back({pn[p], side, back, Pose(p), scale, {}});
            std::vector<uint8_t> sheet(E * 4 * E * 3 * 4, 0);
            int idx = 0;
            for (auto& pa : ps) {
                auto im = h.draw({pose(pa.side, pa.back, pa.ps, Dd, scale)}, q5, eyes, st);
                pa.c = cue(im);
                Stats sa = stats(im, E, 0, E);
                char msg[200];
                std::snprintf(msg, sizeof msg, "%s %s hand x%.1f, %s facing the eye, %.2f m: %ld cue pixels (%s, %dx%d px; hand %ld px)", pa.name,
                              pa.side ? "right" : "left", scale, pa.back ? "back" : "palm", Dd, pa.c.n, pa.c.filled ? "dot" : "ring", pa.c.w, pa.c.h, sa.n);
                std::printf("%s\n", msg);
                if (pa.back) { check(pa.c.n >= 20 && !pa.c.filled, (std::string("ring only: ") + msg).c_str()); min_back = std::min(min_back, pa.c.n); }
                else { check(pa.c.n >= 30 && pa.c.filled, (std::string("dot only: ") + msg).c_str()); min_palm = std::min(min_palm, pa.c.n); }
                check(sa.n > 1500, "hand is drawn");
                // composite over the dark gray into the sheet cell
                int cx = idx % 4, cy = idx / 4;
                for (uint32_t yy = 0; yy < E; ++yy)
                    for (uint32_t xx = 0; xx < E; ++xx) {
                        size_t si = (yy * E + xx) * 4, di = ((cy * E + yy) * E * 4 + cx * E + xx) * 4;
                        for (int k = 0; k < 3; ++k) sheet[di + k] = uint8_t(std::min(255, im[si + k] + 40 * (255 - im[si + 3]) / 255));
                        sheet[di + 3] = 255;
                    }
                ++idx;
            }
            std::string pth = std::string(out) + (Dd < 0.5f ? "/guide_marks_038m" : "/guide_marks_063m") + (scale > 1 ? "_big.png" : ".png");
            stbi_write_png(pth.c_str(), E * 4, E * 3, 4, sheet.data(), E * 4 * 4);
        }
    }
    std::printf("fewest cue pixels: ring %ld, dot %ld\n", min_back, min_palm);
    // A normal hand has no marks; a merged guide pair has each hand's own.
    {
        auto nm = h.draw({h.place(1, {0, 1.5f, -0.38f}, up, rt * 1.0f, false)}, quad_facing({0, 1.6f, -0.38f}, mid, 0.36f), eyes, st);
        check(cuepx(nm) == 0, "a normal hand (back facing) has no ring or dot");
        auto np = h.draw({h.place(1, {0, 1.5f, -0.38f}, up, rt * -1.0f, false)}, quad_facing({0, 1.6f, -0.38f}, mid, 0.36f), eyes, st);
        check(cuepx(np) == 0, "a normal hand (palm facing) has no ring or dot");
        Quad qm2 = quad_facing({0, 1.6f, -0.45f}, mid, 0.5f);
        for (bool back : {true, false}) {
            auto a1 = pose(0, back, Open, 0.45f), b1 = pose(1, back, Open, 0.45f);
            for (int j = 0; j < 26; ++j) a1.joints[j][0] -= 0.09f, b1.joints[j][0] += 0.09f;
            auto mg = h.draw({a1, b1}, qm2, eyes, st);
            Cue cl, cr;
            {  // each half on its own: blank the other half
                auto half = [&](bool left) {
                    std::vector<uint8_t> t = mg;
                    for (uint32_t y = 0; y < E; ++y)
                        for (uint32_t x = 0; x < E; ++x)
                            if ((x < E / 2) != left) std::fill_n(&t[(size_t(y) * E + x) * 4], 4, uint8_t(0));
                    return cue(t);
                };
                cl = half(true), cr = half(false);
            }
            std::printf("merged %s-facing pair: cue pixels left half %ld (%s), right half %ld (%s)\n", back ? "back" : "palm",
                        cl.n, cl.filled ? "dot" : "ring", cr.n, cr.filled ? "dot" : "ring");
            if (back) check(cl.n >= 20 && cr.n >= 20 && !cl.filled && !cr.filled, "merged pair, backs to the eye: each hand has its own ring, no dot");
            else check(cl.n >= 30 && cr.n >= 30 && cl.filled && cr.filled, "merged pair, palms to the eye: each hand has its own dot, no ring");
            if (back) save("guide_marks_merged_backs.png", mg);
            else save("guide_marks_merged_palms.png", mg);
        }
    }

    // 6. A guide hand in front of a real hand in one picture (patch 0005 merge) doesn't hide it: the guide's depth is
    // not in the pre-fill, the real hand is drawn first and the translucent guide lands over it. The real hand's own
    // pixels stay opaque under the guide; a guide behind the real hand is hidden by it as before.
    {
        Quad q6 = quad_facing({0, 1.5f + 0.1f, -0.40f}, mid, 0.5f);
        auto real_hand = [&](float z) { return h.place(1, {0.0f, 1.45f, z}, up, rt * -1.0f, false); };
        auto guide_hand = [&](float z) { return h.place(0, {0.0f, 1.45f, z}, up, rt * -1.0f, true); };
        auto opaque_mask = [&](const std::vector<uint8_t>& im) {
            std::vector<char> m(E * E);
            for (size_t i = 0; i < m.size(); ++i) m[i] = im[i * 4 + 3] >= 250;
            return m;
        };
        auto alone = h.draw({real_hand(-0.45f)}, q6, eyes, st);
        auto am = opaque_mask(alone);
        long an = std::count(am.begin(), am.end(), 1);
        auto in_front = h.draw({real_hand(-0.45f), guide_hand(-0.30f)}, q6, eyes, st);
        auto in_front2 = h.draw({guide_hand(-0.30f), real_hand(-0.45f)}, q6, eyes, st);  // the other draw order
        auto behind = h.draw({real_hand(-0.30f), guide_hand(-0.45f)}, q6, eyes, st);
        auto real_near = h.draw({real_hand(-0.30f)}, q6, eyes, st);
        auto kept = [&](const std::vector<uint8_t>& im, const std::vector<char>& ref) {
            long a = 0, b = 0;
            for (size_t i = 0; i < ref.size(); ++i)
                if (ref[i]) ++a, b += im[i * 4 + 3] >= 250;
            return a ? double(b) / a : 0.0;
        };
        // Where the guide is in front of the real hand (its mesh covers those pixels), compare the colour too: the real
        // hand is dark gray (38,39,40), a guide over it only tints it blue; with the old pre-fill its pixels were just
        // the guide's own translucent colour (alpha under 0.3).
        double k1 = kept(in_front, am), k2 = kept(in_front2, am);
        auto gonly = h.draw({guide_hand(-0.30f)}, q6, eyes, st);
        long gn = 0, gcover = 0;
        for (size_t i = 0; i < am.size(); ++i)
            if (am[i] && gonly[i * 4 + 3] > 8) ++gcover;
        for (size_t i = 0; i < am.size(); ++i) gn += gonly[i * 4 + 3] > 8;
        std::printf("real hand alone: %ld opaque px, the guide in front covers %ld of them (guide %ld px); kept opaque: %.3f / %.3f (other order)\n",
                    an, gcover, gn, k1, k2);
        check(an > 1500 && gcover > an / 3, "setup: the guide in front covers a good part of the real hand");
        check(k1 > 0.97 && k2 > 0.97, "a guide in front of a real hand in one picture does not hide it (opaque pixels kept, either order)");
        auto rm = opaque_mask(real_near);
        double kb = kept(behind, rm);
        std::printf("real hand in front of the guide: kept opaque %.3f\n", kb);
        check(kb > 0.97, "a guide behind a real hand is still hidden by it");
        // Its own look kept: still a front surface only (no solid pixels but the marks, and not a double layer).
        Stats sg = stats(gonly, E, 0, E);
        check(sg.opaque < sg.n * 0.05, "the guide drawn colour-only still has no solid pixels but its marks");
        save("guide_over_real_merged.png", in_front);
        save("guide_behind_real_merged.png", behind);
    }

    // PNGs: guide pair side by side, normal next to guide, merged pairs.
    auto both = [&](const std::vector<uint8_t>& l, const std::vector<uint8_t>& r) {
        std::vector<uint8_t> o(l.size());
        for (size_t i = 0; i < l.size(); i += 4)  // premultiplied "over" of two pictures of the same quad
            for (int k = 0; k < 4; ++k) o[i + k] = uint8_t(std::min(255, r[i + k] + l[i + k] * (255 - r[i + 3]) / 255));
        return o;
    };
    save("guide_apart.png", both(gl, gr));
    save("normal_solid_apart.png", both(nl, nr));
    save("guide_merged_pair.png", gp);
    save("guide_and_normal_merged.png", mixed);
    return fails;
}
