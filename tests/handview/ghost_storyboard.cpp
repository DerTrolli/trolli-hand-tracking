// Renders what the wearer sees of the pose guide (docs/GHOST-HAND.md), one PNG per frame, offline on a software GPU
// (lavapipe), with fht_handview's own drawing code and patch 0006's guide look: both guide hands as ghosts in their
// side's color on dark gray, the left eye's picture through one wide quad covering +-55 degrees, a thin frame at
// +-50 degrees (the visible display) and small crosses where the frame's "dots" project.
//
//   ghost_storyboard <storyboard.json> <out dir>     writes <out dir>/<take id>_<frame, 2 digits>.png
//   ghost_storyboard --make-sample <file.json>       a small sample (UmeFrame's synthetic hand, 0.38 m ahead)
//
// The file (recorder/handrec/ghost.py storyboard writes it), meters, in the head's frame: origin between the eyes,
// -Z forward, +Y up, +X right:
//   { "eyes": [[-0.032,0,0], [0.032,0,0]],            (optional, these are the defaults)
//     "takes": [ { "id": "g2_backs", "frames": [
//        { "text": "Back of your hands to the cameras.",       (spoken text, for the contact sheet)
//          "left": [[x,y,z] x 26, OpenXR joint order],           (or 78 numbers; absent or null: no hand)
//          "right": [...],
//          "dots": [ {"side": "L", "p": [x,y,z]}, {"side": "R", "p": [x,y,z]} ] },   (optional; side L or R, or none)
//        ... ] }, ... ] }
#include "hv_harness.h"
#include "common/synthetic_hand.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb/stb_image_write.h"

#include <fstream>

// ------------------------------------------------------------------------------------------------ minimal JSON
struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json* get(const char* k) const {
        for (auto& kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct JsonParser {
    const std::string& s;
    size_t i = 0;
    std::string err;
    explicit JsonParser(const std::string& text) : s(text) {}
    void ws() { while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i; }
    bool fail(const char* what) {
        if (err.empty()) err = std::string(what) + " at byte " + std::to_string(i);
        return false;
    }
    bool lit(const char* w) {
        size_t n = std::strlen(w);
        if (s.compare(i, n, w) != 0) return fail("bad literal");
        i += n;
        return true;
    }
    bool string(std::string& out) {
        ++i;  // the opening quote
        for (; i < s.size() && s[i] != '"'; ++i) {
            if (s[i] != '\\') { out += s[i]; continue; }
            if (++i >= s.size()) break;
            switch (s[i]) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {  // \uXXXX to UTF-8 (surrogate pairs are joined)
                    auto hex4 = [&](unsigned& v) {
                        if (i + 4 >= s.size()) return false;
                        v = static_cast<unsigned>(std::strtoul(s.substr(i + 1, 4).c_str(), nullptr, 16));
                        i += 4;
                        return true;
                    };
                    unsigned c = 0;
                    if (!hex4(c)) return fail("bad \\u");
                    if (c >= 0xD800 && c < 0xDC00 && s.compare(i + 1, 2, "\\u") == 0) {
                        unsigned lo = 0;
                        i += 2;
                        if (hex4(lo) && lo >= 0xDC00) c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    if (c < 0x80) out += static_cast<char>(c);
                    else if (c < 0x800) out += static_cast<char>(0xC0 | c >> 6), out += static_cast<char>(0x80 | (c & 63));
                    else if (c < 0x10000)
                        out += static_cast<char>(0xE0 | c >> 12), out += static_cast<char>(0x80 | ((c >> 6) & 63)),
                            out += static_cast<char>(0x80 | (c & 63));
                    else
                        out += static_cast<char>(0xF0 | c >> 18), out += static_cast<char>(0x80 | ((c >> 12) & 63)),
                            out += static_cast<char>(0x80 | ((c >> 6) & 63)), out += static_cast<char>(0x80 | (c & 63));
                    break;
                }
                default: out += s[i];  // \" \\ \/
            }
        }
        if (i >= s.size()) return fail("unterminated string");
        ++i;
        return true;
    }
    bool value(Json& v) {
        ws();
        if (i >= s.size()) return fail("unexpected end");
        char c = s[i];
        if (c == '"') { v.kind = Json::Str; return string(v.str); }
        if (c == '[' || c == '{') {
            const bool is_arr = c == '[';
            v.kind = is_arr ? Json::Arr : Json::Obj;
            ++i;
            ws();
            if (i < s.size() && s[i] == (is_arr ? ']' : '}')) { ++i; return true; }
            for (;;) {
                std::string key;
                if (!is_arr) {
                    ws();
                    if (i >= s.size() || s[i] != '"') return fail("key expected");
                    if (!string(key)) return false;
                    ws();
                    if (i >= s.size() || s[i] != ':') return fail("':' expected");
                    ++i;
                }
                Json e;
                if (!value(e)) return false;
                if (is_arr) v.arr.push_back(std::move(e));
                else v.obj.emplace_back(std::move(key), std::move(e));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == (is_arr ? ']' : '}')) { ++i; return true; }
                return fail("',' or end expected");
            }
        }
        if (c == 't') { v.kind = Json::Bool; v.num = 1; return lit("true"); }
        if (c == 'f') { v.kind = Json::Bool; return lit("false"); }
        if (c == 'n') return lit("null");
        char* end = nullptr;
        v.num = std::strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) return fail("value expected");
        v.kind = Json::Num;
        i = static_cast<size_t>(end - s.c_str());
        return true;
    }
};

// 26 joints from [[x,y,z] x 26] or 78 numbers; false (and no hand) for anything else.
static bool read_joints(const Json* j, float out[26][3]) {
    if (!j || j->kind != Json::Arr) return false;
    if (j->arr.size() == 78) {
        for (int k = 0; k < 78; ++k) out[k / 3][k % 3] = static_cast<float>(j->arr[k].num);
        return true;
    }
    if (j->arr.size() != 26) return false;
    for (int k = 0; k < 26; ++k) {
        if (j->arr[k].kind != Json::Arr || j->arr[k].arr.size() != 3) return false;
        for (int c = 0; c < 3; ++c) out[k][c] = static_cast<float>(j->arr[k].arr[c].num);
    }
    return true;
}
static bool read_vec3(const Json* j, Vec3& v) {
    if (!j || j->kind != Json::Arr || j->arr.size() != 3) return false;
    v = {static_cast<float>(j->arr[0].num), static_cast<float>(j->arr[1].num), static_cast<float>(j->arr[2].num)};
    return true;
}

// ------------------------------------------------------------------------------------------------ sample file
static int make_sample(const char* path) {
    using namespace fht;
    std::ofstream f(path);
    if (!f) { std::fprintf(stderr, "can't write %s\n", path); return 1; }
    auto hand = [&](Side side, Vec3 wrist, float pinch, float curl) {
        // Palm down, fingers forward (-Z) is the synthetic hand's own frame; turned to palm towards you, fingers up.
        Pose p;
        p.position = wrist;
        p.orientation = Quat{0.7071068f, 0.7071068f, 0, 0};  // +90 deg about X: fingers -Z -> +Y, back of the hand +Y -> +Z
        HandState h = make_synthetic_hand(side, p, {pinch, curl}, 0);
        std::string s = "[";
        for (int j = 0; j < 26; ++j) {
            char b[96];
            const Vec3& v = h.joints[j].pose.position;
            std::snprintf(b, sizeof(b), "%s[%.4f,%.4f,%.4f]", j ? "," : "", v.x, v.y, v.z);
            s += b;
        }
        return s + "]";
    };
    auto frame = [&](const char* text, float lx, float rx, float y, float pinch, float curl, bool last) {
        char d[256];
        std::snprintf(d, sizeof(d), "{\"side\":\"L\",\"p\":[%.3f,%.3f,-0.38]},{\"side\":\"R\",\"p\":[%.3f,%.3f,-0.38]}",
                      lx, y, rx, y);
        return std::string("      {\"text\":\"") + text + "\",\n       \"left\":" + hand(Side::Left, {lx, y, -0.38f}, pinch, curl) +
               ",\n       \"right\":" + hand(Side::Right, {rx, y, -0.38f}, pinch, curl) + ",\n       \"dots\":[" + d + "]}" +
               (last ? "\n" : ",\n");
    };
    f << "{\"eyes\":[[-0.032,0,0],[0.032,0,0]],\n \"takes\":[\n"
         "  {\"id\":\"sample_open\",\"frames\":[\n"
      << frame("Hold both hands in front of you, fingers up.", -0.17f, 0.17f, -0.05f, 0, 0, false)
      << frame("Move them out to the sides.", -0.30f, 0.30f, -0.05f, 0, 0, false)
      << frame("Now a little higher.", -0.30f, 0.30f, 0.12f, 0, 0, true)
      << "  ]},\n  {\"id\":\"sample_pinch\",\"frames\":[\n"
      << frame("Pinch your thumb and index finger.", -0.12f, 0.12f, -0.08f, 1, 0, false)
      << frame("Make a fist.", -0.12f, 0.12f, -0.08f, 0, 1, true) << "  ]}\n ]}\n";
    return 0;
}

// ------------------------------------------------------------------------------------------------ rendering
int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--make-sample") return make_sample(argv[2]);
    if (argc < 3) {
        std::fprintf(stderr, "usage: ghost_storyboard <storyboard.json> <out dir> | --make-sample <file.json>\n");
        return 2;
    }
    std::ifstream in(argv[1]);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    JsonParser jp(text);
    Json root;
    if (!in || !jp.value(root) || root.kind != Json::Obj) {
        std::fprintf(stderr, "ghost_storyboard: %s: %s\n", argv[1], jp.err.empty() ? "can't read" : jp.err.c_str());
        return 1;
    }
    const Json* takes = root.get("takes");
    if (!takes || takes->kind != Json::Arr) { std::fprintf(stderr, "ghost_storyboard: no \"takes\"\n"); return 1; }
    Vec3 eyes[2] = {{-0.032f, 0, 0}, {0.032f, 0, 0}};
    if (const Json* e = root.get("eyes"))
        if (e->kind == Json::Arr && e->arr.size() == 2) {
            for (int k = 0; k < 2; ++k) {
                const Json& v = e->arr[k];
                if (v.kind == Json::Arr && v.arr.size() == 3)
                    eyes[k] = {static_cast<float>(v.arr[0].num), static_cast<float>(v.arr[1].num), static_cast<float>(v.arr[2].num)};
            }
        }
    const Vec3 mid = (eyes[0] + eyes[1]) * 0.5f;

    // The look: whatever the user's driver.txt says, the guide is the same (solid here, as Trolli's headset has it).
    Config cfg;
    cfg.parse("hand_model = solid\n");
    Overrides ov;
    Settings st = resolve(cfg, ov);

    const uint32_t E = 768;  // the viewer's largest picture size (1024 crashes lavapipe)
    Harness h;
    std::string err;
    if (!h.init(E, err)) { std::fprintf(stderr, "vk: %s\n", err.c_str()); return 1; }
    // One wide quad 0.5 m ahead of the eyes covering +-55 degrees (the picture is square: 110 x 110 degrees).
    const float D = 0.5f, half = D * std::tan(55.0f * 3.14159265f / 180.0f);
    Quad q;
    q.c = mid + Vec3{0, 0, -D};
    q.x = {1, 0, 0}, q.y = {0, 1, 0}, q.z = {0, 0, 1};
    q.width = 2 * half;
    const uint8_t bg[3] = {30, 30, 34};
    const uint8_t colors[2][3] = {{64, 140, 230}, {255, 153, 51}};
    // Where a point shows in the left eye's picture (the ray from the eye meets the quad), in pixels; false behind the eye.
    auto project = [&](Vec3 p, float& px, float& py) {
        Vec3 e = eyes[0];
        float dz = p.z - e.z;
        if (dz > -0.01f) return false;
        float t = (q.c.z - e.z) / dz, x = e.x + t * (p.x - e.x), y = e.y + t * (p.y - e.y);
        px = (x - q.c.x) / q.width * E + E / 2.0f;
        py = E / 2.0f - (y - q.c.y) / q.width * E;
        return true;
    };
    int n_png = 0;
    for (const Json& take : takes->arr) {
        const Json* id = take.get("id");
        const Json* frames = take.get("frames");
        if (!id || !frames || frames->kind != Json::Arr) continue;
        int fi = 0;
        for (const Json& fr : frames->arr) {
            std::vector<debugview::HandPacket> hands;
            for (int s = 0; s < 2; ++s) {
                debugview::HandPacket hp;
                if (!read_joints(fr.get(s ? "right" : "left"), hp.joints)) continue;
                hp.valid = 1;
                hp.side = static_cast<uint8_t>(s);
                hp.flags = 1;  // a guide hand
                hands.push_back(hp);
            }
            std::vector<uint8_t> im = h.draw(hands, q, eyes, st, 0);
            std::vector<uint8_t> rgb(E * E * 4);
            for (size_t i = 0; i < im.size(); i += 4) {  // over the dark gray (premultiplied)
                for (int k = 0; k < 3; ++k) rgb[i + k] = static_cast<uint8_t>(std::min(255, im[i + k] + bg[k] * (255 - im[i + 3]) / 255));
                rgb[i + 3] = 255;
            }
            auto dot = [&](int x, int y, const uint8_t c[3]) {
                if (x < 0 || y < 0 || x >= static_cast<int>(E) || y >= static_cast<int>(E)) return;
                for (int k = 0; k < 3; ++k) rgb[(y * E + x) * 4 + k] = c[k];
            };
            // The visible display: a thin frame at +-50 degrees.
            const uint8_t frame_c[3] = {120, 124, 136};
            const float r50 = std::tan(50.0f * 3.14159265f / 180.0f) * D / q.width * E;
            const int lo = static_cast<int>(E / 2 - r50), hi = static_cast<int>(E / 2 + r50);
            for (int t = lo; t <= hi; ++t) dot(t, lo, frame_c), dot(t, hi, frame_c), dot(lo, t, frame_c), dot(hi, t, frame_c);
            // The card's dots, as crosses.
            if (const Json* dots = fr.get("dots"))
                if (dots->kind == Json::Arr)
                    for (const Json& d : dots->arr) {
                        Vec3 p;
                        const Json* side = d.kind == Json::Obj ? d.get("side") : nullptr;
                        if (!(d.kind == Json::Obj ? read_vec3(d.get("p"), p) : read_vec3(&d, p))) continue;
                        const uint8_t white[3] = {235, 235, 235};
                        const uint8_t* c = white;
                        if (side && side->kind == Json::Str && !side->str.empty())
                            c = colors[side->str[0] == 'R' || side->str[0] == 'r'];
                        float px, py;
                        if (!project(p, px, py)) continue;
                        for (int k = -9; k <= 9; ++k)
                            for (int w = -1; w <= 1; ++w)
                                dot(static_cast<int>(px) + k, static_cast<int>(py) + w, c), dot(static_cast<int>(px) + w, static_cast<int>(py) + k, c);
                    }
            char name[512];
            std::snprintf(name, sizeof(name), "%s/%s_%02d.png", argv[2], id->str.c_str(), fi++);
            if (!stbi_write_png(name, E, E, 4, rgb.data(), E * 4)) { std::fprintf(stderr, "can't write %s\n", name); return 1; }
            ++n_png;
        }
    }
    std::printf("ghost_storyboard: %d pictures in %s\n", n_png, argv[2]);
    return 0;
}
