// Trolli hand finder (patch 0007) through ONNX Runtime: a tiny made-up model with the finder's ops gives the boxes
// Python's ONNX Runtime + finder.decode give (umeframe/finder/gen_testdata.py), and bad models leave it off.
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "backends/finder/trolli_finder.h"
#include "common/config.h"

using namespace fht;

static int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

static const std::string kData = FHT_FINDER_DATA;

static Config base(const std::string& model, const std::string& window) {
    Config c;
    c.set("trolli_finder", "assist");
    c.set("trolli_finder_model", model);
    c.set("trolli_finder_threshold", "0.2");
    c.set("trolli_finder_window", window);
    c.set("trolli_finder_log", "");
    return c;
}

int main() {
    std::vector<uint8_t> pic(1056u * 1024);
    {
        std::ifstream f(kData + "/pic_1056x1024.raw", std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(pic.data()), static_cast<std::streamsize>(pic.size()))) {
            std::printf("FAIL: missing test data (run umeframe/finder/gen_testdata.py)\n");
            return 1;
        }
    }
    std::string window = "/tmp/fht-finder-test-window-" + std::to_string(getpid());
    std::remove(window.c_str());
    finder::TrolliFinder f;
    f.init(base(kData + "/tiny_finder.onnx", window));
    CHECK(f.allowed() == finder::Mode::Assist);
    CHECK(f.input_size() == 64);
    float heat = -1;
    auto got = f.find(pic.data(), 1056, 1024, 1056, nullptr, &heat);
    CHECK(heat > 0 && heat <= 1);                       // the strongest heat is measured whether or not a box passes
    for (const auto& bx : got) CHECK(bx.score <= heat + 1e-5f);
    std::vector<std::vector<double>> want;
    {
        std::ifstream t(kData + "/tiny_model.txt");
        std::string line;
        while (std::getline(t, line)) {
            std::istringstream in(line);
            std::vector<double> b;
            double v;
            while (in >> v) b.push_back(v);
            if (b.size() == 6) want.push_back(b);
        }
    }
    std::printf("tiny model: %zu boxes, Python %zu\n", got.size(), want.size());
    CHECK(got.size() == want.size() && !want.empty());
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
        double d[6] = {got[i].x0, got[i].y0, got[i].x1, got[i].y1, got[i].score, got[i].p_right};
        for (int k = 0; k < 6; ++k) {
            // Positions scale up by 1056/64 and sizes go through exp(): allow ~1% of a box, scores 1e-3.
            double tol = k < 4 ? 0.01 * std::max(50.0, std::fabs(want[i][static_cast<size_t>(k)])) : 1e-3;
            if (std::fabs(d[k] - want[i][static_cast<size_t>(k)]) > tol) {
                std::printf("  box %zu value %d: %f vs Python %f\n", i, k, d[k], want[i][static_cast<size_t>(k)]);
                CHECK(false);
            }
        }
    }
    // The window decides what runs.
    CHECK(f.mode_now() == finder::Mode::Off);  // no file
    {
        std::ofstream w(window);
        w << "shadow " << (std::time(nullptr) + 20) << " right\n";
    }
    sleep(1);  // the file is looked at at most once a second
    CHECK(f.mode_now() == finder::Mode::Shadow);
    CHECK(f.step() == "right");
    {
        std::ofstream w(window);
        w << "assist " << (std::time(nullptr) - 1) << " late\n";
    }
    sleep(1);
    CHECK(f.mode_now() == finder::Mode::Off);
    std::remove(window.c_str());

    // Summary counts: one hand both saw with the same side, one box alone.
    finder::SearchNote n;
    n.camera = "slam_left";
    n.step = "right";
    n.ms = 12;
    n.max_heat = 0.93f;
    finder::Box b1;
    b1.x0 = 100, b1.y0 = 100, b1.x1 = 200, b1.y1 = 220, b1.score = 0.9f, b1.p_right = 0.95f;
    finder::Box b2 = b1;
    b2.x0 = 600, b2.x1 = 700, b2.p_right = 0.1f;
    n.ours = {b1, b2};
    n.palms = {{150, 160, 150}};
    finder::SearchNote::Hand hd{150, 160, 0.9f, 0.8f, true, 0, false, false};
    n.hands = {hd};
    f.note(n);
    std::string s = f.summary();
    std::printf("summary: %s\n", s.c_str());
    CHECK(s.find("1 runs") != std::string::npos);
    CHECK(s.find("ours on 1 of them, same side 1 of 1") != std::string::npos);
    CHECK(s.find("1 with no MediaPipe hand (0 right, 1 left)") != std::string::npos);
    CHECK(s.find("crop/box 1.25") != std::string::npos);
    CHECK(s.find("best heat (threshold") != std::string::npos && s.find("slam_left 0.93") != std::string::npos);
    CHECK(f.summary().empty());  // reset

    // The search log: one JSON line per note, private file, written out by the 2-s summary.
    {
        std::string dir = "/tmp/fht-finder-test-log-" + std::to_string(getpid());
        Config lc = base(kData + "/tiny_finder.onnx", window);
        lc.set("trolli_finder_log", dir);
        finder::TrolliFinder lf;
        lf.init(lc);
        lf.note(n);
        lf.note(n);
        CHECK(!lf.summary().empty());
        char day[16];
        std::time_t t = std::time(nullptr);
        std::strftime(day, sizeof(day), "%Y%m%d", std::localtime(&t));
        std::string path = dir + "/searches-" + day + ".jsonl";
        std::ifstream lg(path);
        std::string l1, l2, l3;
        CHECK(std::getline(lg, l1) && std::getline(lg, l2) && !std::getline(lg, l3));
        CHECK(l1.find("\"step\":\"right\",\"cam\":\"slam_left\"") != std::string::npos);
        struct stat st {};
        CHECK(stat(path.c_str(), &st) == 0 && (st.st_mode & 077) == 0);
        CHECK(stat(dir.c_str(), &st) == 0 && (st.st_mode & 077) == 0);
        std::remove(path.c_str());
        rmdir(dir.c_str());
    }

    // Models that aren't finders leave it off (the tracker still starts).
    finder::TrolliFinder missing;
    missing.init(base(kData + "/no-such-model.onnx", window));
    CHECK(missing.allowed() == finder::Mode::Off);
    CHECK(missing.find(pic.data(), 1056, 1024, 1056).empty());
    finder::TrolliFinder off;
    Config c = base(kData + "/tiny_finder.onnx", window);
    c.set("trolli_finder", "off");
    off.init(c);
    CHECK(off.allowed() == finder::Mode::Off && off.input_size() == 0);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all finder model tests passed\n");
    return 0;
}
