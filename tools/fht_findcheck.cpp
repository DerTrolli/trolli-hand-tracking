// fht_findcheck: the Trolli hand finder (patch 0007) as a small pipe helper, for the recording app's live position
// check (frame-hand-tests docs: hand-tests/handrec/research-dec18/LIVE-POSITION-CHECK.md). The tracker is stopped
// during recordings, so this runs the same finder code and ONNX Runtime on frames the recorder sends.
//
//   fht_findcheck [--model finder.onnx] [--threshold T] [--nice 19] [--cpus 0,1|all]
//
// Defaults: model ~/.local/share/frame-hand-tracking/models/trolli/finder.onnx, threshold from finder.json beside it
// (else 0.3), one ONNX Runtime thread, nice 19, pinned to cpu0-1 (the Frame's slow Cortex-A520s) on arm64; on other
// machines not pinned unless --cpus says so.
//
// Protocol (stdin binary, stdout text, one line per frame, flushed):
//   start:  stdout "ready <input px> <threshold> <model path>"  (or "error <why>" and exit 1)
//   in:     "frame <cam> <w> <h> [t]\n" then w*h grey bytes (rows packed). cam: letters, digits, _ - (max 32).
//           t: seconds (any clock, rising) for the gate; without it the time the frame arrived.
//   out:    "boxes <cam> <n> x0 y0 x1 y1 score p_right gate ... <ms>"  n boxes of 7 values, source pixels, best first;
//           p_right 0 = left hand, 1 = right; gate: 1 = also in this camera's previous frame (<= 1.5 s before),
//           2 = still spot (within 2 px of where it first showed for > 5 s), so a box to trust has gate == 1 (or 3 is
//           ignored). Last value: milliseconds the finder took.
//   bad header or size: "error <why>" and exit 2. End of input: exit 0.
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "backends/finder/finder_core.h"
#include "backends/finder/trolli_finder.h"
#include "common/config.h"

using namespace fht;

static bool pin_to(const std::string& cpus) {
    if (cpus.empty() || cpus == "all") return true;
    cpu_set_t set;
    CPU_ZERO(&set);
    std::stringstream ss(cpus);
    std::string x;
    int n = 0;
    while (std::getline(ss, x, ','))
        if (!x.empty()) {
            int c = std::atoi(x.c_str());
            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set), ++n;
        }
    return n > 0 && sched_setaffinity(0, sizeof(set), &set) == 0;
}

static bool cam_ok(const std::string& c) {
    if (c.empty() || c.size() > 32) return false;
    for (char ch : c)
        if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-')) return false;
    return true;
}

int main(int argc, char** argv) {
    std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    std::string model = home + "/.local/share/frame-hand-tracking/models/trolli/finder.onnx", thr;
    int nice_level = 19;
#if defined(__aarch64__)
    std::string cpus = "0,1";
#else
    std::string cpus;
#endif
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (i + 1 < argc && a == "--model") model = argv[++i];
        else if (i + 1 < argc && a == "--threshold") thr = argv[++i];
        else if (i + 1 < argc && a == "--nice") nice_level = std::atoi(argv[++i]);
        else if (i + 1 < argc && a == "--cpus") cpus = argv[++i];
        else {
            std::fprintf(stderr, "usage: fht_findcheck [--model f.onnx] [--threshold T] [--nice 19] [--cpus 0,1|all]\n");
            return 2;
        }
    }
    if (nice_level > 0) setpriority(PRIO_PROCESS, 0, nice_level);
    if (!pin_to(cpus)) std::fprintf(stderr, "fht_findcheck: can't pin to cpus %s, running unpinned\n", cpus.c_str());

    Config cfg;
    cfg.set("trolli_finder", "shadow");
    cfg.set("trolli_finder_model", model);
    cfg.set("trolli_finder_threads", "1");
    cfg.set("trolli_finder_log", "");
    if (!thr.empty()) cfg.set("trolli_finder_threshold", thr);
    finder::TrolliFinder f;
    f.init(cfg);
    if (f.allowed() == finder::Mode::Off) {
        std::printf("error the model didn't load: %s\n", model.c_str());
        std::fflush(stdout);
        return 1;
    }
    std::printf("ready %d %.3f %s\n", f.input_size(), f.threshold(), model.c_str());
    std::fflush(stdout);

    std::map<std::string, finder::Gate> gates;
    std::vector<uint8_t> img;
    char line[256];
    auto t_start = std::chrono::steady_clock::now();
    while (std::fgets(line, sizeof(line), stdin)) {
        if (!std::strchr(line, '\n')) {
            std::printf("error header line too long\n");
            return 2;
        }
        if (line[0] == '\n') continue;
        char cam_c[64] = {0};
        int w = 0, h = 0;
        double t = -1;
        int got = std::sscanf(line, "frame %63s %d %d %lf", cam_c, &w, &h, &t);
        std::string cam = cam_c;
        if (got < 3 || !cam_ok(cam) || w < 16 || h < 16 || w > 4096 || h > 4096) {
            std::printf("error bad header: %.80s", line);
            if (!std::strchr(line, '\n')) std::printf("\n");
            return 2;
        }
        img.resize(static_cast<size_t>(w) * h);
        if (std::fread(img.data(), 1, img.size(), stdin) != img.size()) {
            std::printf("error frame %s cut short\n", cam.c_str());
            return 2;
        }
        if (got < 4) t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        double ms = 0;
        std::vector<finder::Box> boxes = f.find(img.data(), w, h, w, &ms);
        std::vector<uint8_t> gate = gates[cam].check(boxes, t);
        std::printf("boxes %s %zu", cam.c_str(), boxes.size());
        for (size_t i = 0; i < boxes.size(); ++i) {
            const finder::Box& b = boxes[i];
            std::printf(" %.0f %.0f %.0f %.0f %.3f %.3f %d", b.x0, b.y0, b.x1, b.y1, b.score, b.p_right, gate[i]);
        }
        std::printf(" %.1f\n", ms);
        std::fflush(stdout);
    }
    return 0;
}
