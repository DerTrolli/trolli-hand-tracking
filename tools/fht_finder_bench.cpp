// fht_finder_bench: times the Trolli hand finder (patch 0007) on this machine, the way the tracker runs it (picture
// squeeze + network + decode, one thread, at the search's nice level), and prints what it finds in a picture.
//   fht_finder_bench [--model finder.onnx] [--raw W H file] [--runs 200] [--threads 1,2] [--nice 10] [--cpus 0,7]
// Without --raw it uses a made-up 1056x1024 picture (the lower cameras' size): fine for timing, finds nothing real.
// --cpus: also time pinned to each listed core (on the Frame cpu0-1 are the slow Cortex-A520s, cpu7 the X4).
// --dump out.bin: writes the network input (float32 S x S) and output (float32 6 x S/8 x S/8), and the picture as
// out.bin.raw, for umeframe/finder/check_model.py to compare with Python.
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "backends/finder/trolli_finder.h"
#include "common/config.h"

using namespace fht;

static std::vector<int> list_of(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ','))
        if (!x.empty()) v.push_back(std::atoi(x.c_str()));
    return v;
}

static bool pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (cpu < 0) {
        for (int c = 0; c < CPU_SETSIZE && c < 64; ++c) CPU_SET(c, &set);
    } else {
        CPU_SET(cpu, &set);
    }
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

int main(int argc, char** argv) {
    std::string home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    std::string model = home + "/.local/share/frame-hand-tracking/models/trolli/finder.onnx", raw, dump;
    int w = 1056, h = 1024, runs = 200, nice_level = 10;
    std::string threads = "1,2", cpus;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--raw") { w = std::atoi(next().c_str()); h = std::atoi(next().c_str()); raw = next(); }
        else if (a == "--runs") runs = std::max(1, std::atoi(next().c_str()));
        else if (a == "--threads") threads = next();
        else if (a == "--nice") nice_level = std::atoi(next().c_str());
        else if (a == "--cpus") cpus = next();
        else if (a == "--dump") dump = next();
        else {
            std::fprintf(stderr, "usage: fht_finder_bench [--model f.onnx] [--raw W H file] [--runs N] [--threads 1,2] "
                                 "[--nice 10] [--cpus 0,7] [--dump out.bin]\n");
            return 2;
        }
    }
    std::vector<uint8_t> img(static_cast<size_t>(w) * h);
    if (!raw.empty()) {
        std::ifstream f(raw, std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(img.data()), static_cast<std::streamsize>(img.size()))) {
            std::fprintf(stderr, "can't read %d x %d bytes from %s\n", w, h, raw.c_str());
            return 1;
        }
    } else {
        std::mt19937 rng(7);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) img[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>((x + y) / 8 + rng() % 24);
    }
    if (nice_level > 0) setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), nice_level);
    std::printf("picture %d x %d (%s), nice %d, %d runs each\n", w, h, raw.empty() ? "made up" : raw.c_str(), nice_level, runs);
    int worst = 0;
    for (int th : list_of(threads)) {
        Config cfg;
        cfg.set("trolli_finder", "shadow");
        cfg.set("trolli_finder_model", model);
        cfg.set("trolli_finder_threads", std::to_string(th));
        cfg.set("trolli_finder_log", "");
        finder::TrolliFinder f;
        f.init(cfg);
        if (f.allowed() == finder::Mode::Off) {
            std::printf("FAIL: the model didn't load (see above)\n");
            return 1;
        }
        std::printf("model %s\n", f.describe().c_str());
        std::vector<int> where = {-1};
        for (int c : list_of(cpus)) where.push_back(c);
        for (int cpu : where) {
            if (!pin(cpu)) {
                std::printf("  cpu%d: can't pin, skipped\n", cpu);
                continue;
            }
            std::vector<double> ms;
            std::vector<finder::Box> boxes;
            for (int k = 0; k < 5; ++k) f.find(img.data(), w, h, w);  // warm up
            for (int k = 0; k < runs; ++k) {
                double m = 0;
                boxes = f.find(img.data(), w, h, w, &m);
                ms.push_back(m);
            }
            std::sort(ms.begin(), ms.end());
            double med = ms[ms.size() / 2], p90 = ms[ms.size() * 9 / 10], mx = ms.back();
            std::printf("  %d thread(s), %s: %.1f ms median, %.1f p90, %.1f max; %zu box(es)\n", th,
                        cpu < 0 ? "any core" : ("cpu" + std::to_string(cpu)).c_str(), med, p90, mx, boxes.size());
            for (const auto& b : boxes)
                std::printf("    box %.0f,%.0f - %.0f,%.0f score %.2f %s (p_right %.2f)\n", b.x0, b.y0, b.x1, b.y1, b.score,
                            b.p_right >= 0.5f ? "right" : "left", b.p_right);
            worst = std::max(worst, static_cast<int>(med));
        }
        pin(-1);
    }
    if (!dump.empty()) {
        Config cfg;
        cfg.set("trolli_finder", "shadow");
        cfg.set("trolli_finder_model", model);
        cfg.set("trolli_finder_log", "");
        finder::TrolliFinder f;
        f.init(cfg);
        std::vector<float> in, out;
        if (!f.debug_run(img.data(), w, h, w, in, out)) return 1;
        std::ofstream o(dump, std::ios::binary);
        o.write(reinterpret_cast<const char*>(in.data()), static_cast<std::streamsize>(in.size() * sizeof(float)));
        o.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
        std::ofstream pic(dump + ".raw", std::ios::binary);
        pic.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
        std::printf("wrote %s (input %zu + output %zu floats) and the picture as %s.raw (%d x %d)\n", dump.c_str(), in.size(),
                    out.size(), dump.c_str(), w, h);
    }
    std::printf("OK\n");
    return 0;
}
