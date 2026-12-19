#include "backends/finder/trolli_finder.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

#include "backends/ort_session.h"
#include "common/config.h"
#include "common/json.h"

namespace fht::finder {

void touch_settings(const Config& cfg) {
    for (const char* k : {"trolli_finder", "trolli_finder_model", "trolli_finder_threshold", "trolli_finder_threads",
                          "trolli_finder_cameras", "trolli_finder_side_min", "trolli_finder_size_scale",
                          "trolli_finder_window", "trolli_finder_window_max_s", "trolli_finder_log",
                          "trolli_finder_need_seen", "trolli_finder_still_px", "trolli_finder_still_s",
                          "trolli_finder_min_presence", "trolli_finder_always"})
        (void)cfg.get_string(k, "");
}

struct TrolliFinder::Impl {
    OrtSession net;
    Tensor in{"image", {}, {}}, out{"out", {}, {}};
    bool loaded = false;
};

TrolliFinder::TrolliFinder() : impl_(std::make_unique<Impl>()) {}
TrolliFinder::~TrolliFinder() {
    if (log_) std::fclose(log_);
}

void TrolliFinder::init(const Config& cfg) {
    allowed_ = parse_mode(cfg.get_string("trolli_finder", "off"));
    std::string root = cfg.get_path("models_dir", "~/.local/share/frame-hand-tracking/models");
    model_path_ = cfg.get_path("trolli_finder_model", root + "/trolli/finder.onnx");
    threads_ = std::clamp(cfg.get_int("trolli_finder_threads", 1), 1, 4);
    cameras_ = cfg.get_string("trolli_finder_cameras", "slam_left,slam_right");
    side_min_ = static_cast<float>(std::clamp(cfg.get_double("trolli_finder_side_min", 0.8), 0.5, 1.0));
    size_scale_ = static_cast<float>(std::clamp(cfg.get_double("trolli_finder_size_scale", 1.25), 0.5, 3.0));
    window_max_s_ = std::clamp(cfg.get_double("trolli_finder_window_max_s", 120), 1.0, 3600.0);
    need_seen_ = cfg.get_int("trolli_finder_need_seen", 1) != 0;
    always_ = cfg.get_int("trolli_finder_always", 0) != 0;
    min_presence_ = static_cast<float>(std::clamp(cfg.get_double("trolli_finder_min_presence", 0), 0.0, 1.0));
    still_px_ = std::clamp(cfg.get_double("trolli_finder_still_px", 2), 0.0, 50.0);
    still_s_ = std::clamp(cfg.get_double("trolli_finder_still_s", 5), 0.5, 600.0);
    window_path_ = cfg.get_path("trolli_finder_window", "/run/user/" + std::to_string(getuid()) + "/fht-trolli-finder");
    log_dir_ = cfg.get_path("trolli_finder_log", "~/.local/share/frame-hand-tracking/trolli-finder");
    bool thr_set = cfg.has("trolli_finder_threshold");
    double thr_cfg = cfg.get_double("trolli_finder_threshold", 0.3);
    if (allowed_ == Mode::Off) return;

    std::string error;
    if (!impl_->net.load(model_path_, threads_, error)) {
        std::fprintf(stderr, "fht-trackerd: trolli finder: the model didn't load (%s); the finder stays off\n", error.c_str());
        allowed_ = Mode::Off;
        return;
    }
    std::vector<int64_t> shape = impl_->net.input_shape("image");
    if (shape.size() != 4 || shape[1] != 1 || shape[2] <= 0 || shape[2] != shape[3] || shape[2] % 8 != 0 ||
        !impl_->net.has_output("out")) {
        std::fprintf(stderr, "fht-trackerd: trolli finder: %s isn't a finder model (wants input \"image\" 1x1xSxS with S a "
                             "multiple of 8 and output \"out\"); the finder stays off\n", model_path_.c_str());
        allowed_ = Mode::Off;
        return;
    }
    size_ = static_cast<int>(shape[2]);
    // The threshold train/finder.py picked for this model is in its metrics.json, installed as finder.json next to it.
    thr_ = 0.3f;
    std::string side = model_path_.substr(0, model_path_.rfind('.')) + ".json";
    json::Value m;
    std::string jerr;
    std::string thr_from = "default";
    if (json::parse_file(side, m, jerr) && m["threshold"].is_number()) {
        thr_ = static_cast<float>(m["threshold"].number());
        thr_from = side;
        if (m["picture"].is_number() && static_cast<int>(m["picture"].number()) != size_)
            std::fprintf(stderr, "fht-trackerd: trolli finder: %s says %d px pictures, the model takes %d: using the model's\n",
                         side.c_str(), static_cast<int>(m["picture"].number()), size_);
    }
    if (thr_set) {
        thr_ = static_cast<float>(thr_cfg);
        thr_from = "trolli_finder_threshold";
    }
    thr_ = std::clamp(thr_, 0.01f, 0.99f);
    impl_->in.shape = {1, 1, size_, size_};
    impl_->in.data.assign(static_cast<size_t>(size_) * size_, 0.0f);
    impl_->loaded = true;
    std::fprintf(stderr, "fht-trackerd: trolli finder: %s loaded (%d px, threshold %.2f from %s); allowed up to %s, %s %s\n",
                 model_path_.c_str(), size_, thr_, thr_from.c_str(), mode_name(allowed_),
                 always_ ? "always on (trolli_finder_always), a window still overrides it:" : "works only while this holds an open window:",
                 window_path_.c_str());
}

std::string TrolliFinder::describe() const {
    char b[300];
    std::snprintf(b, sizeof(b), "%s: %d px input, threshold %.2f, %d thread(s)", model_path_.c_str(), size_, thr_, threads_);
    return b;
}

std::string TrolliFinder::step() {
    std::lock_guard<std::mutex> lk(win_m_);
    return window_.step;
}

bool TrolliFinder::camera_wanted(const std::string& name) const {
    if (cameras_ == "all") return true;
    std::stringstream ss(cameras_);
    std::string c;
    while (std::getline(ss, c, ','))
        if (c == name) return true;
    return false;
}

Mode TrolliFinder::mode_now() {
    if (allowed_ == Mode::Off || !impl_->loaded) return Mode::Off;
    std::lock_guard<std::mutex> lk(win_m_);
    auto now = std::chrono::steady_clock::now();
    if (now - window_checked_ >= std::chrono::seconds(1)) {
        window_checked_ = now;
        std::ifstream f(window_path_);
        std::string text;
        Window w;
        have_window_ = f && std::getline(f, text) && parse_window(text, w);
        window_ = have_window_ ? w : Window{};
    }
    const double now_s = static_cast<double>(std::time(nullptr));
    Mode m = effective_mode(allowed_, window_, have_window_, now_s, window_max_s_, always_);
    // A window that is over (or refused) names no step any more: always-on searches after it aren't logged as the test's.
    if (!(have_window_ && window_.until > now_s && window_.until - now_s <= window_max_s_)) window_.step.clear();
    std::string step = m == Mode::Off ? "" : window_.step;
    if (m != last_mode_ || step != last_step_) {
        std::fprintf(stderr, "fht-trackerd: trolli finder: %s%s%s\n", m == Mode::Off ? (always_ ? "off (an off window is open)" : "window closed, off") : mode_name(m),
                     step.empty() ? "" : ", step ", step.c_str());
        last_mode_ = m;
        last_step_ = step;
    }
    return m;
}

std::vector<Box> TrolliFinder::find(const uint8_t* data, int w, int h, int stride, double* ms, float* max_heat) {
    std::vector<Box> res;
    if (!impl_->loaded || !data || w < size_ || h < size_) return res;
    std::lock_guard<std::mutex> lk(run_m_);
    auto t0 = std::chrono::steady_clock::now();
    if (w != tab_w_ || h != tab_h_) {
        xt_ = area_tab(w, size_);
        yt_ = area_tab(h, size_);
        tab_w_ = w;
        tab_h_ = h;
    }
    resize_area(data, w, h, stride, size_, impl_->in.data.data(), rows_, xt_, yt_);
    std::vector<Tensor*> outs = {&impl_->out};
    std::string error;
    if (!impl_->net.run({&impl_->in}, outs, error)) {
        static int said = 0;
        if (said++ < 3) std::fprintf(stderr, "fht-trackerd: trolli finder: run failed: %s\n", error.c_str());
        return res;
    }
    const auto& s = impl_->out.shape;
    int g = size_ / 8;
    if (s.size() != 4 || s[1] != 6 || s[2] != g || s[3] != g) return res;
    if (max_heat) {
        float best = 0;
        for (size_t i = 0, n = static_cast<size_t>(g) * g; i < n; ++i)
            if (std::isfinite(impl_->out.data[i])) best = std::max(best, sigmoid(impl_->out.data[i]));
        *max_heat = best;
    }
    res = decode(impl_->out.data.data(), g, thr_, 4, static_cast<float>(w), static_cast<float>(h));
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

bool TrolliFinder::debug_run(const uint8_t* data, int w, int h, int stride, std::vector<float>& in, std::vector<float>& out) {
    if (!impl_->loaded) return false;
    find(data, w, h, stride);
    std::lock_guard<std::mutex> lk(run_m_);
    in = impl_->in.data;
    out = impl_->out.data;
    return !out.empty();
}

int TrolliFinder::match(const std::vector<Box>& ours, float x, float y) {
    int best = -1;
    for (size_t i = 0; i < ours.size(); ++i)
        if (ours[i].contains(x, y, 0.15f) && (best < 0 || ours[i].score > ours[static_cast<size_t>(best)].score))
            best = static_cast<int>(i);
    return best;
}

void TrolliFinder::note(const SearchNote& n) {
    std::lock_guard<std::mutex> lk(stat_m_);
    ++runs_;
    note_mode_ = n.mode;
    note_step_ = n.step;
    ms_ += n.ms;
    if (n.max_heat >= 0) best_heat_[n.camera] = std::max(best_heat_[n.camera], n.max_heat);
    ms_max_ = std::max(ms_max_, n.ms);
    palms_ += static_cast<int>(n.palms.size());
    ours_total_ += static_cast<int>(n.ours.size());
    std::vector<bool> used(n.ours.size(), false);
    for (const auto& hd : n.hands) {
        ++hands_;
        assisted_ += hd.assisted;
        from_ours_ += hd.from_ours;
        if (hd.ours < 0) continue;
        used[static_cast<size_t>(hd.ours)] = true;
        ++hands_found_;
        const Box& b = n.ours[static_cast<size_t>(hd.ours)];
        if (std::fabs(b.p_right - 0.5f) >= side_min_ - 0.5f) {
            ++side_judged_;
            side_same_ += (b.p_right >= 0.5f) == (hd.right_score >= 0.5f);
        }
    }
    for (const auto& p : n.palms) {
        int k = match(n.ours, p.cx, p.cy);
        if (k >= 0 && n.ours[static_cast<size_t>(k)].long_side() > 1) size_ratio_.push_back(p.size / n.ours[static_cast<size_t>(k)].long_side());
    }
    for (size_t i = 0; i < n.ours.size(); ++i)
        if (!used[i]) {
            ++ours_alone_;
            ours_alone_r_ += n.ours[i].p_right >= 0.5f;
        }
    if (log_dir_.empty()) return;
    // Always on, outside a test window: only searches where the finder saw or tried something (the 2 s summary
    // still counts every search), so a day of wearing doesn't fill the log with empty searches.
    if (always_ && n.step.empty() && n.ours.empty() && n.tries.empty()) return;
    // One file per day (reopened when the day changes: the tracker runs for days), at most kLogCap bytes each.
    char day[16];
    std::time_t now_t = std::time(nullptr);
    std::strftime(day, sizeof(day), "%Y%m%d", std::localtime(&now_t));
    if (log_ && log_day_ != day) {
        std::fclose(log_);
        log_ = nullptr;
    }
    if (!log_) {
        mkdir(log_dir_.c_str(), 0700);
        std::string path = log_dir_ + "/searches-" + day + ".jsonl";
        log_ = std::fopen(path.c_str(), "a");
        if (!log_) {
            std::fprintf(stderr, "fht-trackerd: trolli finder: can't write %s (%s); no search log\n", path.c_str(), std::strerror(errno));
            log_dir_.clear();
            return;
        }
        chmod(path.c_str(), 0600);
        log_day_ = day;
        std::fseek(log_, 0, SEEK_END);
        long at = std::ftell(log_);
        log_bytes_ = at > 0 ? at : 0;
        log_full_said_ = false;
    }
    if (log_bytes_ >= kLogCap) {
        if (!log_full_said_)
            std::fprintf(stderr, "fht-trackerd: trolli finder: search log for %s is full (%ld MB); not logging more today\n",
                         day, kLogCap >> 20);
        log_full_said_ = true;
        return;
    }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    std::fprintf(log_, "{\"t\":%.3f,\"mode\":\"%s\",\"step\":\"%s\",\"cam\":\"%s\",\"ms\":%.1f,\"max_heat\":%.3f,\"ours\":[", ts.tv_sec + ts.tv_nsec * 1e-9,
                 mode_name(n.mode), n.step.c_str(), n.camera.c_str(), n.ms, n.max_heat);
    for (size_t i = 0; i < n.ours.size(); ++i) {
        const Box& b = n.ours[i];
        int gate = i < n.gate.size() ? n.gate[i] : 0;
        std::fprintf(log_, "%s[%.0f,%.0f,%.0f,%.0f,%.3f,%.3f,%d]", i ? "," : "", b.x0, b.y0, b.x1, b.y1, b.score, b.p_right, gate);
    }
    std::fprintf(log_, "],\"palms\":[");
    for (size_t i = 0; i < n.palms.size(); ++i)
        std::fprintf(log_, "%s[%.0f,%.0f,%.0f]", i ? "," : "", n.palms[i].cx, n.palms[i].cy, n.palms[i].size);
    std::fprintf(log_, "],\"hands\":[");
    for (size_t i = 0; i < n.hands.size(); ++i) {
        const auto& hd = n.hands[i];
        std::fprintf(log_, "%s{\"c\":[%.0f,%.0f],\"right\":%.3f,\"presence\":%.2f,\"fresh\":%d,\"ours\":%d,\"assisted\":%d,\"from_ours\":%d}",
                     i ? "," : "", hd.cx, hd.cy, hd.right_score, hd.presence, hd.fresh, hd.ours, hd.assisted, hd.from_ours);
    }
    std::fprintf(log_, "],\"tries\":[");
    for (size_t i = 0; i < n.tries.size(); ++i) {
        const auto& tr = n.tries[i];
        std::fprintf(log_, "%s[%.0f,%.0f,%.0f,%d,%.2f,%d]", i ? "," : "", tr.cx, tr.cy, tr.size, tr.ours, tr.presence, tr.result);
    }
    std::fprintf(log_, "]}\n");
    long at = std::ftell(log_);  // buffered: flushed with the 2-s summary, not per line
    if (at > 0) log_bytes_ = at;
}

std::string TrolliFinder::summary() {
    std::lock_guard<std::mutex> lk(stat_m_);
    if (log_) std::fflush(log_);
    if (!runs_) return "";
    std::string ratio = "-";
    if (!size_ratio_.empty()) {
        std::nth_element(size_ratio_.begin(), size_ratio_.begin() + size_ratio_.size() / 2, size_ratio_.end());
        char r[16];
        std::snprintf(r, sizeof(r), "%.2f", size_ratio_[size_ratio_.size() / 2]);
        ratio = r;
    }
    char b[900];
    std::snprintf(b, sizeof(b),
                  "trolli finder (%s%s%s): %d runs, %.1f ms avg / %.1f max; MediaPipe hands %d, ours on %d of them, same side "
                  "%d of %d judged; our boxes %d, %d with no MediaPipe hand (%d right, %d left); palm finds %d (crop/box %s)%s",
                  mode_name(note_mode_), note_step_.empty() ? "" : ", step ", note_step_.c_str(), runs_, ms_ / runs_, ms_max_,
                  hands_, hands_found_, side_same_, side_judged_, ours_total_, ours_alone_, ours_alone_r_, ours_alone_ - ours_alone_r_,
                  palms_, ratio.c_str(),
                  note_mode_ >= Mode::Assist ? (std::string("; ") + mode_name(note_mode_) + " set the side " +
                                                std::to_string(assisted_) + "x, added " + std::to_string(from_ours_) +
                                                " hand(s)").c_str() : "");
    // The strongest hand heat per camera in this window (the threshold is %.2f): low everywhere with no hand followed =
    // nothing to see (dark, backlit); near the threshold = seen but refused.
    std::string heat;
    for (const auto& kv : best_heat_) {
        char hb[48];
        std::snprintf(hb, sizeof(hb), "%s%s %.2f", heat.empty() ? "" : ", ", kv.first.c_str(), kv.second);
        heat += hb;
    }
    best_heat_.clear();
    if (!heat.empty()) {
        char tb[200];
        std::snprintf(tb, sizeof(tb), "; best heat (threshold %.2f): ", thr_);
        std::string add = tb + heat;
        std::snprintf(b + std::strlen(b), sizeof(b) - std::strlen(b), "%s", add.c_str());
    }
    runs_ = palms_ = hands_ = hands_found_ = side_same_ = side_judged_ = ours_alone_ = ours_alone_r_ = assisted_ = from_ours_ =
        ours_total_ = 0;
    ms_ = ms_max_ = 0;
    size_ratio_.clear();
    return b;
}

}  // namespace fht::finder
