// Trolli hand finder in the tracker: a second hand detector next to MediaPipe's palm detector in the hand search
// (frame-hand-tests umeframe/patches/0007). Settings (handtracking.conf, read when the tracker starts):
//   trolli_finder = off | shadow | assist | replace   the most it may do (default off: the model isn't even loaded)
//   trolli_finder_model, trolli_finder_threshold, trolli_finder_threads, trolli_finder_cameras,
//   trolli_finder_side_min, trolli_finder_size_scale, trolli_finder_window, trolli_finder_window_max_s,
//   trolli_finder_log, trolli_finder_need_seen, trolli_finder_still_px, trolli_finder_still_s,
//   trolli_finder_min_presence, trolli_finder_always
//   (see config/handtracking.example.conf)
// It only works while a time window is open: a small file (trolli_finder_window, default
// /run/user/<uid>/fht-trolli-finder) holding "<shadow|assist|replace> <until, unix seconds> [step name]". Past "until", or
// further ahead than trolli_finder_window_max_s, or without the file, it does nothing; a request for assist when the
// setting says shadow runs as shadow. So every test switches itself off, and nothing needs a restart in between.
// trolli_finder_always = 1 (default 0) is for a daily base build: without an open window the finder runs as the
// setting says, all the time; a window still overrides it while open (an "off <until>" window switches it off, a
// lower mode steps it down), and searches outside a window are logged only when the finder saw or tried something.
//   shadow: runs on the same pictures as the palm detector and only logs (2 s summary + one JSON line per search);
//           the hands found are exactly the old tracker's.
//   assist: its confident left/right sets the side of each new hand it overlaps, and its boxes the palm detector
//           missed are tried as new hands (MediaPipe's landmark model still has to confirm them), but only a box
//           that also showed in that camera's previous search and isn't a still spot (finder_core.h Gate).
//   replace: (test mode) the only hand finder: the palm detector and Meta's detector don't run in the search; our
//           gated boxes (up to the free hand slots) are the finds and set the side when sure. MediaPipe's landmark
//           model still confirms each one (bar: trolli_finder_min_presence, default the tracker's own) and follows
//           the hand from there, as before.
#pragma once
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "backends/finder/finder_core.h"

namespace fht {
class Config;
}

namespace fht::finder {

// Marks every trolli_finder_* setting as read in `cfg` (the backends read them from copies), so the tracker doesn't
// call them typos.
void touch_settings(const Config& cfg);

// One search's comparison, for the log (filled by the MediaPipe backend).
struct SearchNote {
    Mode mode = Mode::Shadow;
    std::string step;
    std::string camera;
    double ms = 0;
    float max_heat = -1;  // strongest heat in the picture, -1 = not measured
    std::vector<Box> ours;
    std::vector<uint8_t> gate;  // per box: kSeen / kStill (finder_core.h Gate), the same in shadow and assist
    struct Palm {
        float cx, cy, size;
    };
    std::vector<Palm> palms;  // the palm detector's finds (landmark crops)
    struct Hand {
        float cx, cy, right_score, presence;
        bool fresh;      // found in this search (not followed from before)
        int ours = -1;   // index into ours, or -1
        bool assisted = false;  // assist mode set its side
        bool from_ours = false; // assist mode: found only because of our box
    };
    std::vector<Hand> hands;  // hands the landmark model confirmed in this camera after the search
    struct Try {
        float cx, cy, size;
        bool ours;        // an extra find from our box (else the palm detector's)
        float presence;   // the landmark model's answer (-1: not run)
        int result;       // 1 became a hand, 0 refused, -1 skipped (a spot refused moments ago, head still)
    };
    std::vector<Try> tries;  // every find the search tried, so a refused hand shows why
};

class TrolliFinder {
public:
    TrolliFinder();
    ~TrolliFinder();
    // Reads the settings; with trolli_finder = off returns at once. A model that won't load is logged and the finder
    // stays off: it never stops the tracker from starting.
    void init(const Config& cfg);
    Mode allowed() const { return allowed_; }
    // What runs for a search now (checks the window file at most once a second).
    Mode mode_now();
    std::string step();  // the open window's step name
    bool camera_wanted(const std::string& name) const;
    // Runs the network on one camera picture (thread-safe; one at a time). Empty if not loaded.
    // max_heat: the strongest hand heat anywhere in the picture (0-1), also when it is under the threshold, so a log
    // can tell "nothing there" (dark, backlit) from "seen but refused".
    std::vector<Box> find(const uint8_t* data, int w, int h, int stride, double* ms = nullptr, float* max_heat = nullptr);
    float side_min() const { return side_min_; }
    float size_scale() const { return size_scale_; }
    // Settings for each camera's Gate.
    void setup_gate(Gate& g) const {
        g.still_px = still_px_;
        g.still_s = still_s_;
    }
    bool need_seen() const { return need_seen_; }
    // The landmark model's bar for a find from our box: trolli_finder_min_presence if set (> 0), else `normal`.
    float min_presence(float normal) const { return min_presence_ > 0 ? min_presence_ : normal; }
    // Matching rule shared by the backend and the log: a point (a palm find or a hand's landmark centre) belongs to
    // our box if it lies inside it grown by 15% on each side.
    static int match(const std::vector<Box>& ours, float x, float y);
    void note(const SearchNote& n);   // count it and write the JSON line
    std::string summary();            // "" if nothing ran since the last call; resets the counts
    // Model facts for the start line and the bench.
    int input_size() const { return size_; }
    float threshold() const { return thr_; }
    std::string describe() const;
    // For checks: the network's input and raw output for one picture.
    bool debug_run(const uint8_t* data, int w, int h, int stride, std::vector<float>& in, std::vector<float>& out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Mode allowed_ = Mode::Off;
    std::string model_path_, window_path_, log_dir_, cameras_;
    int size_ = 0, threads_ = 1;
    float thr_ = 0.3f, side_min_ = 0.8f, size_scale_ = 1.25f;
    double window_max_s_ = 120, still_px_ = 2, still_s_ = 5;
    bool need_seen_ = true, always_ = false;
    float min_presence_ = 0;  // 0: the tracker's mediapipe_min_presence
    std::mutex run_m_, stat_m_, win_m_;
    Window window_;
    bool have_window_ = false;
    std::chrono::steady_clock::time_point window_checked_{};
    Mode last_mode_ = Mode::Off;
    std::string last_step_;
    std::vector<float> in_, rows_;
    AreaTab xt_, yt_;
    int tab_w_ = 0, tab_h_ = 0;
    std::FILE* log_ = nullptr;
    std::string log_day_;
    long log_bytes_ = 0;
    bool log_full_said_ = false;
    static constexpr long kLogCap = 50L << 20;  // bytes per day's search log
    // counts since the last summary
    int runs_ = 0, palms_ = 0, hands_ = 0, hands_found_ = 0, side_same_ = 0, side_judged_ = 0, ours_alone_ = 0,
        ours_alone_r_ = 0, assisted_ = 0, from_ours_ = 0, ours_total_ = 0;
    double ms_ = 0, ms_max_ = 0;
    std::vector<float> size_ratio_;
    std::map<std::string, float> best_heat_;  // per camera since the last summary (max heat, also under the threshold)
    Mode note_mode_ = Mode::Off;
    std::string note_step_;  // palm crop size / our box's long side, for matched finds
};

}  // namespace fht::finder
