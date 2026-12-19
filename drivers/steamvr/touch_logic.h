// touch_logic.h: the hand-touch state machine (see DESIGN.md). Header-only, no OpenVR, pure math + state.
//
// Space: any right-handed metric space (the driver uses SteamVR raw tracking space). Per frame the driver gives the
// index fingertip and the panel plane under it (from touchd); the Toucher says whether to take over the laser, where
// the laser goes, whether the index "click" is down, and what the scroll stick does.
//
// Plane convention: `normal` points out of the panel toward the user, `up` is the panel's +v direction in the plane.
// depth = dot(tip - point, normal): > 0 in front of the panel, < 0 behind. There is no physical surface: a "touch" is felt
// 0-6 cm in front of the plane, so gestures are detected from approach / pull-back / stillness, see Params and DESIGN.md.
// Stick axes: x = right, y = up, as seen by the user looking at the panel:  right = cross(up, normal)
// (right-handed: right x up = normal; e.g. up (0,1,0), normal (0,0,1) -> right (1,0,0)).
// Stick sign (Params::scroll_natural, ONE bool): natural = content follows the finger. The finger moving down makes
// the content move down, so the view scrolls up: stick y > 0 (= "swipe up" gesture, which scrolls up). The finger
// moving right makes the stick x negative. With scroll_natural = false both signs flip (stick follows the finger).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace touch {

struct Vec3 {
    float x = 0, y = 0, z = 0;
};
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float k) { return {a.x * k, a.y * k, a.z * k}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalized(Vec3 a) {
    const float l = length(a);
    return l > 1e-9f ? a * (1.0f / l) : Vec3{};
}
inline bool finite(Vec3 a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }

enum class State : uint32_t {
    Off,      // touch disabled for this hand
    Idle,     // nothing near
    Hover,    // fingertip in front of a panel, laser follows it
    Contact,  // a press has started (approach into the zone); laser frozen at p0. Also the state during a tap's click.
    Scroll,   // dragging in the plane. Drag mode (default): click down, the laser follows the finger 1:1, no stick.
              // Stick mode: no click, stick = finger velocity
    Hold,     // still for hold_s: click down, laser follows the finger (drag)
    Fling,    // after a scroll release: the stick still decays; the laser is only overridden while hovering
    Grab,     // (beta 5, appended: the numbers above stay) a pinch near a panel: click held, the laser follows the pinch
              // point (midpoint of the index and thumb tips) 1:1 until the pinch opens. Moves / resizes windows by their bar
};

// How a press that travelled more than slop_m in the plane scrolls.
enum class ScrollMode : uint32_t {
    Drag,   // click down at p0, then the laser follows the finger 1:1 (the panel's own drag scrolls); no stick, no fling
    Stick,  // the old way: no click, the swipe stick follows the finger velocity, with a fling
};

struct Params {
    // Why this is not "press through the surface": with no physical surface the user stops 0-6 cm IN FRONT of where the
    // panel is (recorded: closest depth -0.4..5.9 cm, mean 3.2 cm). A tap is therefore an approach followed by a
    // pull-back, not a crossing of the plane. See DESIGN.md (Gestures).
    //
    // Names read by the driver, repurposed:
    float hover_m = 0.15f;        // hover zone: 0..hover_m in front of the panel; the laser follows the projected tip
    float press_m = 0.065f;       // PRESS ZONE depth (was: press threshold behind the surface). A press starts below it.
                                  // 6.5 not 6 cm: the shallowest recorded taps stop at 5.9 cm, 5.5 cm already loses 2 of 21
    float release_m = 0.085f;     // zone exit (= press_m + 2 cm): above it a scroll/hold ends, and a pull-back is
                                  // recognised even if d_min + pull_m lies above it (shallow taps, d_min 5-6 cm)
    float slop_m = 0.03f;         // in-plane travel (from where the press started) that turns a press into a Scroll.
                                  // Recorded taps wander up to 2.5 cm in-plane inside the zone (the fingertip arcs)
    float hold_s = 0.6f;          // still this long (and below hold_m): Hold (click down, then drag)
    float tap_max_s = 0.6f;       // press start -> pull-back within this long (and no Scroll): a tap
    float scroll_gain = 6.0f;     // stick per m/s of finger velocity in the plane
    bool scroll_natural = true;   // content follows the finger (see top); Stick mode only
    ScrollMode scroll_mode = ScrollMode::Drag;
    float drag_catchup_s = 0.12f;  // drag: the pointer starts at p0 and closes the slop gap to the finger over this time,
                                   // so what was under the finger ends up under it again (the user's pinch-drag feel)
    float tip_back_m = 0.008f;    // read by the driver: the tracked tip sits this far in front of the real fingertip, so
                                  // it moves back along the finger (distal -> tip) before use. Not used by Toucher
    float tip_pad_m = 0.007f;     // read by the driver (beta 5): then the touch point moves this far toward the finger pad
                                  // (see pad_point). The touch circle sat above the pad, where the fingertip is touched
    // New:
    float click_s = 0.06f;        // tap click duration
    float approach_m = 0.03f;     // a press needs depth to have fallen by this much ...
    float approach_s = 0.4f;      // ... within this long (a resting or drifting finger never presses)
    float pull_m = 0.02f;        // tap/hold ends when depth > d_min + pull_m (d_min = deepest point of this press).
                                  // Beta 5: 1.5 (was 2.5): the click fires sooner; replay: 1.5-4 cm all keep the taps
    float scroll_pull_m = 0.04f;  // a scroll ends when depth > d_min + scroll_pull_m (or > release_m)
    float pull_floor_m = -0.01f;  // d_min counts as no deeper than this for the pull-back rules: a finger that pushed
                                  // 10 cm through the panel has to come back to the plane to end a press, not 2.5 cm
    float hold_m = 0.04f;         // a Hold needs depth below this
    float hold_depth_band_m = 0.015f;  // "still" for a hold: depth within +-this of where the stillness began
    float fling_tau_s = 0.35f;    // stick decay after a scroll release
    float plane_max_age_s = 0.2f; // older plane = invalid
    float linger_s = 0.15f;       // (beta 6c) the laser stays at a released click this long
    float retap_s = 0.25f;        // (beta 6b) no new press this soon after a tap's click (run K: one "a" typed twice)
    float laser_back_m = 0.02f;   // laser origin this far in front of the target (beta 5: 2 cm, so the beam is short and
                                  // SteamVR's own cursor sits on the panel, the one pointer the user sees)
    float extended_min_ratio = 0.85f;  // index_extended(): straightness (chord / bone sum) needed
    float hover_exit_m = 0.16f;   // leave Hover above this (hysteresis over hover_m)
    float start_behind_m = 0.05f; // hover / a new press need depth >= -start_behind_m (the finger did not come from behind)
    float behind_max_m = 0.12f;   // push-through: a press, scroll or hold lasts down to this depth behind the plane;
                                  // deeper releases it (no click). touchd accepts hits down to the same depth
    float vel_tau_s = 0.03f;      // low-pass of the in-plane finger velocity
    float stick_deadzone = 0.02f; // stick values below this are sent as 0
    float fling_end = 0.03f;      // fling ends when both stick axes fall below this
};

struct Input {
    double t = 0;                 // pose time, seconds (same clock as plane_t)
    bool enabled = true;          // false: State::Off
    bool tracked = false;
    bool extended = false;        // index finger straight (index_extended)
    Vec3 tip;                     // the touch point (driver: pad_point of the index fingertip)
    bool pinch = false;           // the tracker's real index pinch click (wire Buttons::kIndexPinch)
    Vec3 pinch_point;             // midpoint of IndexTip and ThumbTip (only read with pinch)
    bool plane_valid = false;
    Vec3 plane_point, plane_normal, plane_up;
    double plane_t = 0;           // when the plane was measured
    uint32_t panel_id = 0;        // touchd's overlay index; a change during Contact/Scroll/Hold releases (no click)
    bool pinch_only = false;      // (beta 6) touchd: a pinch-only spot (configured handles): no press starts
    bool tap_only = false;        // (beta 6b) touchd: just past a panel's edge (window bar buttons, handles): a press
                                  // started here may only tap: moving past the slop or resting cancels it (no click)
};

struct Output {
    State state = State::Off;
    bool engaged = false;         // override the laser with laser_origin/laser_dir
    Vec3 laser_origin, laser_dir; // dir = -normal (into the panel)
    bool click = false;           // index pinch click
    float stick_x = 0, stick_y = 0;
    bool stick_active = false;    // override the swipe stick with stick_x/y
    float depth = std::numeric_limits<float>::quiet_NaN();  // signed distance in front of the plane
};

// Finger straightness: chord from the proximal joint to the tip over the bone-length sum (1 = straight), and the
// finger must point away from the wrist.
inline bool index_extended(Vec3 tip, Vec3 distal, Vec3 intermediate, Vec3 proximal, Vec3 wrist, float min_ratio = 0.85f) {
    const float bones = length(tip - distal) + length(distal - intermediate) + length(intermediate - proximal);
    if (bones < 1e-4f) return false;
    const float ratio = length(tip - proximal) / bones;
    return ratio > min_ratio && dot(tip - proximal, proximal - wrist) > 0.0f;
}

// The touch point from the tracked index joints (beta 5). The tracked tip sits in front of the real fingertip: move it back
// along the finger (distal -> tip) by back_m; then toward the finger pad by pad_m. The pad faces the palm: its direction is
// the part of (palm - proximal) perpendicular to the finger, normalised. A degenerate finger direction (tip == distal, NaN)
// returns the tip as given; a degenerate pad direction (finger pointing at the palm, < 5 mm perpendicular) skips the pad
// step only. A non-finite back_m / pad_m skips its step.
inline Vec3 pad_point(Vec3 tip, Vec3 distal, Vec3 proximal, Vec3 palm, float back_m, float pad_m) {
    const Vec3 fd = normalized(tip - distal);
    if (!finite(fd) || length(fd) < 0.5f) return tip;
    Vec3 p = tip;
    if (std::isfinite(back_m)) p = p - fd * back_m;
    if (std::isfinite(pad_m)) {
        const Vec3 v = palm - proximal;
        const Vec3 perp = v - fd * dot(v, fd);
        if (finite(perp) && length(perp) > 0.005f) p = p + normalized(perp) * pad_m;
    }
    return p;
}

class Toucher {
public:
    Params p;

    // (beta 6c) After a click goes up, the laser stays where the click was for linger_s (unless a new press starts):
    // SteamVR may see the laser's next pose before the button-up, and a laser that moves away (or is parked out of
    // sight) in that gap drags whatever was held. Round B: a resize jumped the window to its smallest size on release.
    Output update(const Input& in) {
        const bool clock_ok = std::isfinite(in.t) && !(have_t_ && in.t < last_t_);
        if (std::isfinite(in.t)) { last_t_ = in.t; have_t_ = true; }
        Output o = step(in);
        if (!in.enabled || !clock_ok) {  // off, or a broken clock: nothing lingers
            linger_ = false;
            prev_out_click_ = false;
            return o;
        }
        const bool pressing = o.click || o.state == State::Contact || o.state == State::Grab;
        if (pressing) {
            linger_ = false;
        } else if (prev_out_click_) {
            linger_ = true;
            linger_until_ = in.t + p.linger_s;
            linger_origin_ = prev_out_origin_;
            linger_dir_ = prev_out_dir_;
        }
        if (linger_ && !pressing) {
            if (std::isfinite(in.t) && in.t < linger_until_) {
                o.engaged = true;
                o.laser_origin = linger_origin_;
                o.laser_dir = linger_dir_;
            } else {
                linger_ = false;
            }
        }
        prev_out_click_ = o.click && o.engaged;
        prev_out_origin_ = o.laser_origin;
        prev_out_dir_ = o.laser_dir;
        return o;
    }

private:
    Output step(const Input& in) {
        Output o;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        o.depth = nan;
        if (!in.enabled) {
            lose();
            prev_pinch_ = true;  // a pinch held across a loss is no new edge
            have_prev_ = false;
            o.state = State::Off;
            return o;
        }
        // A clock that is not a number, or that went backwards, voids everything pending (timers would otherwise run
        // negative: a click held until the clock catches up; a NaN in the fling decay never ends).
        if (!std::isfinite(in.t) || (have_prev_ && in.t < prev_t_)) {
            lose();
            prev_pinch_ = true;
            have_prev_ = false;
            have_plane_ = false;
            if (std::isfinite(in.t)) prev_t_ = in.t;
            o.state = State::Idle;
            return o;
        }
        const double raw_dt = have_prev_ ? in.t - prev_t_ : 0.0;
        const bool gap = raw_dt > kMaxDt;  // a stall: the finger's velocity over it means nothing
        float dt = float(std::clamp(raw_dt, 0.0, kMaxDt));
        prev_t_ = in.t;
        if (!in.tracked || !finite(in.tip)) {
            have_plane_ = false;
            lose();
            prev_pinch_ = true;
            have_prev_ = false;
            o.state = State::Idle;
            return o;
        }
        // Plane basis.
        const Vec3 n = normalized(in.plane_normal);
        Vec3 u = in.plane_up - n * dot(in.plane_up, n);
        u = normalized(u);
        const bool plane_ok = in.plane_valid && finite(in.plane_point) && length(n) > 0.5f && length(u) > 0.5f &&
                              (in.t - in.plane_t) <= p.plane_max_age_s;
        const Vec3 r = cross(u, n);  // right
        float depth = 0;
        Vec3 proj{};
        if (plane_ok) {
            depth = dot(in.tip - in.plane_point, n);
            proj = in.tip - n * depth;
            o.depth = depth;
        }
        // The plane turned around (normal flipped) or another panel took over: depth means something else now. Pending
        // contact is released (no click) and the depth history is void, so a new press needs a fresh approach (else a
        // flip from +30 mm to -30 mm would "press").
        bool plane_changed = false;
        if (plane_ok) {
            plane_changed = have_plane_ && (in.panel_id != last_panel_ || dot(n, prev_n_) < 0.5f);
            prev_n_ = n;
            last_panel_ = in.panel_id;
            have_plane_ = true;
        } else {
            have_plane_ = false;
        }
        // In-plane velocity of the finger (low-passed); primed from the second frame of a contact.
        if (gap) {
            vel_x_ = vel_y_ = 0;
        } else if (have_prev_ && dt > 1e-4f) {
            const Vec3 d = in.tip - prev_tip_;
            const float vx = dot(d, r) / dt, vy = dot(d, u) / dt;
            const float a = 1.0f - std::exp(-dt / std::max(p.vel_tau_s, 1e-4f));
            vel_x_ += a * (vx - vel_x_);
            vel_y_ += a * (vy - vel_y_);
        }
        prev_tip_ = in.tip;
        have_prev_ = true;
        const bool pinch_edge = in.pinch && !prev_pinch_;
        prev_pinch_ = in.pinch;
        if (gap || !plane_ok || plane_changed) nhist_ = 0;  // depth history is only valid over a continuous, same-plane run

        auto laser_at = [&](Vec3 target) {
            o.engaged = true;
            o.laser_origin = target + n * p.laser_back_m;
            o.laser_dir = n * -1.0f;
        };
        auto compute_stick = [&]() {
            const float s = p.scroll_natural ? -p.scroll_gain : p.scroll_gain;
            stick_x_ = std::clamp(vel_x_ * s, -1.0f, 1.0f);
            stick_y_ = std::clamp(vel_y_ * s, -1.0f, 1.0f);
        };
        auto put_stick = [&]() {
            o.stick_active = true;
            o.stick_x = std::fabs(stick_x_) < p.stick_deadzone ? 0.0f : stick_x_;
            o.stick_y = std::fabs(stick_y_) < p.stick_deadzone ? 0.0f : stick_y_;
        };

        // A tap's click is under way: it can't be cancelled by anything but a loss.
        if (tap_active_) {
            if (!plane_ok) {
                lose();
                o.state = State::Idle;
                return o;
            }
            if (in.t - tap_t0_ < p.click_s) {
                push_hist(in.t, depth);
                o.state = State::Contact;
                o.click = true;
                laser_at(p0_);
                return o;
            }
            tap_active_ = false;
            // Hover, also when the finger is already pressing again (a quick second tap): then a press may start below.
            const bool near = in.extended && depth >= -p.start_behind_m && depth < p.hover_m;
            state_ = near ? State::Hover : State::Idle;
        }

        if (!plane_ok) {
            if (state_ == State::Fling) {  // the finger left: let the stick run out
                decay_fling(dt);
                if (state_ == State::Fling) {
                    o.state = State::Fling;
                    put_stick();
                    return o;
                }
            }
            lose();
            o.state = State::Idle;
            return o;
        }
        if (plane_changed) {
            if (in_press(state_) || state_ == State::Grab) lose();  // no click
            if (state_ == State::Hover) state_ = State::Idle;
        }
        if ((in_press(state_) || state_ == State::Grab) && in.panel_id != panel_id_) {
            lose();  // slid onto another panel: release, no click
            state_ = State::Idle;
        }

        // Grab (beta 5): follows the pinch point 1:1 while the pinch is down; the pinch opening is the click up, at the
        // grab's last place. Tracking loss, a stale plane and a panel change ended it above (lose(): click up, no laser).
        const bool pinch_ok = in.pinch && finite(in.pinch_point);
        auto pinch_target = [&]() { return in.pinch_point - n * dot(in.pinch_point - in.plane_point, n); };
        if (state_ == State::Grab) {
            if (pinch_ok) {
                o.state = State::Grab;
                o.click = true;
                laser_at(pinch_target());
                return o;
            }
            // Released: click up where the grab was (unless the point is gone), then Hover / Idle; a new press needs a
            // fresh approach.
            nhist_ = 0;
            state_ = hover_zone(in, depth) ? State::Hover : State::Idle;
            o.state = state_;
            if (finite(in.pinch_point)) laser_at(pinch_target());
            else if (state_ == State::Hover) laser_at(proj);
            return o;
        }
        // Grab start: not in a press, a valid plane, the pinch goes down (an edge) with the pinch point from behind_max_m
        // behind the plane to hover_m in front of it. Needs no extended finger. A pinch far from any panel passes through.
        if (pinch_edge && pinch_ok && !in_press(state_)) {
            const float pd = dot(in.pinch_point - in.plane_point, n);
            if (pd >= -p.behind_max_m && pd <= p.hover_m) {
                state_ = State::Grab;
                panel_id_ = in.panel_id;
                drag_ = false;
                nhist_ = 0;
                vel_x_ = vel_y_ = stick_x_ = stick_y_ = 0;
                o.state = State::Grab;
                o.click = true;
                laser_at(pinch_target());
                return o;
            }
        }

        // Pushed through further than behind_max_m: the press is over (no click).
        if (in_press(state_) && depth < -p.behind_max_m) {
            const bool was_drag = drag_;
            const Vec3 target = proj + drag_offset(in.t, n);
            Output r = released(in, depth, proj, n, o);
            if (was_drag) laser_at_out(r, target, n);
            return r;
        }

        switch (state_) {
            case State::Off:
            case State::Idle:
            case State::Hover:
            case State::Fling: {
                const bool front = in.extended && depth >= -p.start_behind_m &&
                                   depth < (state_ == State::Hover ? p.hover_exit_m : p.hover_m);
                // A press: inside the zone, and the finger fell by approach_m within approach_s (it ARRIVED; a finger
                // resting near the panel, drifting toward it, or leaving never presses).
                if (front && !in.pinch_only && depth < p.press_m && approached(in.t, depth) &&
                    !(have_tap_ && in.t - tap_t0_ < p.retap_s)) {
                    state_ = State::Contact;
                    p0_ = proj;
                    t0_ = in.t;
                    d_min_ = depth;
                    anchor_pos_ = proj;
                    anchor_d_ = depth;
                    anchor_t_ = in.t;
                    panel_id_ = in.panel_id;
                    drag_ = false;
                    tap_only_ = in.tap_only;
                    vel_x_ = vel_y_ = 0;
                    stick_x_ = stick_y_ = 0;
                    push_hist(in.t, depth);
                    o.state = State::Contact;
                    laser_at(p0_);
                    return o;
                }
                push_hist(in.t, depth);
                const bool hovering = front;
                if (state_ == State::Fling) {
                    decay_fling(dt);
                    if (state_ == State::Fling) {
                        o.state = State::Fling;
                        put_stick();
                        if (hovering) laser_at(proj);
                        return o;
                    }
                }
                state_ = hovering ? State::Hover : State::Idle;
                if (hovering) laser_at(proj);
                o.state = state_;
                return o;
            }
            case State::Contact: {
                push_hist(in.t, depth);
                d_min_ = std::min(d_min_, depth);
                compute_stick();
                const bool drag_mode = p.scroll_mode == ScrollMode::Drag;
                const bool moved = length(proj - p0_) > p.slop_m;
                // Pull-back: depth above d_min + pull_m (or above the zone exit).
                if (depth > std::min(pull_ref() + p.pull_m, p.release_m)) {
                    // Drag mode: a press that already travelled past the slop is a drag, never a tap; if it ends in the
                    // same frame it just ends (no click at all).
                    if (in.t - t0_ <= p.tap_max_s && !(drag_mode && moved)) {  // tap: click at p0 for click_s
                        tap_active_ = true;
                        tap_t0_ = in.t;
                        have_tap_ = true;
                        o.state = State::Contact;
                        o.click = true;
                        laser_at(p0_);
                        return o;
                    }
                    return released(in, depth, proj, n, o);
                }
                // A tap-only press (begun past a panel's edge: handles live there) never drags or holds.
                if (tap_only_ && (moved || in.t - t0_ > p.tap_max_s)) return released(in, depth, proj, n, o);
                if (moved) {
                    state_ = State::Scroll;
                    o.state = State::Scroll;
                    laser_at(p0_);
                    if (drag_mode) {
                        // The click goes down with the laser still at p0; from the next frame the laser follows the
                        // finger, offset so that it starts exactly at p0 (the slop travel is not replayed).
                        drag_ = true;
                        drag_off_ = p0_ - proj;
                        drag_t_ = in.t;
                        o.click = true;
                    } else {
                        put_stick();
                    }
                    return o;
                }
                // Stillness for a hold: in-plane within slop_m and depth within the band, since anchor_t_.
                if (length(proj - anchor_pos_) > p.slop_m || std::fabs(depth - anchor_d_) > p.hold_depth_band_m) {
                    anchor_pos_ = proj;
                    anchor_d_ = depth;
                    anchor_t_ = in.t;
                }
                if (depth < p.hold_m && in.t - anchor_t_ >= p.hold_s) {
                    state_ = State::Hold;
                    o.state = State::Hold;
                    o.click = true;
                    laser_at(anchor_pos_);  // the click goes down where the finger rested; the drag follows from the next frame
                    return o;
                }
                // Past tap_max_s with no hold possible (resting above hold_m): not a press after all, no click.
                if (in.t - t0_ > p.tap_max_s && depth >= p.hold_m) return released(in, depth, proj, n, o);
                o.state = State::Contact;
                laser_at(p0_);
                return o;
            }
            case State::Scroll: {
                push_hist(in.t, depth);
                d_min_ = std::min(d_min_, depth);
                if (drag_) {
                    const Vec3 target = proj + drag_offset(in.t, n);
                    if (depth > std::min(pull_ref() + p.scroll_pull_m, p.release_m)) {
                        Output r = released(in, depth, proj, n, o);
                        laser_at_out(r, target, n);  // the click goes up where the drag is, not under the bare finger
                        return r;
                    }
                    o.state = State::Scroll;
                    o.click = true;
                    laser_at(target);
                    return o;
                }
                compute_stick();
                if (depth > std::min(pull_ref() + p.scroll_pull_m, p.release_m)) {
                    if (std::fabs(stick_x_) >= p.fling_end || std::fabs(stick_y_) >= p.fling_end) {
                        state_ = State::Fling;
                        o.state = State::Fling;
                        put_stick();
                        if (hover_zone(in, depth)) laser_at(proj);
                        return o;
                    }
                    return released(in, depth, proj, n, o);
                }
                o.state = State::Scroll;
                laser_at(p0_);
                put_stick();
                return o;
            }
            case State::Grab:  // handled above
                break;
            case State::Hold: {
                push_hist(in.t, depth);
                d_min_ = std::min(d_min_, depth);
                if (depth > std::min(pull_ref() + p.pull_m, p.release_m)) return released(in, depth, proj, n, o);
                o.state = State::Hold;
                o.click = true;
                laser_at(proj);
                return o;
            }
        }
        return o;
    }

public:
    State state() const { return state_; }

private:
    bool linger_ = false, prev_out_click_ = false, have_t_ = false;
    double linger_until_ = 0, last_t_ = 0;
    Vec3 linger_origin_, linger_dir_, prev_out_origin_, prev_out_dir_;
    static bool in_press(State s) { return s == State::Contact || s == State::Scroll || s == State::Hold; }
    bool hover_zone(const Input& in, float depth) const {
        return in.extended && depth >= -p.start_behind_m && depth < p.hover_m;
    }
    struct Sample {
        double t;
        float depth;
    };
    static constexpr int kHist = 128;
    void push_hist(double t, float depth) {
        // Drop what is older than approach_s; if the ring is still full (absurd frame rate) the oldest goes anyway.
        while (nhist_ > 0 && t - hist_[head_].t > p.approach_s) pop_hist();
        if (nhist_ == kHist) pop_hist();
        hist_[(head_ + nhist_) % kHist] = {t, depth};
        ++nhist_;
    }
    void pop_hist() {
        head_ = (head_ + 1) % kHist;
        --nhist_;
    }
    // Did the depth fall by approach_m from some sample within approach_s before now?
    bool approached(double t, float depth) const {
        for (int i = 0; i < nhist_; ++i) {
            const Sample& s = hist_[(head_ + i) % kHist];
            if (t - s.t <= p.approach_s && s.depth - depth >= p.approach_m) return true;
        }
        return false;
    }
    // d_min for the pull-back rules (see Params::pull_floor_m).
    float pull_ref() const { return std::max(d_min_, p.pull_floor_m); }
    void laser_at_out(Output& o, Vec3 target, Vec3 n) const {
        o.engaged = true;
        o.laser_origin = target + n * p.laser_back_m;
        o.laser_dir = n * -1.0f;
    }
    // Back to Hover or Idle after a non-tap release. A new press needs a fresh approach.
    Output released(const Input& in, float depth, Vec3 proj, Vec3 n, Output o) {
        stick_x_ = stick_y_ = 0;
        drag_ = false;
        const bool hovering = hover_zone(in, depth);
        state_ = hovering ? State::Hover : State::Idle;
        o.state = state_;
        o.click = false;
        o.stick_active = false;
        if (hovering) {
            o.engaged = true;
            o.laser_origin = proj + n * p.laser_back_m;
            o.laser_dir = n * -1.0f;
        }
        return o;
    }
    void decay_fling(float dt) {
        const float k = std::exp(-dt / std::max(p.fling_tau_s, 1e-3f));
        stick_x_ *= k;
        stick_y_ *= k;
        if (std::fabs(stick_x_) < p.fling_end && std::fabs(stick_y_) < p.fling_end) {
            stick_x_ = stick_y_ = 0;
            state_ = State::Idle;
        }
    }
    // Release everything, no click.
    void lose() {
        state_ = State::Idle;
        tap_active_ = false;
        drag_ = false;
        nhist_ = 0;
        vel_x_ = vel_y_ = stick_x_ = stick_y_ = 0;
    }

    static constexpr double kMaxDt = 0.1;
    State state_ = State::Idle;
    bool have_plane_ = false;
    uint32_t last_panel_ = 0;
    Vec3 prev_n_;
    bool tap_active_ = false, have_prev_ = false, drag_ = false, prev_pinch_ = false, tap_only_ = false, have_tap_ = false;
    double t0_ = 0, tap_t0_ = 0, prev_t_ = 0, anchor_t_ = 0;
    uint32_t panel_id_ = 0;
    Vec3 p0_, prev_tip_, anchor_pos_, drag_off_;
    double drag_t_ = 0;
    // The drag pointer's offset from the projected finger: in-plane (the plane may have turned a bit), shrinking
    // linearly from (p0 - finger) at the drag's start to zero after drag_catchup_s.
    Vec3 drag_offset(double t, Vec3 n) const {
        const Vec3 off = drag_off_ - n * dot(drag_off_, n);
        const double k = p.drag_catchup_s > 0 ? 1.0 - (t - drag_t_) / p.drag_catchup_s : 0.0;
        return off * static_cast<float>(std::clamp(k, 0.0, 1.0));
    }
    float d_min_ = 0, anchor_d_ = 0;
    float vel_x_ = 0, vel_y_ = 0, stick_x_ = 0, stick_y_ = 0;
    Sample hist_[kHist];
    int head_ = 0, nhist_ = 0;
};

}  // namespace touch
