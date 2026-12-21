#!/usr/bin/env bash
# finder.sh: the Trolli hand finder on the Frame (UmeFrame patch 0007). Runs ON THE FRAME (user steamos).
#
#   finder.sh install DIR [--allow off|shadow|assist|replace]   tracker + bench + model from DIR (see below); default allow off
#   finder.sh bench [RUNS]                              time the model (nobody wearing the headset)
#   finder.sh step NAME [SECONDS] [off|shadow|assist|replace]       open a window for one test step (default 20 s, shadow), wait
#                                                       for it to close by itself, then print what the finder saw
#   finder.sh close                                     close any open window now
#   finder.sh report [FILE]                             per-step table from the search log (today's by default)
#   finder.sh allow off|shadow|assist|replace [--always]        change what the tracker may do (restarts the tracker);
#                                                       --always: runs without a window (daily base build), windows
#                                                       still override it (step NAME SECONDS off = off for a while)
#   finder.sh status
#   finder.sh rollback                                  the tracker from before the install, trolli_* settings out
#
# DIR holds the CI artifact "fht-trackerd-patched" (fht-trackerd, fht_finder_bench, SHA256SUMS) and the model as
# finder.onnx, with the training run's metrics.json as finder.json (threshold). Every step checks itself and stops
# with FAIL on anything unexpected; install puts the old tracker back by itself if the new one doesn't come up.
# Without --always the finder only ever runs inside a window (at most 60 s per step here), so a test can't be left on.
# Don't mix with install_patched.sh while a finder build is installed: roll back here first (each keeps its own backup).
set -euo pipefail
ROOT="$HOME/.local/share/frame-hand-tracking"
BIN="$ROOT/bin"
MODELS="$ROOT/models/trolli"
CONF="$HOME/.config/frame-hand-tracking/handtracking.conf"
WINDOW="/run/user/$(id -u)/fht-trolli-finder"
LOGDIR="$ROOT/trolli-finder"
HERE="$(cd "$(dirname "$0")" && pwd)"
MAX_STEP_S=60

say() { printf '[finder] %s\n' "$*"; }
fail() { printf '[finder] FAIL: %s\n' "$*" >&2; exit 1; }
journal_since() { journalctl --user -u fht-trackerd --since "$1" --no-pager -o cat 2>/dev/null || true; }

set_conf_keys() {  # set_conf_keys "key = value" ...: drop every trolli_finder* line, then append the given ones
    [ -f "$CONF" ] && [ ! -L "$CONF" ] || fail "$CONF is missing or a link: not touching it"
    local tmp rc=0 pat='^[[:space:]]*trolli_finder([_a-z]*)?[[:space:]]*='
    tmp=$(mktemp "$CONF.XXXX")
    grep -E "$pat" "$CONF" | grep -v -E '^[[:space:]]*trolli_finder[[:space:]]*=' | sed 's/^/[finder] removing own setting: /' || true
    grep -v -E "$pat" "$CONF" > "$tmp" || rc=$?
    if [ "$rc" -ge 2 ] || [ ! -s "$tmp" ]; then rm -f "$tmp"; fail "couldn't read $CONF: left as it was"; fi
    for kv in "$@"; do printf '%s\n' "$kv" >> "$tmp"; done
    chmod --reference="$CONF" "$tmp" 2>/dev/null || true
    mv -f "$tmp" "$CONF"
}

is_arm64() {  # ELF e_machine (bytes 18-19) = 0xB7 0x00: aarch64. No need for `file`.
    [ "$(od -An -tx1 -j18 -N2 "$1" 2>/dev/null | tr -d ' \n')" = "b700" ]
}

finder_loaded_now() {  # did the running tracker load the finder at its start?
    local started
    started=$(systemctl --user show -p ActiveEnterTimestamp --value fht-trackerd 2>/dev/null || true)
    [ -n "$started" ] || return 1
    grep -q -E 'trolli finder:.*loaded' <<<"$(journalctl --user -u fht-trackerd --since "$started" --no-pager -o cat 2>/dev/null || true)"
}

latest_log() {  # today's search log, else the newest one (a tracker running since yesterday writes today's file anyway)
    local f="$LOGDIR/searches-$(date +%Y%m%d).jsonl"
    [ -f "$f" ] || f=$(ls -1t "$LOGDIR"/searches-*.jsonl 2>/dev/null | head -1 || true)
    printf '%s' "$f"
}

restart_and_check() {  # restart the tracker; healthy = still running after the restart AND camera frames coming in
    local since log
    sleep 1  # journal --since has 1 s steps: keep the old instance's last lines out
    since=$(date '+%Y-%m-%d %H:%M:%S')
    systemctl --user restart fht-trackerd
    local frames=0
    for _ in $(seq 1 25); do
        sleep 1
        if journal_since "$since" | grep -q -E '[1-9][0-9]* frames/s in'; then frames=1; break; fi
    done
    sleep 3
    systemctl --user is-active --quiet fht-trackerd || { say "tracker not running after the restart"; return 1; }
    log=$(journal_since "$since")
    grep -E 'trolli finder' <<<"$log" | head -3 || true
    if grep -q -E 'trolli finder:.*(didn.t load|isn.t a finder)' <<<"$log"; then say "the model didn't load"; return 1; fi
    if [ "$frames" != 1 ]; then say "no camera frames in 25 s (is the headset asleep? press power once)"; return 1; fi
    return 0
}

cmd_install() {
    local dir="${1:-}" allow=off
    [ -d "$dir" ] || fail "usage: finder.sh install DIR [--allow off|shadow|assist|replace]"
    shift
    if [ "${1:-}" = "--allow" ]; then allow="${2:-}"; fi
    case "$allow" in off|shadow|assist|replace) ;; *) fail "--allow wants off, shadow, assist or replace";; esac
    for f in fht-trackerd fht_finder_bench SHA256SUMS finder.onnx; do [ -f "$dir/$f" ] || fail "$dir/$f is missing"; done
    (cd "$dir" && sha256sum -c --quiet SHA256SUMS) || fail "checksums don't match SHA256SUMS"
    is_arm64 "$dir/fht-trackerd" || fail "fht-trackerd is not an aarch64 program"
    [ -f "$ROOT/onnxruntime/lib/libonnxruntime.so.1" ] || fail "no ONNX Runtime in $ROOT/onnxruntime/lib"
    [ -f "$BIN/fht-trackerd" ] || fail "no tracker installed at $BIN/fht-trackerd"
    # The model must load and run here before anything is swapped.
    install -d "$BIN" "$MODELS"
    install -m 755 "$dir/fht_finder_bench" "$BIN/fht_finder_bench"
    local pre
    pre=$(mktemp)
    "$BIN/fht_finder_bench" --model "$dir/finder.onnx" --runs 3 --threads 1 > "$pre" 2>&1 ||
        { cat "$pre"; rm -f "$pre"; fail "the model doesn't run with the new build (nothing changed)"; }
    grep -E 'model |thread|px' "$pre" | head -3 || true
    rm -f "$pre"
    # Backup of the running tracker. Refreshed unless the running one is our own last finder install (then the backup
    # from before it stays), so a tracker swapped in by another tool since is what rollback brings back.
    local cur mine=""
    cur=$(sha256sum "$BIN/fht-trackerd" | cut -d' ' -f1)
    [ -f "$BIN/.finder-installed.sha" ] && mine=$(cat "$BIN/.finder-installed.sha")
    if [ ! -f "$BIN/fht-trackerd.before-finder" ] || [ "$cur" != "$mine" ]; then
        cp -p "$BIN/fht-trackerd" "$BIN/fht-trackerd.before-finder"
        say "backup of the running tracker: fht-trackerd.before-finder ${cur:0:16}"
    fi
    [ -f "$CONF.before-finder" ] || cp -p "$CONF" "$CONF.before-finder"
    install -m 644 "$dir/finder.onnx" "$MODELS/.finder.onnx.new" && mv -f "$MODELS/.finder.onnx.new" "$MODELS/finder.onnx"
    if [ -f "$dir/finder.json" ]; then install -m 644 "$dir/finder.json" "$MODELS/finder.json"; else rm -f "$MODELS/finder.json"; fi
    rm -f "$WINDOW"
    set_conf_keys "trolli_finder = $allow"
    install -m 755 "$dir/fht-trackerd" "$BIN/.fht-trackerd.new" && mv -f "$BIN/.fht-trackerd.new" "$BIN/fht-trackerd"
    sha256sum "$BIN/fht-trackerd" | cut -d' ' -f1 > "$BIN/.finder-installed.sha"
    if restart_and_check; then
        say "installed: tracker $(sha256sum "$BIN/fht-trackerd" | cut -c1-16), model $(sha256sum "$MODELS/finder.onnx" | cut -c1-16), trolli_finder = $allow"
        say "undo: $0 rollback"
    else
        say "the new tracker isn't healthy: rolling back"
        cmd_rollback
        exit 1
    fi
}

cmd_rollback() {
    rm -f "$WINDOW"
    [ -f "$BIN/fht-trackerd.before-finder" ] || fail "no $BIN/fht-trackerd.before-finder: nothing to roll back"
    install -m 755 "$BIN/fht-trackerd.before-finder" "$BIN/.fht-trackerd.new" && mv -f "$BIN/.fht-trackerd.new" "$BIN/fht-trackerd"
    rm -f "$BIN/.finder-installed.sha"
    set_conf_keys
    if restart_and_check; then say "rolled back: tracker $(sha256sum "$BIN/fht-trackerd" | cut -c1-16), trolli_finder settings removed"
    else fail "the tracker from before doesn't run either: check 'journalctl --user -u fht-trackerd'"; fi
}

cmd_allow() {
    local allow="${1:-}" always="${2:-}"
    case "$allow" in off|shadow|assist|replace) ;; *) fail "usage: finder.sh allow off|shadow|assist|replace [--always]";; esac
    case "$always" in ""|--always) ;; *) fail "usage: finder.sh allow off|shadow|assist|replace [--always]";; esac
    rm -f "$WINDOW"
    if [ -n "$always" ] && [ "$allow" != off ]; then
        set_conf_keys "trolli_finder = $allow" "trolli_finder_always = 1"
    else
        set_conf_keys "trolli_finder = $allow"
    fi
    restart_and_check || fail "the tracker isn't healthy after the restart (undo: $0 allow off, or $0 rollback)"
    say "trolli_finder = $allow${always:+, always on (no window needed)}"
}

cmd_bench() {
    local runs="${1:-100}"
    [ -x "$BIN/fht_finder_bench" ] || fail "not installed"
    nice -n 10 "$BIN/fht_finder_bench" --model "$MODELS/finder.onnx" --runs "$runs" --threads 1,2 --cpus 0,4,7 --nice 0
}

mode_rank() { case "$1" in shadow) echo 1;; assist) echo 2;; replace) echo 3;; *) echo 0;; esac; }

cmd_step() {
    local name="${1:-}" secs="${2:-20}" mode="${3:-shadow}"
    [[ "$name" =~ ^[A-Za-z0-9_-]{1,32}$ ]] || fail "usage: finder.sh step NAME [SECONDS] [off|shadow|assist|replace] (NAME: letters, digits, - _)"
    [[ "$secs" =~ ^[0-9]{1,3}$ ]] || fail "SECONDS: 3 to $MAX_STEP_S"
    secs=$((10#$secs))
    [ "$secs" -ge 3 ] && [ "$secs" -le "$MAX_STEP_S" ] || fail "SECONDS: 3 to $MAX_STEP_S"
    case "$mode" in off|shadow|assist|replace) ;; *) fail "mode: off, shadow, assist or replace";; esac
    # replace (our finder alone, no palm detector) is the riskiest: at most 30 s per window.
    if [ "$mode" = replace ] && [ "$secs" -gt 30 ]; then fail "replace steps are at most 30 s"; fi
    local allowed
    allowed=$(grep -E '^[[:space:]]*trolli_finder[[:space:]]*=' "$CONF" | tail -1 | sed -E 's/.*=[[:space:]]*//; s/[[:space:]]+$//' || true)
    case "$allowed" in shadow|assist|replace) ;; *) fail "trolli_finder is not shadow/assist/replace in $CONF (finder.sh allow shadow)";; esac
    if [ "$(mode_rank "$mode")" -gt "$(mode_rank "$allowed")" ]; then
        say "the tracker allows $allowed only: this step runs as $allowed"; mode=$allowed
    fi
    systemctl --user is-active --quiet fht-trackerd || fail "the tracker isn't running"
    finder_loaded_now || fail "the running tracker didn't load the finder at its start (settings changed since? finder.sh allow $allowed)"
    local max_s
    max_s=$(grep -E '^[[:space:]]*trolli_finder_window_max_s[[:space:]]*=' "$CONF" | tail -1 | sed -E 's/.*=[[:space:]]*//; s/[^0-9.].*//' || true)
    if [ -n "$max_s" ] && [ "${max_s%.*}" -lt "$secs" ] 2>/dev/null; then fail "trolli_finder_window_max_s = $max_s in $CONF is shorter than $secs s: the tracker would ignore the window"; fi
    [ -f "$WINDOW" ] && fail "a window is already open ($(cat "$WINDOW")): wait for it or finder.sh close"
    local since until t0
    sleep 1
    since=$(date '+%Y-%m-%d %H:%M:%S')
    t0=$(date +%s)
    until=$(( t0 + secs ))
    trap 'rm -f "$WINDOW"; say "stopped early: window closed"; exit 130' INT TERM HUP
    printf '%s %s %s\n' "$mode" "$until" "$name" > "$WINDOW.tmp" && mv -f "$WINDOW.tmp" "$WINDOW"
    say "step $name: $mode for $secs s (closes by itself at $(date -d "@$until" '+%H:%M:%S'))"
    sleep "$secs"
    rm -f "$WINDOW"
    trap - INT TERM HUP
    sleep 3  # the last 2-s summary
    local lines
    lines=$(journal_since "$since" | grep -E 'trolli finder' || true)
    printf '%s\n' "$lines"
    if ! grep -q 'runs' <<<"$lines"; then
        if systemctl --user is-active --quiet fht-trackerd; then
            say "no searches ran in this window (both hands followed the whole time, or no frames: headset asleep?)"
        else
            say "the tracker stopped during the step: check 'journalctl --user -u fht-trackerd'"
        fi
    fi
    local lf
    lf=$(latest_log)
    if [ -n "$lf" ]; then python3 "$HERE/shadow_report.py" "$lf" --since "$t0" || true; else say "no search log yet in $LOGDIR"; fi
    say "step $name done, window closed"
}

cmd_status() {
    say "tracker: $(systemctl --user is-active fht-trackerd 2>/dev/null || true), $(sha256sum "$BIN/fht-trackerd" 2>/dev/null | cut -c1-16)"
    [ -f "$BIN/fht-trackerd.before-finder" ] && say "rollback ready: fht-trackerd.before-finder $(sha256sum "$BIN/fht-trackerd.before-finder" | cut -c1-16)"
    say "settings: $(grep -E '^[[:space:]]*trolli_finder' "$CONF" 2>/dev/null | tr '\n' ' ' || true)"
    [ -f "$MODELS/finder.onnx" ] && say "model: $(sha256sum "$MODELS/finder.onnx" | cut -c1-16)"
    if [ -f "$WINDOW" ]; then say "window file: $(cat "$WINDOW") (now $(date +%s))"; else say "no window open"; fi
}

cmd_report() {  # report [FILE] [--since UNIX_SECONDS]
    local f
    f=$(latest_log)
    if [ -n "${1:-}" ] && [ "${1:-}" != "--since" ]; then f="$1"; shift; fi
    [ -f "$f" ] || fail "no search log $f"
    python3 "$HERE/shadow_report.py" "$f" "$@"
}

case "${1:-}" in
    install) shift; cmd_install "$@" ;;
    rollback) cmd_rollback ;;
    allow) shift; cmd_allow "$@" ;;
    bench) shift; cmd_bench "$@" ;;
    step) shift; cmd_step "$@" ;;
    close) rm -f "$WINDOW"; say "window closed" ;;
    report) shift; cmd_report "$@" ;;
    status) cmd_status ;;
    *) sed -n '2,20p' "$0"; exit 2 ;;
esac
