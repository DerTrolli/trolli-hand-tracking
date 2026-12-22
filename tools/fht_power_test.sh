#!/usr/bin/env bash
# fht_power_test.sh [--secs N] [--settle N] [--warmup N] [--delay N] [--label NAME] - a power test on the Frame.
#
# Measures the battery draw in three states:
#   off:   tracking off              (handtracking.conf: enabled = 0)
#   track: tracking on, model off    (enabled = 1, driver.txt: hand_model = off)
#   model: tracking on, model on     (hand_model as it was, or ghost if it was off)
# The headset heats up a lot while it's measured (60 to 90 C), and a hotter chip draws more. So it warms up first
# (--warmup, 60 s, model on), then measures model, track, off, track, model and averages each state's two runs: heat
# that keeps rising adds the same to every state and cancels out of the differences. Each run settles (--settle, 10 s),
# then is averaged (--secs, 40 s). About 5 minutes in all, then both settings are put back exactly as they were.
# Unplug the headset and keep moving your hands the whole time (the same movement throughout). --delay (20 s) gives
# you time to put the headset on first.
#
# Copy it to the Frame once, then run it from the PC (from Windows, use double quotes as here):
#   scp tools/fht_power_test.sh steamos@frame.local:
#   ssh -t steamos@frame.local "bash ~/fht_power_test.sh --label main"
# The summary is printed and saved as ~/fht-power-<label>-<time>.txt on the Frame. Run it once per build and compare
# the "tracking" and "model" lines; the absolute watts move with heat and battery charge, the differences much less.
set -uo pipefail

SECS=40 SETTLE=10 WARMUP=60 DELAY=20 LABEL=test
while [ $# -gt 0 ]; do
    case "$1" in
        --secs) SECS=$2; shift ;;
        --settle) SETTLE=$2; shift ;;
        --delay) DELAY=$2; shift ;;
        --warmup) WARMUP=$2; shift ;;
        --label) LABEL=$2; shift ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

CONF=${FHT_CONF_DIR:-$HOME/.config/frame-hand-tracking}
TRACKER=$CONF/handtracking.conf DRIVER=$CONF/driver.txt
for f in "$TRACKER" "$DRIVER"; do [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }; done

# The battery, as the tracker finds it: the first power supply of type Battery.
BAT=${FHT_BATTERY_DIR:-}
if [ -z "$BAT" ]; then
    for d in /sys/class/power_supply/*; do [ "$(cat "$d/type" 2>/dev/null)" = Battery ] && { BAT=$d; break; }; done
fi
[ -n "$BAT" ] || { echo "no battery found in /sys/class/power_supply" >&2; exit 1; }

# get <file> <key>: the key's value (last uncommented line), or empty. set <file> <key> <value>: change or add it.
get() { sed -n -E "s/^[[:space:]]*$2[[:space:]]*=[[:space:]]*([^#]*[^#[:space:]])?[[:space:]]*(#.*)?$/\1/p" "$1" | tail -1; }
set_key() {
    if grep -qE "^[[:space:]]*$2[[:space:]]*=" "$1"; then
        sed -i -E "s|^([[:space:]]*)$2[[:space:]]*=.*|\1$2 = $3|" "$1"
    else
        printf '%s = %s\n' "$2" "$3" >> "$1"
    fi
}

ENABLED0=$(get "$TRACKER" enabled) MODEL0=$(get "$DRIVER" hand_model)
MODEL_ON=${MODEL0:-ghost}
[ "$MODEL_ON" = off ] && MODEL_ON=ghost
BACKUP=$(mktemp -d)
cp -p "$TRACKER" "$DRIVER" "$BACKUP/"
restore() {  # both files exactly as they were (the tracker and driver pick the change up live)
    cp -p "$BACKUP/handtracking.conf" "$TRACKER" && cp -p "$BACKUP/driver.txt" "$DRIVER" && rm -rf "$BACKUP"
    echo "settings restored (enabled = ${ENABLED0:-1}, hand_model = ${MODEL0:-ghost})"
}
trap restore EXIT
trap 'exit 130' INT TERM

watts() {  # the battery draw now, in W (positive while discharging)
    local p i v
    if p=$(cat "$BAT/power_now" 2>/dev/null); then
        awk -v p="$p" 'BEGIN { p = p < 0 ? -p : p; printf "%.3f", p / 1e6 }'
    else
        i=$(cat "$BAT/current_now" 2>/dev/null) v=$(cat "$BAT/voltage_now" 2>/dev/null) || return 1
        awk -v i="$i" -v v="$v" 'BEGIN { w = i * v / 1e12; w = w < 0 ? -w : w; printf "%.3f", w }'
    fi
}
cpu_ticks() {  # total user+system CPU ticks of the processes named $1 (comm)
    local name=$1 t=0 f c rest
    local -a fields
    for f in /proc/[0-9]*/stat; do
        { read -r rest < "$f"; } 2>/dev/null || continue  # it may have exited since the glob
        c=${rest#*(}; c=${c%%)*}
        [ "$c" = "$name" ] || continue
        read -r -a fields <<< "${rest##*) }"  # from field 3 (state): utime and stime are the 12th and 13th
        t=$((t + fields[11] + fields[12]))
    done
    echo "$t"
}
gpu_mhz() {  # the GPU's clock now, in MHz, if a devfreq for it can be found
    local d
    for d in /sys/class/devfreq/*; do
        case "$(cat "$d/name" 2>/dev/null) $d" in
            *gpu*|*kgsl*|*3d0*) awk '{ printf "%.0f", $1 / 1e6 }' "$d/cur_freq" 2>/dev/null; return ;;
        esac
    done
}
max_temp() {  # the hottest thermal zone, in degrees C
    cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | awk 'BEGIN { m = 0 } $1 > m { m = $1 } END { printf "%.0f", m / 1000 }'
}

PROCS="fht-trackerd fht_handview vrcompositor vrserver"
HZ=$(getconf CLK_TCK)
OUT=$HOME/fht-power-$LABEL-$(date +%Y%m%d-%H%M%S).txt
declare -A W GPU

measure() {  # measure <name>: settle, then average for SECS seconds
    local name=$1 n=0 sum=0 gsum=0 gn=0 w g p
    local -A t0
    sleep "$SETTLE"
    for p in $PROCS; do t0[$p]=$(cpu_ticks "$p"); done
    for ((s = 0; s < SECS; s++)); do
        if w=$(watts); then sum=$(awk -v a="$sum" -v b="$w" 'BEGIN { print a + b }'); n=$((n + 1)); fi
        g=$(gpu_mhz); [ -n "$g" ] && { gsum=$((gsum + g)); gn=$((gn + 1)); }
        sleep 1
    done
    W[$name]=$(awk -v s="$sum" -v n="$n" 'BEGIN { printf "%.2f", n ? s / n : 0 }')
    local temp; temp=$(max_temp)
    GPU[$name]=$([ "$gn" -gt 0 ] && echo $((gsum / gn)) || echo "-")
    local c=""
    for p in $PROCS; do
        c+=" $p $(( ($(cpu_ticks "$p") - t0[$p]) * 100 / (HZ * SECS) ))%"
    done
    echo "  $name: ${W[$name]} W, ${temp} C, GPU ${GPU[$name]} MHz,$c"
}

{
    echo "fht power test '$LABEL', $(date '+%F %T'): ${SETTLE}s settle + ${SECS}s average per state"
    echo "battery $BAT ($(cat "$BAT/status" 2>/dev/null)), hottest zone $(max_temp) C"
    echo "also running: $(for p in babble-runtime eyecam-rec eyetracking; do pgrep -x "$p" >/dev/null && printf '%s ' "$p"; done)"
} | tee "$OUT"
[ "$(cat "$BAT/status" 2>/dev/null)" = Discharging ] || echo "WARNING: not discharging: unplug the headset, or the watts are charger minus draw" | tee -a "$OUT"
echo "Put the headset on and start moving your hands; warming up in ${DELAY}s, then ${WARMUP}s of warm-up."
sleep "$DELAY"

state() {  # state off|track|model: set the two settings for it
    case "$1" in
        off) set_key "$TRACKER" enabled 0 ;;
        track) set_key "$DRIVER" hand_model off; set_key "$TRACKER" enabled 1 ;;
        model) set_key "$DRIVER" hand_model "$MODEL_ON"; set_key "$TRACKER" enabled 1 ;;
    esac
}
state model
echo "  warm-up: $(max_temp) C" | tee -a "$OUT"
sleep "$WARMUP"
i=0
for st in model track off track model; do
    i=$((i + 1))
    state "$st"
    measure "$i $st" | tee -a "$OUT"
done

# Each state's average over its two runs (one for off), read back from the file.
avg() { sed -n -E "s/^  [0-9] $1: ([0-9.]+) W.*/\1/p" "$OUT" | awk '{ s += $1; n++ } END { printf "%.2f", n ? s / n : 0 }'; }
w_off=$(avg off) w_track=$(avg track) w_model=$(avg model)
{
    echo "averages: off $w_off W, track $w_track W, model $w_model W"
    echo "tracking: $(awk -v a="$w_track" -v b="$w_off" 'BEGIN { printf "%+.2f", a - b }') W   (track - off)"
    echo "model:    $(awk -v a="$w_model" -v b="$w_track" 'BEGIN { printf "%+.2f", a - b }') W   (model - track)"
    echo "hottest zone at the end $(max_temp) C; saved to $OUT"
} | tee -a "$OUT"
