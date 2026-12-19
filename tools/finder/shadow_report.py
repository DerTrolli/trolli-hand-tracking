"""Per-step table from the tracker's finder search log (patch 0007, trolli_finder_log JSON lines).

    python3 shadow_report.py searches-YYYYMMDD.jsonl [--since UNIX_SECONDS]

Step names say what was in view, so they are the answer key: right / left (that hand only), both, none (no hands).
Other names are listed without a verdict. For each step: how many searches ran and how long ours took; our boxes and
MediaPipe's confirmed hands, split by side; for a one-hand step, how often each said the right side; for "none", any box
is a false alarm. A box is counted once per search (a hand seen in many searches counts many times). The MediaPipe
side is MediaPipe's own, also in assist steps (the tracker logs it before assist replaces it); hands only ours found
are listed apart. "both" only checks sides, not that both hands were found: look at the counts.
Plain Python 3, no packages: runs on the Frame.
"""
import argparse
import json
import sys
from collections import OrderedDict

EXPECT = {"right": {"right"}, "left": {"left"}, "both": {"right", "left"}, "none": set()}


def side(p):
    return "right" if p >= 0.5 else "left"


def load(path, since=0.0):
    rows = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                print(f"line {n}: not JSON, skipped", file=sys.stderr)
                continue
            if isinstance(r, dict) and isinstance(r.get("t"), (int, float)) and r["t"] >= since:
                rows.append(r)
    return rows


def summarise(rows):
    steps = OrderedDict()
    for r in rows:
        key = (r.get("step") or "(no step)", r.get("mode", "?"))
        s = steps.setdefault(key, dict(runs=0, ms=[], cams={}, ours={"right": 0, "left": 0},
                                                                    mp={"right": 0, "left": 0}, both_saw=0, same=0, hands=0,
                                                                    ours_runs=0, mode=set(), t0=r["t"], t1=r["t"],
                                       added=0, assisted=0, gate_ok=0, gated=0,
                                       tries={"palm": [0, 0, 0, []], "ours": [0, 0, 0, []]}))
        s["runs"] += 1
        s["ms"].append(r.get("ms", 0))
        s["cams"][r.get("cam", "?")] = s["cams"].get(r.get("cam", "?"), 0) + 1
        s["mode"].add(r.get("mode", "?"))
        s["t1"] = r["t"]
        ours = r.get("ours", [])
        s["ours_runs"] += bool(ours)
        for b in ours:
            s["ours"][side(b[5])] += 1
            if len(b) > 6:  # gate flags (logged from Dec 18 evening): 1 seen in the camera's last search, 2 still spot
                s["gated"] += 1
                s["gate_ok"] += (b[6] & 1) == 1 and not (b[6] & 2)
        for tr in r.get("tries", []):  # [cx, cy, size, ours, presence, result 1 ok / 0 refused / -1 skipped]
            t = s["tries"]["ours" if tr[3] else "palm"]
            t[{1: 0, 0: 1, -1: 2}.get(tr[5], 1)] += 1
            if tr[5] == 0:
                t[3].append(tr[4])
        for h in r.get("hands", []):
            if h.get("from_ours"):  # assist: a hand only ours found is not a MediaPipe hand
                s["added"] += 1
                continue
            s["assisted"] += bool(h.get("assisted"))
            s["hands"] += 1
            s["mp"][side(h.get("right", 0.5))] += 1
            k = h.get("ours", -1)
            if 0 <= k < len(ours):
                s["both_saw"] += 1
                s["same"] += side(ours[k][5]) == side(h.get("right", 0.5))
    return steps


def pct(a, b):
    return f"{100.0 * a / b:.0f}%" if b else "-"


def verdict(name, counts):
    exp = EXPECT.get(name)
    tot = counts["right"] + counts["left"]
    if exp is None:
        return ""
    if not exp:
        return f"false alarms {tot}"
    if not tot:
        return "nothing found"
    good = sum(counts[s] for s in exp)
    return f"right side {pct(good, tot)}"


def report(steps):
    out = []
    for (name, _mode), s in steps.items():
        ms = sorted(s["ms"])
        med = ms[len(ms) // 2] if ms else 0
        out.append(f"step {name} ({'/'.join(sorted(s['mode']))}, {s['t1'] - s['t0']:.0f} s): {s['runs']} searches "
                   f"({', '.join(f'{c} {n}' for c, n in sorted(s['cams'].items()))}), ours {med:.1f} ms median / {max(ms) if ms else 0:.1f} max")
        out.append(f"  ours:      {s['ours']['right']} right, {s['ours']['left']} left boxes, in {pct(s['ours_runs'], s['runs'])} of searches"
                   f"   {verdict(name, s['ours'])}")
        out.append(f"  MediaPipe: {s['mp']['right']} right, {s['mp']['left']} left hands"
                   f"   {verdict(name, s['mp'])}")
        out.append(f"  both on the same hand: {s['both_saw']} of {s['hands']} MediaPipe hands, same side {s['same']} of {s['both_saw']}")
        if s["gated"]:
            out.append(f"  ours that would pass the assist gate (seen twice, not still): {s['gate_ok']} of {s['gated']}")
        for src, (ok, refused, skipped, pres) in s["tries"].items():
            if ok or refused or skipped:
                pres = sorted(pres)
                mid = f", refused presence median {pres[len(pres) // 2]:.2f}" if pres else ""
                out.append(f"  {src} finds tried: {ok} became hands, {refused} refused by the landmark check{mid}, "
                           f"{skipped} skipped (refused there moments ago)")
        if s["added"] or s["assisted"]:
            out.append(f"  {'/'.join(sorted(s['mode']))}: side set on {s['assisted']} hands, {s['added']} hands found only by ours")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--since", type=float, default=0.0)
    a = ap.parse_args(argv)
    rows = load(a.log, a.since)
    if not rows:
        print("no searches in the log")
        return 1
    print(report(summarise(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
