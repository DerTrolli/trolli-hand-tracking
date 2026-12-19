# Morning runbook: the hand finder on the Frame (shadow test)

Part of the one combined update (Dec 18). Every device command goes through the coordinator to the SSH session
("Inspect Steam Frame over SSH", alias `frame`). Order: other installs that restart SteamVR first, then this, then the
recording app's run. Nothing here restarts SteamVR; `install` restarts fht-trackerd once (~5 s without hands).

What it proves: the new build runs on the Frame, how fast the finder is there, and (worn, optional) whether its
left/right is right on the Frame's live cameras, next to MediaPipe's, while tracking stays exactly as it is.

## A. On the PC (before the headset is on; no Frame needed)

A1. Tracker build (CI artifact; run 50212049846 = commit 44f55fe, or a later green "Build patched tracker" run on branch
    `claude/project-thread-r50ksl`; the PR's last commit):
```
mkdir -p ~/finder-live && cd ~/finder-live && rm -rf art && \
gh run download 50212049846 -R DerTrolli/frame-hand-tests -n fht-trackerd-patched -D art && cat art/PATCHES_REV art/SHA256SUMS
```
A2. Model: **r3_all** (hand-finder thread's pick, Dec 18; provisional until its false-alarm check is done; fallback
    r2_all). Copies on the PC: /var/home/trolli/hand-runs/r3_all/{model.onnx,metrics.json} (also in project files as
    finder-live-r3_all-model.onnx / -metrics.json; sha256 537992f267e3e824...). Checked in the tracker's C++ on Dec 18:
    identical output to Python, threshold 0.40 from its metrics.
```
cp /var/home/trolli/hand-runs/r3_all/model.onnx art/finder.onnx && cp /var/home/trolli/hand-runs/r3_all/metrics.json art/finder.json
python3 /var/home/trolli/Documents/GitHub/frame-hand-tests/tools/finder/check_model.py art/finder.onnx
```
    Expected: `input image [1, 1, 384, 384]`, `threshold 0.4 from art/finder.json`, `OK`. (Use the repo clone at the
    PR's commit: `git fetch origin claude/project-thread-r50ksl && git checkout FETCH_HEAD -- tools/finder`.)
    **If the false-alarm check raises the threshold** (say to 0.5): set it in art/finder.json before install:
    `python3 -c "import json;p='art/finder.json';m=json.load(open(p));m['threshold']=0.5;json.dump(m,open(p,'w'),indent=1)"`.
    Already installed: same edit on the Frame's ~/.local/share/frame-hand-tracking/models/trolli/finder.json, then
    `finder.sh allow shadow` (one tracker restart) so it is read.
A3. Kit: `cp <repo>/tools/finder/{finder.sh,shadow_report.py} ~/finder-live/` then
    `scp -r ~/finder-live frame:` (about 3 MB).

## B. On the Frame, headset on the desk, awake, nobody wearing it (~2 min)

Ask Trolli: "press power once, leave it on the desk" (it sleeps after 5-8 min unworn). Then at once:

B1. `bash ~/finder-live/finder.sh install ~/finder-live/art --allow shadow`
    Pass: `installed: tracker <sha>, model <sha>, trolli_finder = shadow` and a line
    `trolli finder: .../finder.onnx loaded (384 px, threshold ... from .../finder.json)`.
    It rolls back by itself if the new tracker doesn't run or no camera frames come in within 25 s.
B2. `bash ~/finder-live/finder.sh bench 100; lscpu -e=CPU,MODELNAME,MAXMHZ`  (~30 s)
    Read: median ms per core. Our budget: under 40 ms on the fast cores (the palm detector's own search takes 20-30 ms
    there today; the search runs beside tracking at nice 10, not in the frame path).
B3. `bash ~/finder-live/finder.sh status`

Stop here if B1 or B2 fails: `bash ~/finder-live/finder.sh rollback` and send the output to the finder thread.
After B: the finder is loaded but does nothing (no window open). Tracking is exactly as before.

## C. Worn shadow test (optional, Trolli's choice; ~2 min, announced)

Say first: "Short finder test, 4 steps of 20 seconds. The new finder only watches, tracking doesn't change. One
instruction at a time; say ready when you're in position." For each step: give the line, wait for "ready", then run
the command. It closes by itself after 20 s and prints that step's table.

| Step | Say to Trolli | Command |
|---|---|---|
| none | "Both hands behind your back." | `bash ~/finder-live/finder.sh step none 20` |
| right | "Right hand up in front of you, move it around slowly. Left hand behind your back." | `... step right 20` |
| left | "Now the left hand up, move it around slowly. Right hand behind your back." | `... step left 20` |
| both | "Both hands: up in front of you, then down behind your back, a few times, slowly." | `... step both 20` |

(Searches only run while a hand is missing, so "both" needs the up-and-down.) Then: `bash ~/finder-live/finder.sh report`.

Read per step: `ours: N right, M left ... right side X%` next to `MediaPipe: ... right side Y%`.
Good: ours >= 90% on right/left, few false alarms in "none", and the same-side count close to the hands count.
Bad side numbers on ONE camera only mean a picture-orientation mix-up, not a bad model: tell the finder thread.

## D. After

- Leave it installed with `trolli_finder = shadow` (inert without a window) until the assist step is planned, or
  `finder.sh allow off` (one more tracker restart). Undo everything: `finder.sh rollback`.
- Don't use `install_patched.sh` while this build is in: roll back here first.
- Send the B and C output and `~/.local/share/frame-hand-tracking/trolli-finder/searches-*.jsonl` (no pictures in
  it: boxes and scores only) to the finder thread.

## E. Assist test (after the shadow test; build with the gate, Dec 18 evening; announced, ~4 min)

Needs the newer tracker (assist gate + `tries` in the log): PC `gh run download <run id> -R DerTrolli/frame-hand-tests
-n fht-trackerd-patched -D art` (run 50358465689 = commit 5a4883f, or a later green "Build patched tracker" run on branch
`claude/project-thread-r50ksl`) (keep art/finder.onnx + art/finder.json from A2), copy finder.sh + shadow_report.py
again, `scp -r ~/finder-live frame:`. Frame unworn and awake:
`bash ~/finder-live/finder.sh install ~/finder-live/art --allow assist` (one ~5 s tracker restart, keeps the stock
backup). Pass as in B1. With no window open nothing changes.

Assist is real: inside its window SteamVR gets the hands it finds. Every window closes by itself.
Say first: "Finder test with real effect this time, 5 short steps. Each step: bring the hand up, hold it a moment, put it
behind your back, and repeat until I say stop. Tell me how quickly the hand shows up." Then, per step: say the line,
wait for "ready", run the command; it closes itself.

| Step | Say to Trolli | Command |
|---|---|---|
| left_watch | "Left hand only: up in front of you, hold, then behind your back, again and again. Right hand stays behind your back." | `bash ~/finder-live/finder.sh step left_watch 30` |
| left_assist | "Same again, left hand only. This time the new finder helps." | `bash ~/finder-live/finder.sh step left_assist 30 assist` |
| right_watch | "Now the right hand only, same up and down. Left hand behind your back." | `... step right_watch 30` |
| right_assist | "Right hand again, the new finder helps." | `... step right_assist 30 assist` |
| both_assist | "Both hands: up, cross them, apart, down behind your back, a few times, slowly." | `... step both_assist 60 assist` |

Then `bash ~/finder-live/finder.sh report` and copy the searches-*.jsonl to the finder thread. Ask Trolli after
left_assist and right_assist: "Did the hand show up faster than in the step before? Was it ever the wrong hand?"

Read: in left_assist, "ours finds tried: N became hands" > 0 means assist found the left hand MediaPipe missed. If our
left-hand finds are all "refused by the landmark check" (presence median under 0.5), assist can't help through that
check: next is the check itself (crop size from our box, `mediapipe_min_presence`), not the finder. "skipped
(refused there moments ago)" counts mean the false-spot memory is blocking retries.
Undo: `finder.sh allow shadow` (assist off, one tracker restart) or `finder.sh rollback`.

