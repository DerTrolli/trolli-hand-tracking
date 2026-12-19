"""Checks fht_findcheck (patch 0007's pipe helper for the recording app's live position check) against the Python
reference: same boxes as ONNX Runtime in Python + reference.decode, the gate flags, and the protocol's error cases.

    python3 test_findcheck.py BUILD/fht_findcheck MODEL.onnx [PICTURE.raw W H] [--threshold T]

Without a picture it uses a made-up 1056 x 1024 one (finds whatever the model finds there; fine for the tiny CI model).
Needs numpy, opencv-python-headless and onnxruntime. Exit 0 = all good.
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference  # noqa: E402


def python_boxes(model, img, thr):
    import onnxruntime as ort
    s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    size = s.get_inputs()[0].shape[2]
    x = reference.squeeze(img, size)[None, None]
    out = s.run(["out"], {"image": x})[0][0]
    return reference.decode(out, thr, img.shape[1], img.shape[0])


def run(helper, model, frames, extra=()):
    """frames: list of (header, bytes). Returns (exit code, stdout lines)."""
    data = b"".join(h.encode() + b for h, b in frames)
    p = subprocess.run([helper, "--model", model, "--cpus", "all", "--nice", "0", *extra], input=data,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return p.returncode, p.stdout.decode().splitlines()


def parse(line):
    f = line.split()
    assert f[0] == "boxes", line
    n = int(f[2])
    vals = [float(v) for v in f[3:3 + 7 * n]]
    assert len(f) == 3 + 7 * n + 1, line  # + ms
    return f[1], [vals[i * 7:i * 7 + 7] for i in range(n)], float(f[-1])


def main(argv):
    thr_arg = []
    if "--threshold" in argv:
        i = argv.index("--threshold")
        thr_arg = ["--threshold", argv[i + 1]]
        argv = argv[:i] + argv[i + 2:]
    helper, model = argv[0], argv[1]
    if len(argv) >= 5:
        w, h = int(argv[3]), int(argv[4])
        img = np.fromfile(argv[2], np.uint8)[:w * h].reshape(h, w)
    else:
        rng = np.random.default_rng(7)
        h, w = 1024, 1056
        yy, xx = np.mgrid[0:h, 0:w]
        img = (((xx + yy) // 8) % 256 + rng.integers(0, 24, (h, w))).astype(np.uint8)
    fails = []

    def check(ok, what):
        print(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            fails.append(what)

    pic = img.tobytes()
    # Two cameras, two frames each 0.5 s apart, then a frame 3 s later (gap: not seen).
    frames = [("frame slam_left %d %d 0\n" % (w, h), pic), ("frame slam_right %d %d 0.1\n" % (w, h), pic),
              ("frame slam_left %d %d 0.5\n" % (w, h), pic), ("frame slam_right %d %d 0.6\n" % (w, h), pic),
              ("frame slam_left %d %d 3.5\n" % (w, h), pic)]
    code, lines = run(helper, model, frames, thr_arg)
    check(code == 0, "exit 0 at end of input (got %d)" % code)
    check(len(lines) == 6 and lines[0].startswith("ready "), "ready line + one line per frame")
    if len(lines) != 6:
        print("\n".join(lines))
        return 1
    _, size, thr, _path = lines[0].split(" ", 3)
    thr = float(thr)
    want = python_boxes(model, img, thr)
    res = [parse(x) for x in lines[1:]]
    cam, boxes, ms = res[0]
    check(cam == "slam_left" and len(boxes) == len(want), "%d boxes, Python %d (threshold %.2f)" % (len(boxes), len(want), thr))
    if len(boxes) == len(want):
        d = max([0.0] + [abs(a - b) for bx, wx in zip(boxes, want) for a, b in zip(bx[:4], wx[:4])])
        s = max([0.0] + [abs(a - b) for bx, wx in zip(boxes, want) for a, b in zip(bx[4:6], wx[4:6])])
        check(d <= 1.0 and s <= 2e-3, "same boxes as Python (max %.2f px, %.4f score/side)" % (d, s))
    check(all(b[6] == 0 for b in res[0][1]) and all(b[6] == 0 for b in res[1][1]), "first frame per camera: gate 0")
    check(all(int(b[6]) & 1 for b in res[2][1]) and all(int(b[6]) & 1 for b in res[3][1]),
          "second frame per camera 0.5 s later: gate has 'seen'")
    check(all(not (int(b[6]) & 1) for b in res[4][1]), "after a 3 s gap: not 'seen'")
    check(all(r[2] > 0 for r in res), "ms reported")
    # Still spot: the same picture for 6 s at 2 Hz turns to gate 3.
    still = [("frame c %d %d %.1f\n" % (w, h, 0.5 * i), pic) for i in range(14)]
    code, lines = run(helper, model, still, thr_arg)
    last = parse(lines[-1])[1]
    check(code == 0 and (not want or all(int(b[6]) == 3 for b in last)), "unchanged picture for 6.5 s: gate 3 (still)")
    # Errors.
    code, lines = run(helper, model, [("frame bad/cam 64 64\n", bytes(64 * 64))])
    check(code == 2 and lines[-1].startswith("error bad header"), "bad camera name refused")
    code, lines = run(helper, model, [("frame c 64 64\n", bytes(100))])
    check(code == 2 and lines[-1].startswith("error frame c cut short"), "short frame refused")
    code, lines = run(helper, model, [("frame c 8 8\n", bytes(64))])
    check(code == 2, "tiny frame refused")
    code, lines = run(helper, "/nonexistent.onnx", [])
    check(code == 1 and lines and lines[0].startswith("error the model didn't load"), "missing model: error line, exit 1")
    print("FAILED %d" % len(fails) if fails else "all findcheck checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
