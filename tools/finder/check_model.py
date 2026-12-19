"""Checks a finder model the tracker will load (patch 0007), and optionally what the tracker's C++ made of it.

    python3 check_model.py MODEL.onnx [--metrics metrics.json] [--dump out.bin --size W H]

Without --dump: the model has the input/output the tracker expects ("image" 1x1xSxS, "out" 1x6xS/8xS/8), runs in
ONNX Runtime, and its threshold is readable. With --dump (written by `fht_finder_bench --dump out.bin`, which also
writes the picture as out.bin.raw): the C++ squeeze and network output match Python's, and so do the boxes.
Exit code 0 = all good. Needs numpy, opencv-python-headless, onnxruntime.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as ref  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--metrics", help="the run's metrics.json (threshold); default: <model>.json or metrics.json beside it")
    ap.add_argument("--dump")
    ap.add_argument("--size", nargs=2, type=int, default=(1056, 1024), metavar=("W", "H"))
    a = ap.parse_args(argv)
    import onnxruntime as ort
    ok = True
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    ins, outs = sess.get_inputs(), sess.get_outputs()
    shape = ins[0].shape
    print(f"input {ins[0].name} {shape}, output {[o.name for o in outs]} {[o.shape for o in outs]}")
    if ins[0].name != "image" or len(shape) != 4 or shape[1] != 1 or shape[2] != shape[3] or shape[2] % 8:
        print("FAIL: the tracker wants input 'image' 1x1xSxS, S a multiple of 8")
        return 1
    if [o.name for o in outs] != ["out"]:
        print("FAIL: the tracker wants one output 'out'")
        return 1
    s = int(shape[2])
    thr = 0.3
    cand = [a.metrics] if a.metrics else [os.path.splitext(a.model)[0] + ".json", os.path.join(os.path.dirname(a.model), "metrics.json")]
    for m in cand:
        if m and os.path.isfile(m):
            with open(m) as f:
                meta = json.load(f)
            thr = float(meta.get("threshold", thr))
            print(f"threshold {thr} from {m}; picture {meta.get('picture')}")
            if meta.get("picture") not in (None, s):
                print(f"FAIL: {m} says {meta.get('picture')} px but the model takes {s}")
                ok = False
            break
    else:
        print(f"no metrics file: the tracker uses threshold {thr} unless trolli_finder_threshold is set")
    o = sess.run(["out"], {"image": np.zeros((1, 1, s, s), np.float32)})[0]
    if o.shape != (1, 6, s // 8, s // 8):
        print(f"FAIL: output shape {o.shape}")
        return 1
    print(f"runs: output {o.shape}, boxes on a black picture: {len(ref.decode(o[0], thr, *a.size))}")
    if a.dump:
        w, h = a.size
        pic = np.fromfile(a.dump + ".raw", np.uint8)
        if pic.size != w * h:
            print(f"FAIL: {a.dump}.raw has {pic.size} bytes, not {w}x{h}")
            return 1
        pic = pic.reshape(h, w)
        d = np.fromfile(a.dump, np.float32)
        g = s // 8
        cin, cout = d[:s * s].reshape(s, s), d[s * s:].reshape(6, g, g)
        pin = ref.squeeze(pic, s)
        pout = sess.run(["out"], {"image": pin[None, None]})[0][0]
        din = np.abs(cin - pin).max() * 255
        dout = np.abs(cout - pout).max()
        print(f"C++ vs Python: input differs by {din:.2f} grey levels at most, output by {dout:.5f}")
        ok &= din <= 1.0 and dout <= 1e-3
        bc, bp = ref.decode(cout, thr, w, h), ref.decode(pout, thr, w, h)
        print(f"boxes: C++ output {len(bc)}, Python {len(bp)}")
        for b in bp:
            print("  " + " ".join(f"{v:.2f}" for v in b))
        ok &= len(bc) == len(bp) and all(np.allclose(x, y, rtol=1e-3, atol=1.0) for x, y in zip(bc, bp))
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
