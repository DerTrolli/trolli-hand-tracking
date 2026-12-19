"""Python reference for the Trolli hand finder in the tracker (patch 0007): the same picture squeeze and box decoding
as train/finder.py, in numpy only (no torch), so the C++ can be checked against it anywhere.

    squeeze(img, size)  -> float32 size x size in 0..1   (cv2.resize INTER_AREA to uint8, / 255, as finder.py prepare)
    decode(out, thr, w, h, top=4) -> [[x0, y0, x1, y1, score, p_right], ...] in source pixels (finder.decode)
"""
import math

import numpy as np


def squeeze(img, size):
    import cv2
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def decode(out, thr, w, h, top=4):
    """out: 6 x g x g float32 (one picture). Mirrors finder.decode: 3x3 local maxima of the heat at or above thr, best
    first, at most `top`; box from log size and centre offset in grid cells; then scaled to the w x h source."""
    out = np.asarray(out, np.float32)
    g = out.shape[-1]
    p = sigmoid(out[0])
    pad = np.pad(p, 1, constant_values=-np.inf)
    mx = np.max(np.stack([pad[dy:dy + g, dx:dx + g] for dy in range(3) for dx in range(3)]), axis=0)
    ys, xs = np.nonzero((mx == p) & (p >= thr))
    sc = p[ys, xs]
    order = np.argsort(-sc, kind="stable")[:top]
    res = []
    for k in order:
        y, x = int(ys[k]), int(xs[k])
        lw, lh, dx, dy = (float(out[c, y, x]) for c in range(2, 6))
        cx, cy, bw, bh = x + 0.5 + dx, y + 0.5 + dy, math.exp(min(lw, 6)), math.exp(min(lh, 6))
        res.append([(cx - bw / 2) / g * w, (cy - bh / 2) / g * h, (cx + bw / 2) / g * w, (cy + bh / 2) / g * h,
                    float(sc[k]), float(sigmoid(out[1, y, x]))])
    return res
