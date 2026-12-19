"""Writes the test data for the tracker's finder tests (patch 0007) into tests/data/finder/. CI copies it to
UmeFrame's tests/data/finder. Nothing here comes from a recording: made-up pictures and a tiny made-up model.

    python3 tools/finder/gen_testdata.py          (needs numpy, opencv-python-headless, onnx, onnxruntime)

Files:
  pic_1056x1024.raw, pic_640x480.raw     made-up grey pictures (lower / upper camera sizes)
  squeeze_<w>x<h>_<s>.u8                 cv2 INTER_AREA to s x s, uint8 (the C++ squeeze must match within 1 level)
  decode_out.f32, decode.txt             a 6 x 48 x 48 output with planted peaks, and finder.decode's boxes for it
  tiny_finder.onnx, tiny_model.txt       a 141-weight-ish model with the finder's ops (Conv, depthwise Conv, Clip,
                                         Resize nearest, Add) on 64 px, and the boxes Python's ONNX Runtime + decode give
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as ref  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "data", "finder")


def picture(w, h, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 60 + 40 * np.sin(x / 37.0) + 30 * np.cos(y / 23.0) + rng.normal(0, 12, (h, w))
    for cx, cy, r, v in ((0.3, 0.6, 0.12, 230), (0.72, 0.35, 0.08, 200), (0.5, 0.85, 0.05, 15)):
        img[(x - cx * w) ** 2 + (y - cy * h) ** 2 < (r * w) ** 2] = v
    return np.clip(img, 0, 255).astype(np.uint8)


def boxes_txt(boxes):
    return "".join(" ".join(f"{v:.6f}" for v in b) + "\n" for b in boxes)


def tiny_model(path, size=64):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(3)
    inits, nodes = [], []

    def w(name, shape, scale=0.5):
        inits.append(numpy_helper.from_array((rng.standard_normal(shape) * scale).astype(np.float32), name))
        return name

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr, np.float32), name))
        return name

    lo, hi = const("lo", 0.0), const("hi", 6.0)
    nodes.append(helper.make_node("Conv", ["image", w("c1w", (8, 1, 3, 3)), w("c1b", (8,), 0.1)], ["c1"], strides=[2, 2], pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node("Clip", ["c1", lo, hi], ["r1"]))
    nodes.append(helper.make_node("Conv", ["r1", w("dw", (8, 1, 3, 3))], ["d1"], strides=[2, 2], pads=[1, 1, 1, 1], group=8))
    nodes.append(helper.make_node("Clip", ["d1", lo, hi], ["r2"]))
    nodes.append(helper.make_node("Conv", ["r2", w("pw", (8, 8, 1, 1))], ["s4"]))
    nodes.append(helper.make_node("Conv", ["s4", w("c3w", (8, 8, 3, 3), 0.3)], ["s8"], strides=[2, 2], pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node("Conv", ["s8", w("c4w", (8, 8, 3, 3), 0.3)], ["s16"], strides=[2, 2], pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node("Resize", ["s16", "", const("scales", [1, 1, 2, 2])], ["up"], mode="nearest"))
    nodes.append(helper.make_node("Add", ["s8", "up"], ["mix"]))
    nodes.append(helper.make_node("Conv", ["mix", w("hw", (6, 8, 1, 1), 0.4), const("hb", [0.5, 0, 0.3, 0.2, 0.1, -0.1])], ["out"]))
    g = size // 8
    graph = helper.make_graph(nodes, "tiny_finder", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, size, size])],
                              [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 6, g, g])], inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)


def main():
    os.makedirs(OUT, exist_ok=True)
    pics = {(1056, 1024): picture(1056, 1024, 1), (640, 480): picture(640, 480, 2)}
    for (w, h), img in pics.items():
        img.tofile(os.path.join(OUT, f"pic_{w}x{h}.raw"))
        for s in (384, 64):
            (ref.squeeze(img, s) * 255).round().astype(np.uint8).tofile(os.path.join(OUT, f"squeeze_{w}x{h}_{s}.u8"))
    # decode: background well below, planted peaks (two close together, one at the edge, one under the threshold)
    rng = np.random.default_rng(5)
    g = 48
    out = rng.normal(0, 0.3, (6, g, g)).astype(np.float32)
    out[0] = rng.normal(-5, 0.5, (g, g))
    for (y, x, v) in ((10, 12, 3.0), (10, 14, 2.0), (30, 40, 1.0), (0, 47, 0.5), (40, 5, -1.5), (20, 20, 2.5), (25, 2, 1.5)):
        out[0, y, x] = v
    out[2:4] *= 3
    out.tofile(os.path.join(OUT, "decode_out.f32"))
    with open(os.path.join(OUT, "decode.txt"), "w") as f:
        f.write(boxes_txt(ref.decode(out, 0.3, 1056, 1024)))
    # tiny model through Python's ONNX Runtime
    import onnxruntime as ort
    mp = os.path.join(OUT, "tiny_finder.onnx")
    tiny_model(mp)
    sess = ort.InferenceSession(mp, providers=["CPUExecutionProvider"])
    x = ref.squeeze(pics[(1056, 1024)], 64)[None, None]
    o = sess.run(["out"], {"image": x})[0][0]
    o.astype(np.float32).tofile(os.path.join(OUT, "tiny_out.f32"))
    with open(os.path.join(OUT, "tiny_model.txt"), "w") as f:
        f.write(boxes_txt(ref.decode(o, 0.2, 1056, 1024)))
    print("boxes:", len(ref.decode(out, 0.3, 1056, 1024)), "decode,", len(ref.decode(o, 0.2, 1056, 1024)), "tiny model; written to", OUT)


if __name__ == "__main__":
    main()
