"""Exports a finder.py run (best.pt) to the ONNX file the tracker loads, exactly as `finder.py train` does at its end,
for a run whose model.onnx is missing. Run in the training venv (torch) from the repo root:

    python3 umeframe/finder/export_onnx.py RUN_DIR      -> RUN_DIR/model.onnx (refuses to overwrite one)

Then check it: python3 umeframe/finder/check_model.py RUN_DIR/model.onnx --metrics RUN_DIR/metrics.json
"""
import os
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    run = argv[0]
    out = os.path.join(run, "model.onnx")
    if os.path.exists(out):
        print(f"{out} exists already; nothing done")
        return 1
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "train"))
    import torch
    import finder
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
    model = finder.build_model(ck["width"])
    model.load_state_dict(ck["model"])
    model.eval()
    size = int(ck["size"])
    torch.onnx.export(model, torch.rand(1, 1, size, size), out, input_names=["image"], output_names=["out"],
                      opset_version=17, dynamo=False)
    print(f"wrote {out} ({size} px, width {ck['width']}, threshold in best.pt {ck['thr']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
