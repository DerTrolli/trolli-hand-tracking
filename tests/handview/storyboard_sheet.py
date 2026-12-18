#!/usr/bin/env python3
"""Contact sheets for ghost_storyboard: one PNG per take, its frames tiled with the spoken text under each tile and the
take id as the title (Trolli Tools look: dark background, white text, ACCENT title).

  storyboard_sheet.py <storyboard.json> <pictures dir> <out dir> [--cols 4] [--tile 360]

<pictures dir> holds ghost_storyboard's <take id>_<NN>.png; writes <out dir>/<take id>_sheet.png."""
import argparse
import json
import os
import textwrap

from PIL import Image, ImageDraw, ImageFont

BG = (22, 24, 30)
TEXT = (255, 255, 255)
DIM = (150, 154, 166)
ACCENT = (255, 153, 51)
FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "recorder", "handrec", "fonts")


def font(size, bold=False):
    for p in (os.path.join(FONTS, "Inter-SemiBold.otf" if bold else "Inter-Regular.otf"),
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def wrap(draw, text, fnt, width):
    """Wrap by pixel width (words; a word wider than the line is cut by the tile)."""
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur] if cur else lines


def sheet(take_id, frames, pics, cols, tile):
    pad, title_h = 14, 64
    tfont, ffont, nfont = font(30, True), font(17), font(15)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    texts = [wrap(probe, f.get("text", ""), ffont, tile) for f in frames]
    text_h = max([len(t) for t in texts] + [1]) * 23 + 8
    rows = (len(frames) + cols - 1) // cols
    w = cols * tile + (cols + 1) * pad
    h = title_h + rows * (tile + text_h + pad) + pad
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    d.text((pad, 14), take_id, font=tfont, fill=ACCENT)
    d.text((w - pad, 24), f"{len(frames)} steps", font=nfont, fill=DIM, anchor="ra")
    for i, f in enumerate(frames):
        x = pad + (i % cols) * (tile + pad)
        y = title_h + (i // cols) * (tile + text_h + pad)
        path = os.path.join(pics, f"{take_id}_{i:02d}.png")
        if os.path.exists(path):
            im.paste(Image.open(path).convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y))
        else:
            d.rectangle((x, y, x + tile - 1, y + tile - 1), outline=DIM)
            d.text((x + tile // 2, y + tile // 2), "missing", font=nfont, fill=DIM, anchor="mm")
        d.text((x + 8, y + 6), str(i + 1), font=nfont, fill=TEXT)
        for k, line in enumerate(texts[i]):
            d.text((x, y + tile + 6 + 23 * k), line, font=ffont, fill=TEXT)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("storyboard")
    ap.add_argument("pictures")
    ap.add_argument("out")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--tile", type=int, default=360)
    a = ap.parse_args()
    with open(a.storyboard, encoding="utf-8") as f:
        data = json.load(f)
    os.makedirs(a.out, exist_ok=True)
    for take in data["takes"]:
        im = sheet(take["id"], take["frames"], a.pictures, a.cols, a.tile)
        p = os.path.join(a.out, f"{take['id']}_sheet.png")
        im.save(p)
        print(p)


if __name__ == "__main__":
    main()
