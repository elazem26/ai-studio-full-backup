#!/usr/bin/env python3
"""Contact sheets for the 24/11 E2E round: full-frame comparisons + head
close-ups per person (hijab residue check) + face crops (identity check)."""
import glob
import os
import sys
from PIL import Image, ImageDraw, ImageFont

SRC = "/tmp/e2e-test/source.jpg"
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/e2e-speed"
RESULTS = sorted(glob.glob(f"{OUT_DIR}/result-*.png"))


import json as _json
_PERSONS = _json.load(open("/tmp/src-persons.json"))["persons"]

def _boxes_for(im, person):
    W, H = im.size
    p = _PERSONS[person]
    fx1, fy1, fx2, fy2 = p["faceBbox"]
    fw, fh = fx2 - fx1, fy2 - fy1
    return (
        (max(0, fx1 - 0.9*fw), max(0, fy1 - 1.3*fh), min(1, fx2 + 0.9*fw), min(1, fy2 + 0.9*fh)),
        (max(0, fx1 - 0.15*fw), max(0, fy1 - 0.15*fh), min(1, fx2 + 0.15*fw), min(1, fy2 + 0.15*fh)),
    )

def head_box(im, person):
    h, _ = _boxes_for(im, person)
    return (int(h[0]*W) if False else int(h[0]*im.size[0]), int(h[1]*im.size[1]), int(h[2]*im.size[0]), int(h[3]*im.size[1]))

def face_box(im, person):
    _, f = _boxes_for(im, person)
    return (int(f[0]*im.size[0]), int(f[1]*im.size[1]), int(f[2]*im.size[0]), int(f[3]*im.size[1]))

def load_src():
    im = Image.open(SRC).convert("RGB")
    im.thumbnail((1200, 1600))
    return im

def sheet_full():
    """Row 1: source + all results, full frames."""
    src = load_src()
    res = []
    for p in RESULTS:
        im = Image.open(p).convert("RGB")
        im.thumbnail((1200, 1600))
        res.append(im)
    cell_w, cell_h = 400, 533
    canvas = Image.new("RGB", (cell_w * (1 + len(res)), cell_h + 30), "white")
    d = ImageDraw.Draw(canvas)
    canvas.paste(src.resize((cell_w, int(cell_w * src.size[1] / src.size[0]))).crop((0, 0, cell_w, min(cell_h, int(cell_w * src.size[1] / src.size[0])))), (0, 30))
    d.text((10, 8), "SOURCE", fill="black")
    for i, im in enumerate(res):
        w = cell_w
        h = int(w * im.size[1] / im.size[0])
        canvas.paste(im.resize((w, min(h, cell_h))), ((i + 1) * cell_w, 30))
        d.text(((i + 1) * cell_w + 10, 8), f"RESULT {i+1}", fill="black")
    canvas.save(f"{OUT_DIR}/sheet-full.jpg", quality=72)
    print("sheet-full.jpg", canvas.size)

def sheet_heads():
    """Head close-ups: source + results side by side, per person."""
    src = load_src()
    res = [Image.open(p).convert("RGB") for p in RESULTS]
    for person in range(min(2, len(_PERSONS))):
        crops = []
        for im in [src] + res:
            W, H = im.size
            c = im.crop(head_box(im, person))
            c.thumbnail((360, 360))
            crops.append(c)
        cw, ch = 380, 400
        canvas = Image.new("RGB", (cw * len(crops), ch + 30), "white")
        d = ImageDraw.Draw(canvas)
        d.text((10, 8), f"PERSON {person+1} HEAD (scarf residue check)" if person == 0 else f"PERSON {person+1} HEAD (scarf residue check)", fill="black")
        for i, c in enumerate(crops):
            canvas.paste(c, (i * cw + 10, 30))
            d.text((i * cw + 12, 12), "SRC" if i == 0 else f"R{i}", fill="red")
        canvas.save(f"{OUT_DIR}/sheet-head-p{person+1}.jpg", quality=80)
        print(f"sheet-head-p{person+1}.jpg", canvas.size)

def sheet_faces():
    """Face close-ups per person for identity comparison."""
    src = load_src()
    res = [Image.open(p).convert("RGB") for p in RESULTS]
    for person in range(min(2, len(_PERSONS))):
        crops = []
        for im in [src] + res:
            W, H = im.size
            c = im.crop(face_box(im, person))
            c = c.resize((300, int(300 * c.size[1] / c.size[0])))
            crops.append(c)
        cw, ch = 310, 340
        canvas = Image.new("RGB", (cw * len(crops), ch + 30), "white")
        d = ImageDraw.Draw(canvas)
        d.text((10, 8), f"PERSON {person+1} FACE (identity check)", fill="black")
        for i, c in enumerate(crops):
            canvas.paste(c, (i * cw + 5, 30))
            d.text((i * cw + 8, 12), "SRC" if i == 0 else f"R{i}", fill="red")
        canvas.save(f"{OUT_DIR}/sheet-face-p{person+1}.jpg", quality=80)
        print(f"sheet-face-p{person+1}.jpg", canvas.size)

if __name__ == "__main__":
    if not RESULTS:
        print("no results yet in", OUT_DIR)
        sys.exit(0)
    sheet_full()
    sheet_heads()
    sheet_faces()
