#!/usr/bin/env python3
"""Build a small contact sheet of the latest head-transplant results."""
import sys, os
from PIL import Image

files = sys.argv[1:]
out = sys.argv[-1]
files = files[:-1]
TH = 420
imgs = []
for f in files:
    im = Image.open(f).convert("RGB")
    w, h = im.size
    s = TH / h
    im = im.resize((max(1, int(w * s)), TH))
    imgs.append((os.path.basename(f)[:44], im))
W = sum(im.size[0] for _, im in imgs) + 10 * (len(imgs) + 1)
H = TH + 40
sheet = Image.new("RGB", (W, H), (24, 24, 24))
x = 10
from PIL import ImageDraw
d = ImageDraw.Draw(sheet)
for name, im in imgs:
    sheet.paste(im, (x, 30))
    d.text((x, 8), name, fill=(255, 255, 255))
    x += im.size[0] + 10
sheet.save(out, quality=88)
print("saved", out, sheet.size)
