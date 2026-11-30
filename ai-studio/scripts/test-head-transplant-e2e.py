#!/usr/bin/env python3
"""E2E اختبار /head-transplant بصور المستخدم الحقيقية + لوحة مقارنة للفحص البصري."""
import base64, json, sys, urllib.request
from PIL import Image, ImageDraw

BASE = "http://localhost:3030"
SRC = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htr-src.jpg"   # الجسم بالوشاح
REF = sys.argv[2] if len(sys.argv) > 2 else "/tmp/htr-ref.jpg"   # المرجع بعروس محجبة
OUT = sys.argv[3] if len(sys.argv) > 3 else "/tmp/render/htr-result.png"
SHEET = sys.argv[4] if len(sys.argv) > 4 else "/tmp/render/htr-sheet.jpg"


def b64(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def main() -> int:
    payload = json.dumps({"source": b64(SRC), "face": b64(REF)}).encode()
    req = urllib.request.Request(
        BASE + "/head-transplant", data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    if not data.get("ok"):
        print("FAILED:", json.dumps(data, ensure_ascii=False)[:600])
        return 1
    img_b64 = data["result"].split(",", 2)[1]
    with open(OUT, "wb") as f:
        f.write(base64.b64decode(img_b64))
    print("placement:", json.dumps(data["placement"], ensure_ascii=False))
    print("qa:", json.dumps(data["qa"]), "blend:", data.get("blend"), "ms:", data.get("msTotal"))

    # ---- لوحة مقارنة: المصدر | المرجع | النتيجة + تكبير الوصلة ----
    src = Image.open(SRC).convert("RGB")
    ref = Image.open(REF).convert("RGB")
    res = Image.open(OUT).convert("RGB")
    H = 460
    def fit(im):
        w = int(im.size[0] * H / im.size[1])
        return im.resize((w, H))
    a, b_, c = fit(src), fit(ref), fit(res)
    W = a.size[0] + b_.size[0] + c.size[0] + 40
    sheet = Image.new("RGB", (W, H + 30), (245, 245, 245))
    d = ImageDraw.Draw(sheet)
    x = 10
    for im, label in ((a, "SOURCE (body)"), (b_, "REFERENCE (face)"), (c, "RESULT")):
        sheet.paste(im, (x, 26))
        d.text((x, 6), label, fill=(0, 0, 0))
        x += im.size[0] + 10
    sheet.save(SHEET, quality=80)
    # تكبير منطقة الوصلة (الرقبة/الأكتاف) من النتيجة
    pl = data["placement"]
    chin_y = pl["dst"][1] + int((pl["refFace"][3] - pl["refFace"][1]) * pl["scale"]) if pl.get("dst") else 0
    Wf, Hf = res.size
    cy = min(max(0, chin_y), Hf - 10)
    z = res.crop((max(0, pl["centerX"] - 900), max(0, cy - 420), min(Wf, pl["centerX"] + 900), min(Hf, cy + 420)))
    z.thumbnail((1100, 700))
    z.save("/tmp/render/htr-junction.jpg", quality=82)
    print("sheet + junction saved; result size:", res.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
