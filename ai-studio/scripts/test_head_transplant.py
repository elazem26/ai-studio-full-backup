#!/usr/bin/env python3
"""اختبار مباشر لـ /head-transplant على :3030 — بلا حصة مزوّد.
يعرض: placement (hairColor/hairFrom/neckGapPx/synthNeck/qa) ويحفظ الناتج."""
import base64
import json
import sys
import urllib.request

BASE = "http://localhost:3030"


def durl(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def run(source_path: str, face_path: str, out_path: str) -> dict:
    payload = json.dumps({"source": durl(source_path), "face": durl(face_path)}).encode()
    req = urllib.request.Request(
        BASE + "/head-transplant",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    if not d.get("ok"):
        print("FAIL:", json.dumps(d, ensure_ascii=False)[:600])
        sys.exit(1)
    res = d["result"].split(",", 2)[1]
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(res))
    p = d.get("placement", {})
    keys = ["bodyTop", "centerX", "shoulderW", "headW", "scale", "padTop",
            "chinDrop", "synthNeck", "neckGapPx", "hairColor", "hairFrom", "dst"]
    print(json.dumps({k: p.get(k) for k in keys}, ensure_ascii=False))
    print("blend:", d.get("blend"), "qa:", d.get("qa"), "ms:", d.get("msTotal"))
    return p


if __name__ == "__main__":
    src, face, out = sys.argv[1], sys.argv[2], sys.argv[3]
    run(src, face, out)
    print("saved:", out)
