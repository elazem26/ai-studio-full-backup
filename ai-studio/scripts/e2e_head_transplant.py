#!/usr/bin/env python3
"""E2E كامل لتركيب الرأس عبر /api/images/face-swap (نداء توليد واحد + تحقق)."""
import json
import sys
import urllib.request

URL = "http://localhost:3000/api/images/face-swap"


def run(source: str, face: str, out: str) -> dict:
    payload = json.dumps({
        "sourcePath": source,
        "facePath": face,
        "mode": "head-transplant",
    }).encode()
    req = urllib.request.Request(
        URL, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=420) as r:
        d = json.loads(r.read().decode())
    keep = {k: d.get(k) for k in
            ["url", "method", "blend", "msTotal", "refined", "attemptsUsed",
             "identityLocked", "hairColor", "verifyReason", "warning", "width", "height"]}
    print(json.dumps(keep, ensure_ascii=False))
    if d.get("path"):
        import shutil
        shutil.copyfile(d["path"], out)
        print("saved:", out)
    return d


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3])
