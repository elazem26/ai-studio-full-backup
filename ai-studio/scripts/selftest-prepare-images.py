#!/usr/bin/env python3
"""Re-run image searches capturing stdout, then download+detect."""
import json, subprocess, urllib.request, os, base64

DIR = "/tmp/selftest"
os.makedirs(DIR, exist_ok=True)
QUERIES = {
    "man":    "professional portrait photo of a single man smiling plain background",
    "woman":  "professional portrait photo of a single woman smiling plain background",
    "two":    "two people standing together outdoors full body",
    "group":  "group photo of four people standing together",
    "suit":   "elegant business suit jacket product photo on white",
    "dress":  "traditional arab dress kaftan product photo",
    "street": "busy street market scene with objects",
}

def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def search(q, name):
    try:
        out = subprocess.run(["z-ai", "image-search", "-q", q, "--count", "3",
                              "--gl", "us", "--no-rank"],
                             capture_output=True, text=True, timeout=150)
        txt = out.stdout
        i = txt.index("{")
        d = json.loads(txt[i:])
        if d.get("success") and d.get("results"):
            return d["results"]
    except Exception as e:
        print(f"search {name}: ERROR {e}")
    return []

for name, q in QUERIES.items():
    got = False
    for i, r in enumerate(search(q, name)):
        try:
            data = fetch(r["original_url"], None)
            dest = f"{DIR}/{name}-{i}.jpg"
            with open(dest, "wb") as f:
                f.write(data)
            print(f"{name}-{i}: {len(data)} bytes")
            got = True
            break
        except Exception as e:
            print(f"{name}-{i}: download failed {e}")
    if not got:
        print(f"{name}: NO IMAGE DOWNLOADED")
