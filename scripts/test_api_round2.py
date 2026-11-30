#!/usr/bin/env python3
"""Round 2: corrected-field API tests for AI Studio pro."""
import json, subprocess, sys, os, time

BASE = "http://localhost:3000"
OUT = "/tmp/apitests"
os.makedirs(OUT, exist_ok=True)
SRC = "/tmp/testimgs/src_face.jpg"
REF = "/tmp/testimgs/ref_garment.jpg"
results = []

def req(method, path, token=None, json_body=None, timeout=180):
    cmd = ["curl", "-s", "--max-time", str(timeout), "-X", method, BASE + path]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    if json_body is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(json_body)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"_raw": r.stdout[:300]}

def record(name, ok, detail=""):
    results.append((name, ok, str(detail)[:200]))
    print(f"{'PASS' if ok else 'FAIL':4s} | {name:42s} | {str(detail)[:140]}", flush=True)

def is_img_result(r):
    if not isinstance(r, dict):
        return False
    for k in ("resultPath", "path", "url", "resultUrl"):
        if r.get(k):
            return True
    for k in ("image", "result", "dataUrl", "imageDataUrl"):
        v = r.get(k)
        if isinstance(v, str) and v.startswith("data:image"):
            return True
    if isinstance(r.get("images"), list) and r["images"]:
        return True
    return False

login = req("POST", "/api/auth/login", json_body={"username": "mohamed", "password": "1970"})
TOKEN = login.get("token")
record("auth/login", bool(TOKEN), login.get("user", {}).get("name"))

# upload source
up = subprocess.run(["curl", "-s", "--max-time", "120", "-X", "POST", BASE + "/api/images/upload",
                     "-H", f"Authorization: Bearer {TOKEN}", "-F", f"file=@{SRC};type=image/jpeg"],
                    capture_output=True, text=True)
upd = json.loads(up.stdout)
print("UPLOAD KEYS:", list(upd.keys()), flush=True)
src_path = upd.get("path") or upd.get("url") or upd.get("id") or upd.get("filePath") or ""
record("images/upload", bool(src_path), f"w={upd.get('width')} h={upd.get('height')}")

# resolve what src_path looks like (url? path?)
if src_path.startswith("http"):
    src_file = src_path  # api may accept url
else:
    src_file = src_path

def poll_job(job_id, timeout_s=300, interval=4):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st = req("GET", f"/api/task/status?id={job_id}", token=TOKEN)
        s = st.get("status") or st.get("state")
        if s in ("completed", "done", "success", "finished"):
            return st, True
        if s in ("failed", "error"):
            return st, False
        time.sleep(interval)
    return st, False

# ---------- image tools with correct fields ----------
tools = [
    ("images/expand",            {"sourcePath": src_file, "direction": "all", "percentage": 25}, 300),
    ("images/remove-background", {"sourcePath": src_file},                                      240),
    ("images/enhance",           {"sourcePath": src_file},                                      240),
    ("images/upscale",           {"sourcePath": src_file, "target": "2x"},                      240),
    ("images/restore",           {"sourcePath": src_file},                                      240),
    ("images/colorize",          {"sourcePath": src_file},                                      240),
    ("images/blur",              {"sourcePath": src_file, "radius": 5},                         120),
    ("images/sharpen",           {"sourcePath": src_file, "amount": 60},                        120),
    ("images/rotate",            {"sourcePath": src_file, "angle": 90},                         120),
    ("images/flip",              {"sourcePath": src_file, "direction": "horizontal"},           120),
    ("images/crop",              {"sourcePath": src_file},                                      120),
    ("images/color-adjust",      {"sourcePath": src_file, "brightness": 1.1, "contrast": 1.1},  120),
    ("images/filters",           {"sourcePath": src_file, "filter": "grayscale"},               120),
    ("images/watermark",         {"sourcePath": src_file, "text": "TEST", "position": "bottom-right"}, 120),
    ("images/change-background", {"sourcePath": src_file, "mode": "ai", "backgroundDescription": "beach sunset"}, 300),
    ("images/age-transform",     {"sourcePath": src_file, "image": src_file, "age": 60},        300),
    ("images/style-transform",   {"sourcePath": src_file, "image": src_file, "style": "anime"}, 300),
]
for name, body, tmo in tools:
    t0 = time.time()
    r = req("POST", "/api/" + name, token=TOKEN, json_body=body, timeout=tmo)
    ok = is_img_result(r) or r.get("ok") is True
    if r.get("jobId") or r.get("taskId"):  # async → poll
        st, ok = poll_job(r.get("jobId") or r.get("taskId"))
        r = {"job": st}
    record(name, ok, f"{time.time()-t0:.0f}s err={str(r.get('error',''))[:70]} keys={list(r.keys())[:7] if isinstance(r, dict) else ''}")

# ---------- remove-object with maskDataUrl ----------
mask_img = subprocess.run(["python3", "-c", """
import base64
from PIL import Image, ImageDraw
im = Image.new('RGB', (1024, 1024), (0, 0, 0))
d = ImageDraw.Draw(im)
d.ellipse([400, 100, 560, 260], fill=(255, 255, 255))
import io
buf = io.BytesIO(); im.save(buf, 'PNG')
print('data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode())
"""], capture_output=True, text=True).stdout.strip()
t0 = time.time()
ro = req("POST", "/api/images/remove-object", token=TOKEN,
         json_body={"sourcePath": src_file, "maskDataUrl": mask_img}, timeout=300)
ok_ro = is_img_result(ro) or ro.get("ok") is True
if ro.get("jobId") or ro.get("taskId"):
    st, ok_ro = poll_job(ro.get("jobId") or ro.get("taskId"))
record("images/remove-object", ok_ro, f"{time.time()-t0:.0f}s err={str(ro.get('error',''))[:70]}")

# ---------- ai-generate (async) ----------
t0 = time.time()
gen = req("POST", "/api/images/ai-generate", token=TOKEN,
          json_body={"prompt": "a red apple on a white table", "aspectRatio": "1:1"}, timeout=120)
ok_gen = gen.get("ok") is True and (gen.get("jobId") or gen.get("taskId"))
if ok_gen:
    st, ok_gen = poll_job(gen.get("jobId") or gen.get("taskId"), timeout_s=300)
    if ok_gen and isinstance(st, dict):
        # verify produced file exists & is an image
        p = st.get("resultPath") or st.get("path") or st.get("url") or ""
        if p and not p.startswith("data:"):
            full = p if p.startswith("/") else f"/home/z/my-project/ai-studio/data/{p}"
            rr = subprocess.run(["python3", "-c", f"""
from PIL import Image
im = Image.open({full!r})
print(im.size, im.format)
"""], capture_output=True, text=True)
            print("   AI-GEN artifact:", full, "->", rr.stdout.strip() or rr.stderr.strip()[:80], flush=True)
record("images/ai-generate (async+verify)", ok_gen, f"{time.time()-t0:.0f}s err={str((gen if not ok_gen else st).get('error',''))[:70]}")

# ---------- garment swap (correct fields) ----------
t0 = time.time()
gsw = req("POST", "/api/images/garment-swap", token=TOKEN,
          json_body={"sourcePath": src_file, "garmentPaths": [REF]}, timeout=300)
ok_g = bool(gsw.get("jobId") or gsw.get("taskId") or gsw.get("jobIds") or is_img_result(gsw))
jids = gsw.get("jobIds") or ([gsw.get("jobId")] if gsw.get("jobId") else [])
if jids:
    st, ok_g = poll_job(jids[0], timeout_s=400)
record("images/garment-swap", ok_g, f"{time.time()-t0:.0f}s err={str(gsw.get('error') or gsw.get('message',''))[:80]} keys={list(gsw.keys())[:7]}")

# ---------- chat (messages array) ----------
t0 = time.time()
ch = req("POST", "/api/chat", token=TOKEN,
         json_body={"messages": [{"role": "user", "content": "قل مرحبا بكلمة واحدة"}]}, timeout=120)
ch_text = ch.get("reply") or ch.get("response") or ch.get("content") or (ch.get("message") or {}).get("content") if isinstance(ch.get("message"), dict) else ch.get("message")
ch_ok = bool(ch_text) and "No user message" not in str(ch)
record("chat (LLM)", ch_ok, f"{time.time()-t0:.0f}s reply={str(ch_text or ch)[:90]}")

# ---------- ensure-services (GET) ----------
t0 = time.time()
es = req("GET", "/api/system/ensure-services", token=TOKEN, timeout=120)
record("system/ensure-services (GET)", es is not None and not es.get("_raw"), json.dumps(es)[:120])

# ---------- video endpoints (validation-level: no video uploaded yet) ----------
vf = req("POST", "/api/video/frame-detect", token=TOKEN, json_body={"videoPath": "nonexistent.mp4"}, timeout=60)
record("video/frame-detect (validation)", isinstance(vf, dict) and ("error" in vf or "frames" in vf), json.dumps(vf)[:100])

# ---------- summary ----------
passed = sum(1 for _, ok, _ in results if ok)
print(f"\n===== ROUND2 SUMMARY: {passed}/{len(results)} PASS =====")
json.dump(results, open(f"{OUT}/results2.json", "w"), ensure_ascii=False)
