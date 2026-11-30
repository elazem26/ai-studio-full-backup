#!/usr/bin/env python3
"""Comprehensive API test battery for AI Studio pro (localhost:3000).
Prints a PASS/FAIL table; saves artifacts under /tmp/apitests."""
import json, subprocess, sys, os, time, base64

BASE = "http://localhost:3000"
OUT = "/tmp/apitests"
os.makedirs(OUT, exist_ok=True)
SRC = "/tmp/testimgs/src_face.jpg"
REF = "/tmp/testimgs/ref_garment.jpg"
results = []

def req(method, path, token=None, json_body=None, files=None, data=None, timeout=180):
    cmd = ["curl", "-s", "--max-time", str(timeout), "-X", method, BASE + path]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    if json_body is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(json_body)]
    if files:
        cmd += ["-F", files]
    if data:
        for kv in data:
            cmd += ["-F", kv]
    r = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except Exception:
        return {"_raw": r.stdout[:300], "_status": None}

def record(name, ok, detail=""):
    results.append((name, ok, str(detail)[:160]))
    print(f"{'PASS' if ok else 'FAIL':4s} | {name:42s} | {str(detail)[:120]}")

# ---------- login ----------
t0 = time.time()
login = req("POST", "/api/auth/login", json_body={"username": "mohamed", "password": "1970"})
TOKEN = login.get("token")
record("auth/login (owner mohamed/1970)", bool(TOKEN), f"user={login.get('user', {}).get('name')} role={login.get('user', {}).get('role')}")

me = req("GET", "/api/auth/me", token=TOKEN)
record("auth/me", me.get("isOwner") is True, f"isOwner={me.get('isOwner')}")

# ---------- system ----------
st = req("GET", "/api/system/status", token=TOKEN)
record("system/status", st.get("build", {}).get("version") is not None, f"version={st.get('build',{}).get('version')}")

ah = req("GET", "/api/ai-health")
record("ai-health", ah.get("aiAvailable") is True, f"status={ah.get('status')}")

es = req("POST", "/api/system/ensure-services", token=TOKEN, timeout=60)
record("system/ensure-services", "ok" in json.dumps(es)[:200] or es.get("ok") is True, json.dumps(es)[:120])

gs = req("GET", "/api/system/github-status", token=TOKEN)
record("system/github-status", gs is not None and not gs.get("_raw"), json.dumps(gs)[:120])

hb = req("POST", "/api/system/heartbeat", token=TOKEN)
record("system/heartbeat", hb is not None and not hb.get("_raw"), json.dumps(hb)[:100])

# ---------- upload ----------
up = subprocess.run(["curl", "-s", "--max-time", "120", "-X", "POST", BASE + "/api/images/upload",
                     "-H", f"Authorization: Bearer {TOKEN}", "-F", f"file=@{SRC};type=image/jpeg"],
                    capture_output=True, text=True)
try:
    upd = json.loads(up.stdout)
except Exception:
    upd = {"_raw": up.stdout[:200]}
src_path = upd.get("path") or upd.get("filePath") or upd.get("relativePath") or ""
record("images/upload (source face)", bool(src_path), f"keys={list(upd.keys())[:8]} w={upd.get('width')}")

up2 = subprocess.run(["curl", "-s", "--max-time", "120", "-X", "POST", BASE + "/api/images/upload",
                      "-H", f"Authorization: Bearer {TOKEN}", "-F", f"file=@{REF};type=image/jpeg"],
                     capture_output=True, text=True)
try:
    upd2 = json.loads(up2.stdout)
except Exception:
    upd2 = {"_raw": up2.stdout[:200]}
ref_path = upd2.get("path") or upd2.get("filePath") or upd2.get("relativePath") or ""
record("images/upload (reference garment)", bool(ref_path), f"keys={list(upd2.keys())[:8]} w={upd2.get('width')}")

if not src_path:
    print("UPLOAD FAILED — dump:", json.dumps(upd)[:500])
    json.dump(results, open(f"{OUT}/results.json", "w"))
    sys.exit(1)

# ---------- face detect ----------
fd = req("POST", "/api/images/face-detect", token=TOKEN, json_body={"imagePath": src_path}, timeout=120)
fdet = fd.get("faces") or fd.get("count")
record("images/face-detect", bool(fdet), f"count={fd.get('count')} faces={len(fd.get('faces', [])) if isinstance(fd.get('faces'), list) else fdet}")

# ---------- face swap (via 3030 proxy) ----------
t0 = time.time()
fs_res = req("POST", "/api/images/face-swap", token=TOKEN,
             json_body={"sourcePath": src_path, "facePath": ref_path, "mode": "swap"}, timeout=420)
ok_fs = bool(fs_res.get("resultPath") or fs_res.get("path") or (fs_res.get("image") or "").startswith("data:image"))
record("images/face-swap", ok_fs, f"{time.time()-t0:.0f}s keys={list(fs_res.keys())[:8]} err={fs_res.get('error','')}")

# ---------- garment swap (studio clothing swap) ----------
t0 = time.time()
gsw = req("POST", "/api/images/garment-swap", token=TOKEN,
          json_body={"sourcePath": src_path, "garmentPath": ref_path}, timeout=420)
ok_g = bool(gsw.get("resultPath") or gsw.get("jobId") or gsw.get("taskId") or (gsw.get("image") or "").startswith("data:image"))
record("images/garment-swap", ok_g, f"{time.time()-t0:.0f}s keys={list(gsw.keys())[:8]} err={gsw.get('error','')}")

# ---------- image tools (local + AI) ----------
tools = [
    ("images/expand",            {"imagePath": src_path, "direction": "all", "ratio": 1.2},        300),
    ("images/remove-background", {"imagePath": src_path},                                          240),
    ("images/enhance",           {"imagePath": src_path},                                          240),
    ("images/upscale",           {"imagePath": src_path, "scale": 2},                              240),
    ("images/restore",           {"imagePath": src_path},                                          240),
    ("images/colorize",          {"imagePath": src_path},                                          240),
    ("images/blur",              {"imagePath": src_path, "intensity": 5},                          120),
    ("images/sharpen",           {"imagePath": src_path},                                          120),
    ("images/rotate",            {"imagePath": src_path, "angle": 90},                             120),
    ("images/flip",              {"imagePath": src_path, "direction": "horizontal"},               120),
    ("images/crop",              {"imagePath": src_path, "x": 10, "y": 10, "width": 500, "height": 500}, 120),
    ("images/convert",           {"imagePath": src_path, "format": "png"},                         120),
    ("images/color-adjust",      {"imagePath": src_path, "brightness": 1.1, "contrast": 1.1},      120),
    ("images/filters",           {"imagePath": src_path, "filter": "grayscale"},                   120),
    ("images/watermark",         {"imagePath": src_path, "text": "TEST"},                          120),
    ("images/change-background", {"imagePath": src_path, "prompt": "beach sunset background"},     300),
    ("images/age-transform",     {"imagePath": src_path, "targetAge": 60},                         300),
    ("images/style-transform",   {"imagePath": src_path, "style": "anime"},                        300),
]
for name, body, tmo in tools:
    t0 = time.time()
    r = req("POST", "/api/" + name, token=TOKEN, json_body=body, timeout=tmo)
    has_img = bool(r.get("resultPath") or r.get("path") or r.get("url") or (r.get("image") or "").startswith("data:image") or (r.get("result") or "").startswith("data:image"))
    record(name, has_img or r.get("ok") is True, f"{time.time()-t0:.0f}s err={r.get('error', '')[:60]} keys={list(r.keys())[:6]}")

# ---------- object removal (3031 via API) ----------
t0 = time.time()
ro = req("POST", "/api/images/remove-object", token=TOKEN,
         json_body={"imagePath": src_path, "mask": [{"x": 400, "y": 100, "width": 120, "height": 120}]}, timeout=300)
has_img = bool(ro.get("resultPath") or ro.get("path") or (ro.get("image") or "").startswith("data:image"))
record("images/remove-object (LaMa/3031)", has_img or ro.get("ok") is True, f"{time.time()-t0:.0f}s keys={list(ro.keys())[:8]} err={ro.get('error','')}")

# ---------- AI generation ----------
t0 = time.time()
gen = req("POST", "/api/images/ai-generate", token=TOKEN,
          json_body={"prompt": "a red apple on a white table", "count": 1}, timeout=300)
ok_gen = bool(gen.get("images") or gen.get("resultPath") or gen.get("path") or (gen.get("image") or "").startswith("data:image"))
record("images/ai-generate", ok_gen, f"{time.time()-t0:.0f}s err={gen.get('error','')[:60]} keys={list(gen.keys())[:6]}")

t0 = time.time()
pe = req("POST", "/api/prompt/enhance", token=TOKEN, json_body={"prompt": "a cat"}, timeout=120)
record("prompt/enhance", bool(pe.get("enhanced") or pe.get("prompt") or pe.get("result")), f"{time.time()-t0:.0f}s err={pe.get('error','')[:60]}")

# ---------- chat / agents ----------
t0 = time.time()
ch = req("POST", "/api/chat", token=TOKEN, json_body={"message": "مرحبا، من أنت؟"}, timeout=120)
ch_ok = bool(ch.get("reply") or ch.get("response") or ch.get("message") or ch.get("content"))
record("chat (LLM)", ch_ok, f"{time.time()-t0:.0f}s err={ch.get('error','')[:60]}")

ag = req("GET", "/api/agents", token=TOKEN)
record("agents (list)", isinstance(ag, list) or ag.get("agents") is not None, f"n={len(ag) if isinstance(ag, list) else json.dumps(ag)[:80]}")

asr_list = req("GET", "/api/assistants", token=TOKEN)
record("assistants (list)", isinstance(asr_list, list) or asr_list.get("assistants") is not None, json.dumps(asr_list)[:80])

# ---------- admin ----------
stats = req("GET", "/api/admin/stats", token=TOKEN)
record("admin/stats", stats is not None and not stats.get("_raw"), json.dumps(stats)[:100])

users = req("GET", "/api/admin/users", token=TOKEN)
u_ok = isinstance(users, list) or isinstance(users.get("users"), list)
record("admin/users", u_ok, f"n={len(users) if isinstance(users, list) else len(users.get('users', []))}")

plans = req("GET", "/api/subscriptions/plans", token=TOKEN)
record("subscriptions/plans", plans is not None and not plans.get("_raw"), json.dumps(plans)[:80])

lk = req("GET", "/api/admin/llm-keys", token=TOKEN)
record("admin/llm-keys", lk is not None and not lk.get("_raw"), json.dumps(lk)[:100])

# ---------- task/backup ----------
bk = req("GET", "/api/backup/list", token=TOKEN)
record("backup/list", bk is not None and not bk.get("_raw"), json.dumps(bk)[:80])

ts = req("GET", "/api/task/status", token=TOKEN)
record("task/status", ts is not None and not ts.get("_raw"), json.dumps(ts)[:80])

# ---------- summary ----------
passed = sum(1 for _, ok, _ in results if ok)
print(f"\n===== SUMMARY: {passed}/{len(results)} PASS =====")
fails = [(n, d) for n, ok, d in results if not ok]
if fails:
    print("FAILED:")
    for n, d in fails:
        print("  -", n, "::", d[:120])
json.dump(results, open(f"{OUT}/results.json", "w"), ensure_ascii=False)
