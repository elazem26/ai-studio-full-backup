#!/usr/bin/env python3
"""Round 3: targeted re-tests with correct params + ai-generate investigation."""
import json, subprocess, os, time

BASE = "http://localhost:3000"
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

login = req("POST", "/api/auth/login", json_body={"username": "mohamed", "password": "1970"})
TOKEN = login["token"]

up = subprocess.run(["curl", "-s", "--max-time", "120", "-X", "POST", BASE + "/api/images/upload",
                     "-H", f"Authorization: Bearer {TOKEN}", "-F", "file=@/tmp/testimgs/src_face.jpg;type=image/jpeg"],
                    capture_output=True, text=True)
src = json.loads(up.stdout)["path"]

# 1. change-background (description mode)
t0 = time.time()
r = req("POST", "/api/images/change-background", token=TOKEN,
        json_body={"sourcePath": src, "mode": "description", "backgroundDescription": "sunset beach with palm trees"}, timeout=300)
ok = bool(r.get("url") or r.get("path")) or r.get("ok") is True
record("images/change-background (description)", ok, f"{time.time()-t0:.0f}s keys={list(r.keys())[:7]} err={str(r.get('error',''))[:60]}")

# 2. age-transform (preset young-adult→elderly)
t0 = time.time()
r = req("POST", "/api/images/age-transform", token=TOKEN,
        json_body={"sourcePath": src, "age": "elderly"}, timeout=300)
ok = bool(r.get("url") or r.get("path")) or r.get("ok") is True
record("images/age-transform (elderly)", ok, f"{time.time()-t0:.0f}s keys={list(r.keys())[:7]} err={str(r.get('error',''))[:60]}")

# 3. garment-swap with tasks contract (v10)
t0 = time.time()
r = req("POST", "/api/images/garment-swap", token=TOKEN,
        json_body={"sourcePath": src, "garmentPaths": ["/tmp/testimgs/ref_garment.jpg"],
                   "numResults": 1, "tasks": [{"sourceIndex": 1, "refImage": "/tmp/testimgs/ref_garment.jpg", "refIndex": 1}]},
        timeout=120)
jid = r.get("jobId") or r.get("jobIds")
ok = bool(jid)
if ok and isinstance(jid, list):
    jid = jid[0]
if jid:
    for _ in range(80):
        st = req("GET", f"/api/images/garment-swap?jobId={jid}", token=TOKEN, timeout=60)
        s = json.dumps(st)
        if '"done"' in s or '"completed"' in s or '"success"' in s:
            ok = True
            break
        if '"failed"' in s or '"error"' in s and "error" in st:
            ok = False
            break
        time.sleep(5)
record("images/garment-swap (tasks contract)", ok, f"{time.time()-t0:.0f}s job={jid} last={json.dumps(st if jid else r)[:120]}")

# 4. ai-generate with generous polling + server log check
t0 = time.time()
g = req("POST", "/api/images/ai-generate", token=TOKEN,
        json_body={"prompt": "a red apple on a white table", "aspectRatio": "1:1"}, timeout=120)
jid = g.get("jobId") or g.get("taskId")
print("ai-generate initial:", json.dumps(g)[:150], flush=True)
ok = False
st = {}
if jid:
    for _ in range(100):
        st = req("GET", f"/api/task/status?id={jid}", token=TOKEN, timeout=60)
        s = json.dumps(st)
        if '"completed"' in s or '"done"' in s:
            ok = True
            break
        if '"failed"' in s:
            break
        time.sleep(4)
record("images/ai-generate (poll 400s)", ok, f"{time.time()-t0:.0f}s job={jid} last={json.dumps(st)[:160]}")

# 5. chat — correct check
t0 = time.time()
ch = req("POST", "/api/chat", token=TOKEN, json_body={"messages": [{"role": "user", "content": "قل مرحبا بكلمة واحدة فقط"}]}, timeout=120)
txt = (ch.get("response") or ch.get("reply") or "")
record("chat (LLM glm)", bool(txt), f"{time.time()-t0:.0f}s provider={ch.get('provider')} model={ch.get('model')} reply={txt[:60]}")

passed = sum(1 for _, ok, _ in results if ok)
print(f"\n===== ROUND3 SUMMARY: {passed}/{len(results)} PASS =====")
json.dump(results, open("/tmp/apitests/results3.json", "w"), ensure_ascii=False)
