#!/usr/bin/env python3
"""Comprehensive AI Studio self-test harness — calls every tool exactly like the UI does.
Sequential execution (global processing lock). Results -> /tmp/selftest/results.json + per-test logs."""
import json, os, sys, time, base64, subprocess, traceback, io, uuid
import requests
from PIL import Image

BASE = "http://localhost:3000"
DIR = "/tmp/selftest"
RESULTS = []
LOG = open(f"{DIR}/harness.log", "a", buffering=1)

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    LOG.write(line + "\n")

def record(name, ok, detail="", extra=None):
    r = {"name": name, "ok": bool(ok), "detail": str(detail)[:400]}
    if extra:
        r["extra"] = extra
    RESULTS.append(r)
    log(f"{'PASS' if ok else 'FAIL'} {name} :: {str(detail)[:220]}")
    return r

def upload_image(path, field="file"):
    """Upload via /api/images/upload exactly like UI → returns path/url/w/h."""
    with open(path, "rb") as f:
        r = requests.post(f"{BASE}/api/images/upload", files={field: (os.path.basename(path), f, "image/jpeg")}, timeout=120)
    d = r.json()
    return d

def poll_task(task_id, timeout=300, interval=3):
    """Poll GET /api/task/status?id= until done/error."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            d = requests.get(f"{BASE}/api/task/status", params={"id": task_id}, timeout=30).json()
            st = d.get("status")
            if st == "done":
                return d.get("result")
            if st == "error":
                return {"__error__": d.get("error") or "task error"}
        except Exception as e:
            log(f"poll_task {task_id}: transient {e}")
        time.sleep(interval)
    return {"__error__": f"timeout {timeout}s"}

def poll_url(url, params, timeout=600, interval=3, done_keys=("done",), result_key="result"):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            d = requests.get(url, params=params, timeout=60).json()
            last = d
            if d.get("status") == "error":
                return {"__error__": d.get("error") or d.get("errorAr") or "job error"}
            if d.get("status") in done_keys or d.get("done") is True:
                return d
        except Exception as e:
            log(f"poll {url}: transient {e}")
        time.sleep(interval)
    return {"__error__": f"timeout {timeout}s", "__last__": last}

def ai_post(url, payload, timeout=600, retries_429=6):
    """POST JSON with busy-lock 429 retry + 503 model-download retry."""
    for i in range(retries_429):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
        except requests.exceptions.Timeout:
            return 504, {"__error__": f"HTTP timeout after {timeout}s"}
        if r.status_code == 429:
            ra = 5
            try:
                ra = int(r.json().get("retryAfter", 5))
            except Exception:
                pass
            log(f"429 busy — wait {ra}s ({i+1}/{retries_429})")
            time.sleep(ra + 1)
            continue
        if r.status_code == 503 and r.json().get("downloading"):
            log(f"503 downloading progress={r.json().get('progress')} — wait 15s")
            time.sleep(15)
            continue
        return r.status_code, r.json()
    return 429, {"__error__": "busy lock persists"}

def find_result_file(p, retries=3, gap=2):
    """Search all data roots; retry to beat file-write races (task done before flush)."""
    for attempt in range(retries):
        found = _find_result_file_once(p)
        if found:
            return found
        if attempt < retries - 1:
            time.sleep(gap)
    return ""

def _find_result_file_once(p):
    if not p:
        return ""
    base = os.path.basename(p)
    cands = []
    # مسار مطلق حقيقي (مثل /home/z/my-project/data/results/x.png) — ليس رابط URL
    if os.path.isabs(p) and not p.startswith(("/results/", "/uploads/")):
        cands.append(p)
    # روابط URL مثل /results/x.png و /uploads/x.png — تُبحث في كل جذور البيانات
    cands += [
        f"/home/z/my-project/data/results/{base}",
        f"/home/z/my-project/.next/standalone/data/results/{base}",
        f"/home/z/my-project/data/uploads/{base}",
        f"/home/z/my-project/.next/standalone/data/uploads/{base}",
        f"/home/z/my-project/mini-services/face-swap-pro/data/results/{base}",
        f"/home/z/my-project/data{p}",
        f"/home/z/my-project{p}",
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    return ""

def check_result_image(res, name, src_w=None, src_h=None, tolerance=0.06):
    """Verify result file exists, is a valid image, record dims + aspect-distortion."""
    try:
        p = res.get("path") or res.get("url") or ""
        fp = find_result_file(p)
        if not fp:
            return record(name, False, f"result file missing: {p}")
        im = Image.open(fp)
        im.load()
        w, h = im.size
        ratio = round(w / h, 3) if h else 0
        distort = None
        if src_w and src_h:
            src_ratio = src_w / src_h
            distort = abs(ratio - src_ratio) / src_ratio
        return record(name, True,
                      f"ok {w}x{h} ratio={ratio}" + (f" aspect_dev={distort:.1%}" if distort is not None else ""),
                      {"width": w, "height": h, "aspect_dev": round(distort, 4) if distort is not None else None,
                       "url": res.get("url"), "path": res.get("path")})
    except Exception as e:
        return record(name, False, f"verify error: {e}")

def run_test(name, fn):
    log(f"=== START {name} ===")
    try:
        fn()
    except Exception as e:
        record(name, False, f"EXCEPTION {type(e).__name__}: {e}")
        log(traceback.format_exc())

# ============ GROUP A: sharp-only image tools ============
def t_rotate():
    d = upload_image(f"{DIR}/man-0.jpg")
    src = d["path"]
    r = requests.post(f"{BASE}/api/images/rotate", json={"sourcePath": src, "angle": 90}, timeout=120).json()
    check_result_image(r, "images/rotate", d["width"], d["height"], tolerance=0.5)  # rotation flips ratio

def t_flip():
    d = upload_image(f"{DIR}/woman-0.jpg")
    r = requests.post(f"{BASE}/api/images/flip", json={"sourcePath": d["path"], "direction": "horizontal"}, timeout=120).json()
    check_result_image(r, "images/flip", d["width"], d["height"])

def t_crop():
    d = upload_image(f"{DIR}/man-0.jpg")
    r = requests.post(f"{BASE}/api/images/crop", json={"sourcePath": d["path"], "left": 100, "top": 100, "width": 600, "height": 800}, timeout=120).json()
    check_result_image(r, "images/crop")
    if r.get("width") != 600 or r.get("height") != 800:
        record("images/crop-dims", False, f"expected 600x800 got {r.get('width')}x{r.get('height')}")

def t_color_adjust():
    d = upload_image(f"{DIR}/woman-0.jpg")
    r = requests.post(f"{BASE}/api/images/color-adjust", json={"sourcePath": d["path"], "brightness": 10, "contrast": 15, "saturation": 20}, timeout=120).json()
    check_result_image(r, "images/color-adjust", d["width"], d["height"])

def t_watermark():
    d = upload_image(f"{DIR}/man-0.jpg")
    r = requests.post(f"{BASE}/api/images/watermark", json={"sourcePath": d["path"], "text": "SELFTEST", "opacity": 0.4}, timeout=120).json()
    check_result_image(r, "images/watermark", d["width"], d["height"])

def t_filters():
    d = upload_image(f"{DIR}/woman-0.jpg")
    r = requests.post(f"{BASE}/api/images/filters", json={"sourcePath": d["path"], "filter": "grayscale"}, timeout=120).json()
    check_result_image(r, "images/filters", d["width"], d["height"])

def t_sharpen():
    d = upload_image(f"{DIR}/man-0.jpg")
    r = requests.post(f"{BASE}/api/images/sharpen", json={"sourcePath": d["path"], "amount": 1.5}, timeout=120).json()
    check_result_image(r, "images/sharpen", d["width"], d["height"])

def t_blur():
    d = upload_image(f"{DIR}/woman-0.jpg")
    r = requests.post(f"{BASE}/api/images/blur", json={"sourcePath": d["path"], "radius": 5}, timeout=120).json()
    check_result_image(r, "images/blur", d["width"], d["height"])

def t_export():
    d = upload_image(f"{DIR}/man-0.jpg")
    r = requests.post(f"{BASE}/api/images/export", json={"sourcePath": d["path"], "format": "png", "quality": 90}, timeout=120).json()
    ok = r.get("url") and str(r.get("format", "png")).lower() == "png"
    if ok:
        fp = f"/home/z/my-project/data/results/{os.path.basename(r['url'])}"
        with open(fp, "rb") as f:
            head = f.read(8)
        ok = head[:4] == b"\x89PNG"
    record("images/export-png", bool(ok), f"format={r.get('format')} magic={ok}")

def t_convert():
    raw = open(f"{DIR}/woman-0.jpg", "rb").read()
    r = requests.post(f"{BASE}/api/images/convert", params={"filename": "selftest-convert.jpg", "size": len(raw), "targetFormat": "png", "quality": "high"},
                      data=raw, headers={"Content-Type": "application/octet-stream"}, timeout=120).json()
    res = poll_task(r.get("taskId"), timeout=180)
    if res.get("__error__"):
        record("images/convert", False, res["__error__"])
    else:
        check_result_image(res, "images/convert")

def t_upscale():
    d = upload_image(f"{DIR}/dress-0.jpg")
    r = requests.post(f"{BASE}/api/images/upscale", json={"sourcePath": d["path"], "target": "fullHd"}, timeout=180).json()
    check_result_image(r, "images/upscale", d["width"], d["height"])

# ============ GROUP B: mini-service tools (3030/3031) ============
def t_face_detect():
    d = upload_image(f"{DIR}/two-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/face-detect", {"imagePath": d["path"], "mode": "faces"}, timeout=90)
    ok = code == 200 and r.get("ok") and r.get("count", 0) >= 1
    record("images/face-detect", ok, f"code={code} count={r.get('count')}")
    code, r2 = ai_post(f"{BASE}/api/images/face-detect", {"imagePath": d["path"], "mode": "persons"}, timeout=90)
    ok2 = code == 200 and r2.get("ok") and r2.get("count", 0) >= 1
    record("images/face-detect-persons", ok2, f"code={code} count={r2.get('count')}")

def t_face_swap_single():
    src = upload_image(f"{DIR}/man-0.jpg")
    face = upload_image(f"{DIR}/woman-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/face-swap", {"sourcePath": src["path"], "facePath": face["path"]}, timeout=300)
    if code != 200:
        record("images/face-swap-single", False, f"code={code} {r}")
        return
    check_result_image(r, "images/face-swap-single", src["width"], src["height"])

def t_face_swap_multi():
    src = upload_image(f"{DIR}/two-0.jpg")       # 2 faces
    face1 = upload_image(f"{DIR}/man-0.jpg")     # 1 face
    face2 = upload_image(f"{DIR}/woman-0.jpg")   # 1 face
    code, r = ai_post(f"{BASE}/api/images/face-swap",
                      {"sourcePath": src["path"], "facePath": face1["path"],
                       "mappings": [{"sourceIndex": 0, "faceIndex": 0}]}, timeout=300)
    if code != 200:
        record("images/face-swap-multi", False, f"code={code} {r}")
        return
    check_result_image(r, "images/face-swap-multi", src["width"], src["height"])

def t_head_transplant():
    """head-transplant: source must have NO face (409 otherwise) — crop headless body from group photo."""
    src = upload_image(f"{DIR}/group-0.jpg")
    # crop lower half (bodies, no face) to make a headless source
    im = Image.open(f"{DIR}/group-0.jpg")
    w, h = im.size
    body = im.crop((0, int(h * 0.45), w // 2, h))
    buf = io.BytesIO(); body.save(buf, "JPEG", quality=92)
    d = upload_image_bytes(buf.getvalue(), "headless-body.jpg")
    face = upload_image(f"{DIR}/woman-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/face-swap",
                      {"sourcePath": d["path"], "facePath": face["path"], "mode": "head-transplant"}, timeout=300)
    if code != 200:
        record("images/head-transplant", False, f"code={code} {json.dumps(r)[:300]}")
        return
    ok = r.get("ok") is not False and (r.get("url") or r.get("result"))
    if ok:
        check_result_image(r, "images/head-transplant")
        log(f"head-transplant placement={json.dumps(r.get('placement', {}))[:150]}")
    else:
        record("images/head-transplant", False, json.dumps(r)[:300])

def upload_image_bytes(data, filename):
    r = requests.post(f"{BASE}/api/images/upload", files={"file": (filename, data, "image/jpeg")}, timeout=120)
    return r.json()

def t_remove_object_mask():
    """mask mode via 3031 /inpaint — draw a simple rectangular mask on street scene."""
    im = Image.open(f"{DIR}/street-0.jpg").convert("RGB")
    im = im.resize((1024, int(1024 * im.size[1] / im.size[0])))
    w, h = im.size
    from PIL import ImageDraw
    dr = ImageDraw.Draw(im)
    dr.rectangle([w//2-80, h//2-80, w//2+80, h//2+80], fill=(255, 255, 255))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=92)
    src = upload_image_bytes(buf.getvalue(), "street-masked.jpg")
    mask = Image.new("L", (w, h), 0)
    dr2 = ImageDraw.Draw(mask)
    dr2.rectangle([w//2-80, h//2-80, w//2+80, h//2+80], fill=255)
    mbuf = io.BytesIO(); mask.save(mbuf, "PNG")
    b64mask = base64.b64encode(mbuf.getvalue()).decode()
    code, r = ai_post(f"{BASE}/api/images/remove-object",
                      {"sourcePath": src["path"], "maskDataUrl": f"data:image/png;base64,{b64mask}",
                       "growPx": 6, "featherPx": 4}, timeout=300)
    if code != 200:
        record("images/remove-object-mask", False, f"code={code} {json.dumps(r)[:250]}")
        return
    check_result_image(r, "images/remove-object-mask", im.size[0], im.size[1])

def t_remove_object_ai():
    d = upload_image(f"{DIR}/street-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/remove-object",
                      {"sourcePath": d["path"], "objectDescription": "a person walking in the background", "keepHeadwear": True}, timeout=600)
    if code != 200:
        record("images/remove-object-ai", False, f"code={code} {json.dumps(r)[:250]}")
        return
    if r.get("ok") is False and r.get("needsConfirmation"):
        record("images/remove-object-ai", False, f"needsConfirmation {r.get('questionAr')}")
        return
    check_result_image(r, "images/remove-object-ai", d["width"], d["height"])

def t_proxy_swap():
    with open(f"{DIR}/man-0.jpg", "rb") as f1, open(f"{DIR}/woman-0.jpg", "rb") as f2:
        r = requests.post(f"{BASE}/api/proxy/swap", files={"source": ("s.jpg", f1, "image/jpeg"), "face": ("f.jpg", f2, "image/jpeg")}, timeout=300)
    if r.status_code != 200:
        record("proxy/swap", False, f"code={r.status_code} {r.text[:200]}")
        return
    im = Image.open(io.BytesIO(r.content))
    im.load()
    record("proxy/swap", True, f"binary png {im.size[0]}x{im.size[1]} url={r.headers.get('X-Result-Url')}")

# ============ GROUP C: AI gateway image tools ============
def _ai_tool(name, payload, src_path=None, timeout=600):
    d = upload_image(src_path) if src_path else None
    if d:
        payload = {"sourcePath": d["path"], **payload}
    code, r = ai_post(f"{BASE}/api/images/{name}", payload, timeout=timeout)
    if code != 200:
        record(f"images/{name}", False, f"code={code} {json.dumps(r)[:250]}")
        return
    if r.get("ok") is False and r.get("needsConfirmation"):
        record(f"images/{name}", False, f"needsConfirmation: {r.get('questionAr')}")
        return
    check_result_image(r, f"images/{name}", d["width"] if d else None, d["height"] if d else None)

def t_agent_edit():
    d = upload_image(f"{DIR}/man-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/agent-edit",
                      {"sourcePath": d["path"], "instruction": "change the background to a calm beach at sunset", "keepHeadwear": True}, timeout=120)
    if code != 200:
        record("images/agent-edit", False, f"code={code} {json.dumps(r)[:200]}")
        return
    res = poll_task(r.get("taskId"), timeout=420)
    if res.get("__error__"):
        record("images/agent-edit", False, res["__error__"])
        return
    check_result_image(res, "images/agent-edit", d["width"], d["height"])

def t_enhance():
    d = upload_image(f"{DIR}/dress-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/enhance", {"sourcePath": d["path"], "quality": "hd", "keepHeadwear": True}, timeout=600)
    if code != 200:
        record("images/enhance", False, f"code={code} {json.dumps(r)[:250]}")
        return
    check_result_image(r, "images/enhance", d["width"], d["height"], tolerance=0.08)

def t_restore():
    _ai_tool("restore", {"keepHeadwear": True}, src_path=f"{DIR}/street-0.jpg", timeout=600)

def t_colorize():
    im = Image.open(f"{DIR}/man-0.jpg").convert("L").convert("RGB")
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    d = upload_image_bytes(buf.getvalue(), "grayscale-man.jpg")
    code, r = ai_post(f"{BASE}/api/images/colorize", {"sourcePath": d["path"], "keepHeadwear": True}, timeout=600)
    if code != 200:
        record("images/colorize", False, f"code={code} {json.dumps(r)[:250]}")
        return
    check_result_image(r, "images/colorize", d["width"], d["height"])

def t_face_retouch():
    _ai_tool("face-retouch", {"keepHeadwear": True}, src_path=f"{DIR}/woman-0.jpg", timeout=600)

def t_style_transform():
    _ai_tool("style-transform", {"style": "anime"}, src_path=f"{DIR}/man-0.jpg", timeout=600)

def t_remove_background():
    _ai_tool("remove-background", {"backgroundColor": "#ffffff"}, src_path=f"{DIR}/dress-0.jpg", timeout=600)

def t_change_background():
    _ai_tool("change-background", {"mode": "description", "backgroundDescription": "a sunny park with green trees", "keepHeadwear": True}, src_path=f"{DIR}/woman-0.jpg", timeout=600)

def t_age_transform():
    d = upload_image(f"{DIR}/man-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/age-transform", {"image": d["path"], "sourcePath": d["path"], "age": "elderly", "gender": "male", "keepHeadwear": True}, timeout=600)
    if code != 200:
        record("images/age-transform", False, f"code={code} {json.dumps(r)[:250]}")
        return
    check_result_image(r, "images/age-transform", d["width"], d["height"])

def t_expand():
    d = upload_image(f"{DIR}/dress-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/expand", {"sourcePath": d["path"], "direction": "all", "percentage": 20}, timeout=600)
    if code != 200:
        record("images/expand", False, f"code={code} {json.dumps(r)[:250]}")
        return
    check_result_image(r, "images/expand")
    log(f"expand: src {d['width']}x{d['height']} -> out {r.get('width')}x{r.get('height')}")

# ============ GROUP D: async job tools ============
def t_garment_swap_single():
    src = upload_image(f"{DIR}/man-0.jpg")
    suit = upload_image(f"{DIR}/suit-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/garment-swap",
                      {"sourcePath": src["path"], "garmentPaths": [suit["path"]],
                       "tasks": [{"sourceIndex": 0, "refImage": 0, "refIndex": 0}], "numResults": 1}, timeout=60)
    if code != 200 or not r.get("ok"):
        record("garment-swap-single", False, f"code={code} {json.dumps(r)[:250]}")
        return
    job = poll_url(f"{BASE}/api/images/garment-swap", {"jobId": r["jobId"]}, timeout=900, interval=4)
    if job.get("__error__"):
        record("garment-swap-single", False, job["__error__"] + " :: " + json.dumps(job.get("__last__", {}))[:200])
        return
    resl = job.get("results") or []
    errs = [a for a in job.get("applied", []) if a.get("status") not in ("ok", "done", "success", "verified")]
    if resl:
        res = resl[0]
        check_result_image(res, "garment-swap-single", src["width"], src["height"], tolerance=0.08)
    else:
        record("garment-swap-single", False, f"no results; status={job.get('status')} applied={json.dumps(job.get('applied'))[:200]} err={job.get('errorAr') or job.get('error')}")

def t_garment_swap_multi():
    src = upload_image(f"{DIR}/two-0.jpg")  # 2 persons
    suit = upload_image(f"{DIR}/suit-0.jpg")
    dress = upload_image(f"{DIR}/dress-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/garment-swap",
                      {"sourcePath": src["path"], "garmentPaths": [suit["path"], dress["path"]],
                       "tasks": [{"sourceIndex": 0, "refImage": 0, "refIndex": 0},
                                 {"sourceIndex": 1, "refImage": 1, "refIndex": 0}], "numResults": 1}, timeout=60)
    if code != 200 or not r.get("ok"):
        record("garment-swap-multi", False, f"code={code} {json.dumps(r)[:250]}")
        return
    job = poll_url(f"{BASE}/api/images/garment-swap", {"jobId": r["jobId"]}, timeout=1200, interval=4)
    if job.get("__error__"):
        record("garment-swap-multi", False, job["__error__"] + " :: " + json.dumps(job.get("__last__", {}))[:200])
        return
    resl = job.get("results") or []
    if resl:
        check_result_image(resl[0], "garment-swap-multi", src["width"], src["height"], tolerance=0.08)
    else:
        record("garment-swap-multi", False, f"no results; status={job.get('status')} applied={json.dumps(job.get('applied'))[:250]} err={job.get('errorAr') or job.get('error')}")

def t_ai_generate():
    code, r = ai_post(f"{BASE}/api/images/ai-generate", {"prompt": "a red apple on a wooden table, studio lighting", "aspectRatio": "1:1"}, timeout=60)
    if code != 200 or not r.get("ok"):
        record("images/ai-generate", False, f"code={code} {json.dumps(r)[:250]}")
        return
    job = poll_url(f"{BASE}/api/images/ai-generate", {"jobId": r["jobId"]}, timeout=600, interval=4)
    if job.get("__error__"):
        record("images/ai-generate", False, job["__error__"])
        return
    res = job.get("result") or {}
    if res.get("url"):
        check_result_image(res, "images/ai-generate")
    else:
        record("images/ai-generate", False, f"no url; {json.dumps(res)[:200]}")

def t_compose_agent():
    """multi-person compose: two sources + instruction — the E2E scenario from worklog."""
    s1 = upload_image(f"{DIR}/man-0.jpg")
    s2 = upload_image(f"{DIR}/woman-0.jpg")
    code, r = ai_post(f"{BASE}/api/images/compose-agent",
                      {"instruction": "اجمع الشخصين في صورة واحدة وهما يقفان جنبًا إلى جنب في حديقة جميلة ويتصافحان",
                       "sourcePaths": [s1["path"], s2["path"]], "size": "auto", "lockFaces": True, "keepHeadwear": True}, timeout=120)
    if code != 200:
        record("compose-agent-multi", False, f"code={code} {json.dumps(r)[:250]}")
        return
    res = poll_task(r.get("taskId"), timeout=600, interval=4)
    if res.get("__error__"):
        record("compose-agent-multi", False, res["__error__"])
        return
    check_result_image(res, "compose-agent-multi")
    log(f"compose-agent: method={res.get('method')} people={res.get('people')} locked={res.get('locked')}")

# ============ GROUP E: tryon ============
def t_tryon_generate():
    src = upload_image(f"{DIR}/man-0.jpg")
    suit = upload_image(f"{DIR}/suit-0.jpg")
    payload = {"sourcePath": src["path"], "garmentPath": suit["path"],
               "settings": {"garmentFidelity": "high", "identityPreservation": "high", "bodyPreservation": "high",
                            "lightingMatch": "auto", "colorMatch": "auto", "textureFidelity": "high",
                            "generationSteps": 30, "guidance": 3, "seed": None,
                            "resolution": "standard", "numResults": 1},
               "hardware": {"preference": "auto", "vramAvailableMB": 0, "cudaAvailable": False,
                            "cpu": "x86", "ramTotalGB": 8, "gpu": "none", "vramTotalMB": 0}}
    r = requests.post(f"{BASE}/api/tryon/generate", json=payload, timeout=120).json()
    tid = r.get("taskId")
    if not tid:
        record("tryon/generate", False, f"no taskId: {json.dumps(r)[:250]}")
        return
    # single-shot status read (result consumed on read) — poll until near-done but read once
    t0 = time.time()
    final = None
    while time.time() - t0 < 600:
        d = requests.get(f"{BASE}/api/tryon/status", params={"id": tid}, timeout=60).json()
        if d.get("done"):
            final = d
            break
        time.sleep(5)
    if not final:
        record("tryon/generate", False, "timeout 600s waiting done")
        return
    res = final.get("result") or {}
    if res.get("success") and res.get("results"):
        check_result_image(res["results"][0], "tryon/generate", src["width"], src["height"], tolerance=0.08)
    else:
        record("tryon/generate", False, f"success={res.get('success')} err={res.get('errorMessage')} key={res.get('errorKey')}")

def t_tryon_voice_agent():
    d = upload_image(f"{DIR}/man-0.jpg")
    code, r = ai_post(f"{BASE}/api/tryon/voice-agent",
                      {"sourcePath": d["path"], "request": "اجعل له بدلة زرقاء رسمية", "inputMode": "text"}, timeout=600)
    if code != 200:
        record("tryon/voice-agent", False, f"code={code} {json.dumps(r)[:250]}")
        return
    check_result_image(r, "tryon/voice-agent", d["width"], d["height"])

# ============ GROUP F: video ============
def make_test_video():
    """4s video from woman-0.jpg (real face, centered) — simple pan-free scale to keep face intact."""
    out = f"{DIR}/test-video.mp4"
    subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", f"{DIR}/woman-0.jpg",
                    "-vf", "scale=720:720:force_original_aspect_ratio=increase,crop=720:720,fps=30",
                    "-t", "4", "-pix_fmt", "yuv420p", "-c:v", "libx264", out],
                   capture_output=True, timeout=120)
    return out if os.path.exists(out) else None

def t_video_frame_detect():
    vid = make_test_video()
    if not vid:
        record("video/frame-detect", False, "ffmpeg test video failed")
        return
    raw = open(vid, "rb").read()
    # نفس تدفق الواجهة: الرفع أصلًا مهمة (face-swap?mode=upload) ثم videoPath لـ frame-detect
    r = requests.post(f"{BASE}/api/video/face-swap", params={"mode": "upload", "filename": "selftest-detect.mp4", "size": len(raw)},
                      data=raw, headers={"Content-Type": "application/octet-stream"}, timeout=180).json()
    up = poll_task(r.get("taskId"), timeout=180, interval=3)
    vp = (up.get("videoPath") or up.get("path")) if isinstance(up, dict) else None
    if not vp:
        record("video/frame-detect", False, f"upload task failed: {json.dumps(up)[:200]}")
        return
    r2 = requests.post(f"{BASE}/api/video/frame-detect", json={"videoPath": vp}, timeout=180).json()
    ok = r2.get("ok") and r2.get("posterUrl") and len(r2.get("faces", [])) >= 1
    record("video/frame-detect", bool(ok), f"faces={len(r2.get('faces', []))} persons={len(r2.get('persons', []))} poster={r2.get('posterUrl')}")

def t_video_face_swap():
    vid = make_test_video()
    raw = open(vid, "rb").read()
    r = requests.post(f"{BASE}/api/video/face-swap", params={"mode": "upload", "filename": "selftest-swap.mp4", "size": len(raw)},
                      data=raw, headers={"Content-Type": "application/octet-stream"}, timeout=180).json()
    # upload itself is a task — poll for videoPath
    up = poll_task(r.get("taskId"), timeout=180, interval=3)
    vid_path = up.get("videoPath") or up.get("path") if isinstance(up, dict) else None
    if not vid_path:
        record("video/face-swap", False, f"upload task failed: {json.dumps(up)[:200]}")
        return
    ref = upload_image(f"{DIR}/man-0.jpg")
    code, r2 = ai_post(f"{BASE}/api/video/face-swap",
                       {"videoPath": vid_path, "refPath": ref["path"], "mappings": [{"videoIndex": 0, "refIndex": 0}], "mode": "face", "maxFrames": 120}, timeout=120)
    if code != 200:
        record("video/face-swap", False, f"start code={code} {json.dumps(r2)[:250]}")
        return
    res = poll_task(r2.get("taskId"), timeout=900, interval=5)
    if res.get("__error__"):
        record("video/face-swap", False, res["__error__"] + " " + json.dumps(res)[:200])
        return
    p = res.get("url") or res.get("path") or res.get("videoPath")
    fp = find_result_file(p)
    if fp:
        probe = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", fp],
                               capture_output=True, text=True)
        meta = json.loads(probe.stdout)["streams"][0]
        record("video/face-swap", True, f"video {meta['width']}x{meta['height']} {meta.get('nb_frames', '?')} frames")
    else:
        record("video/face-swap", False, f"result file missing {p}")

def t_video_ffmpeg_tools():
    vid = make_test_video()
    raw = open(vid, "rb").read()
    # trim
    r = requests.post(f"{BASE}/api/video/trim", params={"filename": "trim.mp4", "size": len(raw), "mode": "remove", "startTime": "1", "endTime": "2"},
                      data=raw, headers={"Content-Type": "application/octet-stream"}, timeout=120).json()
    res = poll_task(r.get("taskId"), timeout=180)
    if res.get("__error__"):
        record("video/trim", False, res["__error__"])
    else:
        p = res.get("url") or res.get("path")
        fp = find_result_file(p)
        ok = fp and os.path.getsize(fp) > 10000
        record("video/trim", ok, f"{os.path.getsize(fp) if fp else 0} bytes")
    # enhance
    r = requests.post(f"{BASE}/api/video/enhance", params={"filename": "enh.mp4", "size": len(raw), "quality": "hd"},
                      data=raw, headers={"Content-Type": "application/octet-stream"}, timeout=120).json()
    res = poll_task(r.get("taskId"), timeout=300)
    if res.get("__error__"):
        record("video/enhance", False, res["__error__"])
    else:
        p = res.get("url") or res.get("path")
        fp = find_result_file(p)
        ok = fp and os.path.getsize(fp) > 10000
        record("video/enhance", ok, f"{os.path.getsize(fp) if fp else 0} bytes")
    # preview
    r = requests.post(f"{BASE}/api/video/preview", params={"filename": "prev.mp4", "size": len(raw), "maxDuration": 3},
                      data=raw, headers={"Content-Type": "application/octet-stream"}, timeout=120).json()
    res = poll_task(r.get("taskId"), timeout=180)
    if res.get("__error__"):
        record("video/preview", False, res["__error__"])
    else:
        p = res.get("url") or res.get("previewUrl") or res.get("path")
        fp = find_result_file(p)
        ok = bool(fp)
        record("video/preview", ok, f"{os.path.getsize(fp) if fp else 0} bytes url={p}")
    # convert
    r = requests.post(f"{BASE}/api/video/convert", params={"filename": "conv.mp4", "size": len(raw), "targetFormat": "webm", "quality": "medium"},
                      data=raw, headers={"Content-Type": "application/octet-stream"}, timeout=120).json()
    res = poll_task(r.get("taskId"), timeout=300)
    if res.get("__error__"):
        record("video/convert", False, res["__error__"])
    else:
        p = res.get("url") or res.get("path")
        fp = find_result_file(p)
        ok = fp and os.path.getsize(fp) > 10000
        record("video/convert", ok, f"{os.path.getsize(fp) if fp else 0} bytes")

def t_video_ai_generate():
    code, r = ai_post(f"{BASE}/api/video/ai-generate",
                      {"prompt": "a red apple rotating slowly on a wooden table", "durationSec": 5, "resolution": "480p", "format": "mp4"}, timeout=120)
    if code != 200 or not r.get("ok"):
        record("video/ai-generate", False, f"code={code} {json.dumps(r)[:250]}")
        return
    job = poll_url(f"{BASE}/api/video/ai-generate", {"jobId": r["jobId"]}, timeout=900, interval=6)
    if job.get("__error__"):
        record("video/ai-generate", False, job["__error__"])
        return
    res = job.get("result") or {}
    if res.get("url"):
        p = find_result_file(res["url"])
        ok = False; note = ""
        if p:
            probe = subprocess.run(["ffprobe","-v","quiet","-print_format","json","-show_format","-show_streams",p], capture_output=True, text=True)
            try:
                meta = json.loads(probe.stdout)
                dur = float(meta["format"].get("duration", 0))
                ok = os.path.getsize(p) > 2000 and dur >= 2
                note = f"{os.path.getsize(p)} bytes dur={dur:.1f}s codec={(meta.get("streams") or [{}])[0].get("codec_name")}"
            except Exception:
                note = "ffprobe failed"
        record("video/ai-generate", ok, note)
    else:
        record("video/ai-generate", False, f"no url; {json.dumps(res)[:200]}")

def t_video_compose():
    s1 = upload_image(f"{DIR}/man-0.jpg")
    s2 = upload_image(f"{DIR}/woman-0.jpg")
    code, r = ai_post(f"{BASE}/api/video/compose-video",
                      {"instruction": "الشخصان يتصافحان في حديقة مشمسة", "imagePaths": [s1["path"], s2["path"]],
                       "quality": "speed", "durationSec": 5, "fps": 24, "format": "mp4", "lockFaces": False}, timeout=120)
    if code != 200:
        record("video/compose-video", False, f"code={code} {json.dumps(r)[:250]}")
        return
    res = poll_task(r.get("taskId"), timeout=900, interval=6)
    if res.get("__error__"):
        record("video/compose-video", False, res["__error__"])
        return
    p = res.get("url") or res.get("path")
    if p:
        fp = find_result_file(p)
        ok = fp and os.path.getsize(fp) > 20000
        record("video/compose-video", ok, f"{os.path.getsize(fp) if fp else 0} bytes method={res.get('method')}")
    else:
        record("video/compose-video", False, f"no url {json.dumps(res)[:200]}")

# ============ GROUP G: voice & text ============
def t_tts():
    r = requests.post(f"{BASE}/api/voice/tts", json={"text": "مرحبا، هذا اختبار صوتي للنظام", "voice": "tongtong", "speed": 1}, timeout=180)
    ok = r.status_code == 200 and "audio" in r.headers.get("Content-Type", "")
    if ok:
        fp = f"{DIR}/tts-out.wav"
        with open(fp, "wb") as f:
            f.write(r.content)
        ok = os.path.getsize(fp) > 20000
        record("voice/tts", ok, f"{os.path.getsize(fp)} bytes")
    else:
        record("voice/tts", False, f"code={r.status_code} {r.text[:150]}")

def t_asr():
    fp = f"{DIR}/tts-out.wav"
    if not os.path.exists(fp):
        record("voice/asr", False, "no tts output available")
        return
    b64 = base64.b64encode(open(fp, "rb").read()).decode()
    r = requests.post(f"{BASE}/api/voice/asr", json={"audioBase64": f"data:audio/wav;base64,{b64}", "mime": "audio/wav"}, timeout=180)
    d = r.json()
    txt = d.get("text", "")
    ok = r.status_code == 200 and len(txt) > 3
    record("voice/asr", ok, f"code={r.status_code} text={txt[:80]}")

def t_chat():
    r = requests.post(f"{BASE}/api/chat", json={"messages": [{"role": "user", "content": "قل مرحبا بكلمة واحدة فقط"}]}, timeout=180)
    d = r.json()
    ok = r.status_code == 200 and bool(d.get("response"))
    record("api/chat", ok, f"code={r.status_code} model={d.get('model')} response={str(d.get('response'))[:60]}")

def t_prompt_enhance():
    r = requests.post(f"{BASE}/api/prompt/enhance", json={"prompt": "رجل في الحديقة", "target": "image"}, timeout=180)
    d = r.json()
    ok = r.status_code == 200 and bool(d.get("enhanced"))
    record("prompt/enhance", ok, f"code={r.status_code} provider={d.get('provider')}")

def t_agents_chat():
    r = requests.post(f"{BASE}/api/agents/chat", json={"message": "ما هي أدوات الصور المتاحة؟ أجب بكلمة واحدة"}, timeout=180)
    d = r.json()
    ok = r.status_code == 200 and bool(d.get("reply"))
    record("agents/chat", ok, f"code={r.status_code} provider={d.get('provider')} reply={str(d.get('reply'))[:60]}")

# ============ MAIN ============
ALL = [
    ("A-sharp", [t_rotate, t_flip, t_crop, t_color_adjust, t_watermark, t_filters, t_sharpen, t_blur, t_export, t_convert, t_upscale]),
    ("B-mini",  [t_face_detect, t_face_swap_single, t_face_swap_multi, t_head_transplant, t_remove_object_mask, t_remove_object_ai, t_proxy_swap]),
    ("C-ai",    [t_agent_edit, t_enhance, t_restore, t_colorize, t_face_retouch, t_style_transform, t_remove_background, t_change_background, t_age_transform, t_expand]),
    ("D-jobs",  [t_garment_swap_single, t_garment_swap_multi, t_ai_generate, t_compose_agent]),
    ("E-tryon", [t_tryon_generate, t_tryon_voice_agent]),
    ("F-video", [t_video_frame_detect, t_video_face_swap, t_video_ffmpeg_tools, t_video_ai_generate, t_video_compose]),
    ("G-text",  [t_tts, t_asr, t_chat, t_prompt_enhance, t_agents_chat]),
]

if __name__ == "__main__":
    groups = sys.argv[1:] if len(sys.argv) > 1 else [g for g, _ in ALL]
    for gname, fns in ALL:
        if gname not in groups:
            continue
        log(f"########## GROUP {gname} ##########")
        for fn in fns:
            run_test(fn.__name__.replace("t_", "", 1), fn)
            time.sleep(1)
    with open(f"{DIR}/results.json", "w") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1)
    npass = sum(1 for r in RESULTS if r["ok"])
    log(f"DONE: {npass}/{len(RESULTS)} passed")
    print(f"DONE: {npass}/{len(RESULTS)} passed — {DIR}/results.json")
    for r in RESULTS:
        print(f"  {'✓' if r['ok'] else '✗'} {r['name']}: {r['detail'][:120]}")
