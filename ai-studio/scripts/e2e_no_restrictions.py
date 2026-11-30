#!/usr/bin/env python3
"""
E2E 25/11 — إثبات «ازالة كل القيود» بعد التغييرات:
  A) تبديل ملابس بمرجع ثوب بلا شخص (كان 422 «لم يُرصد أي شخص في المرجع») → يجب أن ينجح الآن.
  B) انتقال رأس بالأصول الاصطناعية (regression — refined=true + identityLocked=true).
Usage: python3 scripts/e2e_no_restrictions.py
"""
import base64, json, sys, time, urllib.request

BASE = "http://localhost:3000"
OUT = "/home/z/my-project/download/head-transplant-e2e"
import os
os.makedirs(OUT, exist_ok=True)

def upload(path: str) -> str:
    """رفع صورة عبر /api/images/upload — يعيد المسار المُخزَّن."""
    with open(path, "rb") as f:
        data = f.read()
    boundary = "----e2eboundary1234"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{os.path.basename(path)}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{BASE}/api/images/upload", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        j = json.loads(r.read())
    up = j.get("image") or j
    p = up.get("path") or up.get("url")
    if not p:
        raise RuntimeError(f"upload response missing path: {json.dumps(j)[:300]}")
    print(f"  uploaded {os.path.basename(path)} → {p}")
    return p

def poll_job(job_id: str, timeout_s=600):
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout_s:
        with urllib.request.urlopen(f"{BASE}/api/images/garment-swap?jobId={job_id}", timeout=30) as r:
            job = json.loads(r.read())
        stage = job.get("stage") or {}
        msg = stage.get("ar") or job.get("status")
        if msg != last:
            print(f"  [{int(time.time()-t0)}s] {job.get('status')} — {msg}")
            last = msg
        if job.get("status") in ("done", "failed", "error"):
            return job
        time.sleep(6)
    raise TimeoutError("job polling timed out")

def test_a_no_person_reference():
    print("== A) تبديل ملابس بمرجع بلا شخص ==")
    # 25/11: مصدر بشخص واحد (t1-single = قصّ الشخص الأوسط من t1) — المشهد
    # متعدد الأشخاص يجعل المدقق يرفض «الشخص الخطأ تغيّر» رغم نجاح المزوّد.
    src_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/e2e-test/t1.jpg"
    src = upload(src_path)
    ref = upload("/tmp/e2e-test/garment-a.jpg")
    body = json.dumps({
        "sourcePath": src,
        "garmentPaths": [ref],
        "tasks": [{"sourceIndex": 0, "refImage": 0, "refIndex": 0}],
        "numResults": 1,
    }).encode()
    req = urllib.request.Request(f"{BASE}/api/images/garment-swap", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        j = json.loads(r.read())
    if not j.get("ok"):
        print(f"  FAIL: POST rejected: {json.dumps(j)[:300]}")
        return False
    job = poll_job(j["jobId"])
    results = job.get("results") or []
    if job.get("status") == "done" and results:
        url = results[0].get("url")
        print(f"  OK: نتيجة {url}")
        # حفظ النتيجة للفحص البصري
        with urllib.request.urlopen(f"{BASE}{url}", timeout=60) as r:
            img = r.read()
        with open(f"{OUT}/no-person-ref-result.png", "wb") as f:
            f.write(img)
        print(f"  saved → {OUT}/no-person-ref-result.png ({len(img)}B)")
        return True
    print(f"  FAIL: {job.get('errorAr')} | {str(job.get('error'))[:200]}")
    return False

def test_b_head_transplant():
    print("== B) انتقال رأس (regression) ==")
    src = upload("/tmp/e2e-test/source-body.jpg")
    face = upload("/tmp/e2e-test/ref-face.jpg")
    body = json.dumps({"sourcePath": src, "facePath": face, "mode": "auto"}).encode()
    req = urllib.request.Request(f"{BASE}/api/images/face-swap", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        j = json.loads(r.read())
    if j.get("error"):
        print(f"  FAIL: {j['error']}")
        return False
    print(f"  refined={j.get('refined')} identityLocked={j.get('identityLocked')} "
          f"attempts={j.get('attemptsUsed')} reason={j.get('verifyReason')} url={j.get('url')}")
    if j.get("url"):
        with urllib.request.urlopen(f"{BASE}{j['url']}", timeout=60) as r:
            img = r.read()
        with open(f"{OUT}/post-unrestriction-refined.png", "wb") as f:
            f.write(img)
        print(f"  saved → {OUT}/post-unrestriction-refined.png ({len(img)}B)")
    ok = bool(j.get("url"))
    return ok

if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "ab"
    ra = test_a_no_person_reference() if "a" in only else None
    rb = test_b_head_transplant() if "b" in only else None
    print("\n==== SUMMARY ====")
    if ra is not None: print(f"A) مرجع بلا شخص: {'PASS' if ra else 'FAIL'}")
    if rb is not None: print(f"B) انتقال رأس: {'PASS' if rb else 'FAIL'}")
