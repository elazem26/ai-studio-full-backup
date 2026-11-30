#!/usr/bin/env python3
"""test-async-tasks.py — تحقق حقيقي من وضع المهام الخلفية (إصلاح 502).
1) رفع صورتين → POST /api/images/face-swap مع async:true → يجب أن يعيد taskId فورًا → استقصاء → done بصورة.
2) POST /api/images/enhance مع async:true → taskId → استقصاء → done بصورة.
3) التأكد أن المسار المتزامن (بلا async) ما زال يعمل كما هو (enhance سريع فقط للتحقق من الشكل).
"""
import json, sys, time
import requests

BASE = "http://localhost:3000"
SRC = "/tmp/selftest/man-0.jpg"
FACE = "/tmp/selftest/woman-0.jpg"


def upload(path, name):
    with open(path, "rb") as f:
        r = requests.post(f"{BASE}/api/images/upload",
                          files={"file": (name, f, "image/jpeg")}, timeout=120)
    d = r.json()
    assert d.get("path"), f"upload failed: {d}"
    return d["path"]


def poll(task_id, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(3)
        try:
            d = requests.get(f"{BASE}/api/task/status", params={"id": task_id}, timeout=20).json()
        except Exception:
            continue
        st = d.get("status")
        if st == "done":
            return d.get("result") or {}
        if st == "error":
            return {"__error__": d.get("error") or "task error"}
    return {"__error__": f"timeout {timeout}s"}


def main():
    ok_all = True
    src = upload(SRC, "async-src.jpg")
    face = upload(FACE, "async-face.jpg")

    # ---- 1) face-swap async (mode swap) ----
    t0 = time.time()
    r = requests.post(f"{BASE}/api/images/face-swap", json={
        "sourcePath": src, "facePath": face, "async": True, "keepHeadwear": True,
    }, timeout=30)
    lat = time.time() - t0
    d = r.json()
    got_task_fast = bool(r.status_code == 200 and d.get("taskId") and lat < 15)
    print(f"[face-swap async] code={r.status_code} taskId={'yes' if d.get('taskId') else 'no'} latency={lat:.1f}s -> {'OK' if got_task_fast else 'FAIL'}")
    ok_all &= got_task_fast
    res = poll(d["taskId"], 600)
    good = bool(res.get("path") or res.get("url"))
    print(f"[face-swap async] result: {'OK ' + str(res.get('width')) + 'x' + str(res.get('height')) if good else 'FAIL ' + json.dumps(res)[:160]}")
    ok_all &= bool(good)

    # ---- 2) enhance async (hd) ----
    t0 = time.time()
    r = requests.post(f"{BASE}/api/images/enhance", json={
        "sourcePath": src, "quality": "hd", "keepHeadwear": True, "async": True,
    }, timeout=30)
    lat = time.time() - t0
    d = r.json()
    got_task_fast = bool(r.status_code == 200 and d.get("taskId") and lat < 15)
    print(f"[enhance async]  code={r.status_code} taskId={'yes' if d.get('taskId') else 'no'} latency={lat:.1f}s -> {'OK' if got_task_fast else 'FAIL'}")
    ok_all &= got_task_fast
    res = poll(d["taskId"], 900)
    good = bool(res.get("path") or res.get("url"))
    print(f"[enhance async]  result: {'OK ' + str(res.get('width')) + 'x' + str(res.get('height')) + ' q=' + str(res.get('qualityLabel')) if good else 'FAIL ' + json.dumps(res)[:160]}")
    ok_all &= bool(good)

    # ---- 3) sync regression: بلا async يبقى الرد مباشرًا (نتيجة نهائية أو خطأ واضح، بلا taskId) ----
    r = requests.post(f"{BASE}/api/images/enhance", json={
        "sourcePath": src, "quality": "hd", "keepHeadwear": True,
    }, timeout=600)
    d = r.json()
    sync_ok = bool(r.status_code == 200 and not d.get("taskId") and (d.get("path") or d.get("url")))
    print(f"[enhance sync]   code={r.status_code} taskId={'yes(BAD)' if d.get('taskId') else 'no(OK)'} -> {'OK' if sync_ok else 'FAIL ' + json.dumps(d)[:160]}")
    ok_all &= sync_ok

    print("ALL-OK" if ok_all else "SOME-FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
