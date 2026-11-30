#!/usr/bin/env python3
"""اختبار: تعليمات المستخدم تصل بلا إعادة صياغة (WR أُزيل) + مسار aiEditFrameLocked."""
import json, time, urllib.request, io, uuid

BASE = "http://localhost:3000"

def upload_pil(img) -> str:
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
    data = buf.getvalue()
    boundary = "----b" + uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"t.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{BASE}/api/images/upload", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        j = json.loads(r.read())
    return (j.get("image") or j).get("path")

def agent_edit(source_path, instruction, timeout_s=240):
    body = json.dumps({"sourcePath": source_path, "instruction": instruction}).encode()
    req = urllib.request.Request(f"{BASE}/api/images/agent-edit", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        j = json.loads(r.read())
    tid = j["taskId"]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        with urllib.request.urlopen(f"{BASE}/api/task/status?id={tid}", timeout=30) as r:
            st = json.loads(r.read())
        if st.get("status") in ("done", "error"):
            return st
        time.sleep(4)
    return {"status": "timeout"}

if __name__ == "__main__":
    from PIL import Image
    img = Image.open("/tmp/e2e-test/t1.jpg")
    p = upload_pil(img)
    print("uploaded:", p)
    # تعليمات تحتوي كلمات كانت تُستبدل سابقًا (woman/face/وجه) — يجب أن تصل كما هي
    st = agent_edit(p, "اجعل ملابس المرأة الحمراء أكثر إشراقًا، وحافظ على وجه المرأة كما هو")
    print("agent-edit:", st.get("status"),
          "| instruction kept:", st.get("result", {}).get("instruction", "")[:60],
          "| error:", st.get("error", "")[:80])
    ok = st.get("status") == "done" and "المرأة" in st.get("result", {}).get("instruction", "")
    print("PASS" if ok else "FAIL")
