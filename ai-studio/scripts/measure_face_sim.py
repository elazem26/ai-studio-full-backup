#!/usr/bin/env python3
"""قياس تشابه الوجه عدديًا بين المرجع وصور المحاولات — لحسم خلاف SWAPGUARD."""
import numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l", providers=("CPUExecutionProvider",))
app.prepare(ctx_id=0, det_size=(640, 640))

def get_emb(path: str) -> np.ndarray:
    import cv2
    img = cv2.imread(path)
    faces = app.get(img)
    if not faces:
        raise RuntimeError(f"no face in {path}")
    f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    return np.asarray(f.normed_embedding, dtype=np.float32).flatten()

ref = get_emb("/tmp/e2e-test/ref-face.jpg")
for p in ["/tmp/htr-attempt-1.png", "/tmp/htr-attempt-2.png"]:
    try:
        e = get_emb(p)
        sim = float(np.dot(e, ref))
        print(f"{p}: similarity to ref = {sim:.3f}")
    except Exception as ex:
        print(f"{p}: ERROR {ex}")
