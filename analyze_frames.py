# -*- coding: utf-8 -*-
"""Анализ извлечённых кадров: детекция лица, ракурс, резкость, presence."""
import os, json, math, glob
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.abspath(__file__))
FRAMES = os.path.join(ROOT, "frames_2fps")
# MediaPipe на Windows не открывает путь с кириллицей — используем ASCII-копию в TEMP
MODEL = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
OUT = os.path.join(ROOT, "analysis.json")

opts = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    min_face_detection_confidence=0.3,
    min_face_presence_confidence=0.3,
)
detector = vision.FaceLandmarker.create_from_options(opts)


def rot_angles(m):
    """yaw/pitch/roll из 4x4 матрицы трансформации MediaPipe (OpenGL-подобная)."""
    m = np.array(m)
    r = m[:3, :3]
    pitch = math.degrees(math.atan2(-r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(r[2, 0], math.hypot(r[2, 1], r[2, 2])))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return round(yaw, 1), round(pitch, 1), round(roll, 1)


rows = []
files = sorted(glob.glob(os.path.join(FRAMES, "*.jpg")))
for fp in files:
    img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        rows.append({"file": os.path.basename(fp), "ok": False})
        continue
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = detector.detect(mp_img)
    name = os.path.basename(fp)
    row = {"file": name, "ok": False}
    if res.face_landmarks:
        lm = res.face_landmarks[0]
        xs = np.array([p.x for p in lm]) * w
        ys = np.array([p.y for p in lm]) * h
        bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        # резкость области лица
        x0, x1 = int(max(0, xs.min())), int(min(w, xs.max()))
        y0, y1 = int(max(0, ys.min())), int(min(h, ys.max()))
        crop = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        m = res.facial_transformation_matrixes[0]
        yaw, pitch, roll = rot_angles(m)
        bl = {b.category_name: round(float(b.score), 3) for b in res.face_blendshapes[0]}
        row.update({
            "ok": True,
            "cx": round(float(cx), 1), "cy": round(float(cy), 1),
            "bw": round(float(bw), 1), "bh": round(float(bh), 1),
            "face_frac": round(float(max(bw / w, bh / h)), 3),
            "sharp": round(sharp, 1),
            "yaw": yaw, "pitch": pitch, "roll": roll,
            "jawOpen": bl.get("jawOpen", 0), "blinkL": bl.get("eyeBlinkLeft", 0),
            "blinkR": bl.get("eyeBlinkRight", 0),
            "blendshapes": bl,
        })
    rows.append(row)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)

ok = [r for r in rows if r["ok"]]
print("frames:", len(rows), "detected:", len(ok))
print("yaw range:", min(r["yaw"] for r in ok), max(r["yaw"] for r in ok))
print("pitch range:", min(r["pitch"] for r in ok), max(r["pitch"] for r in ok))
print("roll range:", min(r["roll"] for r in ok), max(r["roll"] for r in ok))
print("face_frac range:", min(r["face_frac"] for r in ok), max(r["face_frac"] for r in ok))
detector.close()
