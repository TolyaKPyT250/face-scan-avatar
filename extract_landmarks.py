# -*- coding: utf-8 -*-
"""Сохраняет по каждому кадру (2 к/с): 478 3D-ландмарков, 4x4 матрицу позы, 52 blendshape-коэффициента.

Кадры берутся из <FACE_DATA_DIR>/frames_2fps, результат — <FACE_DATA_DIR>/landmarks_2fps.npz.
Модель MediaPipe лежит в <ROOT>/models/face_landmarker.task (если нет — старый путь во временной папке).
"""
import os, json, glob
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
FRAMES = os.path.join(DATA_DIR, "frames_2fps")
MODEL = os.path.join(ROOT, "models", "face_landmarker.task")
if not os.path.exists(MODEL):
    MODEL = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
OUT = os.path.join(DATA_DIR, "landmarks_2fps.npz")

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

files = sorted(glob.glob(os.path.join(FRAMES, "*.jpg")))
N = len(files)
if N == 0:
    print("ERROR: no frames in", FRAMES)
    raise SystemExit(2)
lm_all = np.full((N, 478, 3), np.nan, np.float32)
mat_all = np.full((N, 4, 4), np.nan, np.float32)
bs_all = np.full((N, 52), np.nan, np.float32)
bs_names = None
ok_all = np.zeros(N, bool)
img_wh = np.zeros((N, 2), np.int32)

for i, fp in enumerate(files):
    img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    img_wh[i] = (w, h)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if res.face_landmarks:
        l = res.face_landmarks[0]
        lm_all[i] = np.array([[p.x, p.y, p.z] for p in l], np.float32)
        if res.facial_transformation_matrixes:
            mat_all[i] = np.array(res.facial_transformation_matrixes[0], np.float32)
        if res.face_blendshapes:
            if bs_names is None:
                bs_names = [b.category_name for b in res.face_blendshapes[0]]
            bs_all[i] = [b.score for b in res.face_blendshapes[0]]
        ok_all[i] = True
    if (i + 1) % 20 == 0 or i == N - 1:
        print("landmarks: %d/%d (detected %d)" % (i + 1, N, int(ok_all.sum())))

detector.close()
if int(ok_all.sum()) < 3:
    print("ERROR: face not detected on enough frames (%d of %d)" % (int(ok_all.sum()), N))
    raise SystemExit(3)
np.savez_compressed(
    OUT,
    files=np.array([os.path.basename(f) for f in files]),
    lm=lm_all, mat=mat_all, bs=bs_all,
    bs_names=np.array(bs_names or []),
    ok=ok_all, wh=img_wh,
)
print("saved", OUT, "detected", int(ok_all.sum()), "/", N, "bs:", len(bs_names or []))
