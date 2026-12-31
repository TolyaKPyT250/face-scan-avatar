# -*- coding: utf-8 -*-
"""Сохраняет по каждому кадру (2 к/с) видео 5307957069591130411.mp4: 478 3D-ландмарков, 4x4 матрицу позы, 52 blendshape-коэффициента."""
import os, glob
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.abspath(__file__))
FRAMES = os.path.join(ROOT, "frames_2fps_vid2")
MODEL = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
OUT = os.path.join(ROOT, "landmarks_vid2.npz")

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

detector.close()
np.savez_compressed(
    OUT,
    files=np.array([os.path.basename(f) for f in files]),
    lm=lm_all, mat=mat_all, bs=bs_all,
    bs_names=np.array(bs_names or []),
    ok=ok_all, wh=img_wh,
)
print("saved", OUT, "detected", int(ok_all.sum()), "/", N, "bs:", len(bs_names or []))