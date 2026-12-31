# -*- coding: utf-8 -*-
"""Анализ последней записи лайва (брови, рот, улыбка/грусть)."""
import os
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_090828.mp4")
OUT = os.path.join(ROOT, "train_out")

opts = vision.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=False,
    min_face_detection_confidence=0.3,
    min_face_presence_confidence=0.3,
)
det = vision.FaceLandmarker.create_from_options(opts)

cap = cv2.VideoCapture(VIDEO)
step = 2
all_rows = []
idxs = []
bs_names = None
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        cam = frame[:, :640]
        rgb = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        row = None
        if res.face_blendshapes:
            bs = res.face_blendshapes[0]
            if bs_names is None:
                bs_names = [b.category_name for b in bs]
            row = [float(b.score) for b in bs]
        if row is not None:
            all_rows.append(row)
        else:
            all_rows.append([np.nan] * (len(bs_names) if bs_names else 52))
        idxs.append(i)
    i += 1
cap.release()
all_rows = np.array(all_rows, np.float32)
np.savez(os.path.join(OUT, "live_bs3.npz"), idx=np.array(idxs), bs=all_rows,
         bs_names=np.array(bs_names if bs_names else []))
print("saved, frames sampled:", len(idxs), "names:", len(bs_names) if bs_names else None)
