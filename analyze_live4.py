# -*- coding: utf-8 -*-
"""Анализ новой записи лайва (092146): улыбка, грусть, широко открытый рот."""
import os
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_092146.mp4")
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
nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("video frames:", nfr, "size:", cap.get(3), cap.get(4))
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
        if row is None:
            row = [np.nan] * (len(bs_names) if bs_names else 52)
        all_rows.append(row)
        idxs.append(i)
    i += 1
cap.release()
all_rows = np.array(all_rows, np.float32)
np.savez(os.path.join(OUT, "live_bs4.npz"), idx=np.array(idxs), bs=all_rows,
         bs_names=np.array(bs_names if bs_names else []))
print("saved, frames sampled:", len(idxs))

names = [str(x) for x in bs_names]
def col(n):
    return all_rows[:, names.index(n)]
def top(score, k=6):
    sc = np.nan_to_num(score); o = np.argsort(-sc)[:k]
    return [(int(idxs[i]), round(float(sc[i]), 3)) for i in o]

print("smile top:", top(col("mouthSmileLeft") + col("mouthSmileRight")))
print("frown top:", top(col("mouthFrownLeft") + col("mouthFrownRight")))
print("sad top:", top(col("mouthFrownLeft") + col("mouthFrownRight") + 0.5 * col("browInnerUp")))
print("jawOpen top:", top(col("jawOpen")))
print("mouthFunnel top:", top(col("mouthFunnel")))
print("pucker top:", top(col("mouthPucker")))
for n in ["jawOpen", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
          "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "mouthLowerDownLeft",
          "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "eyeSquintLeft", "eyeSquintRight",
          "eyeBlinkLeft", "eyeBlinkRight"]:
    a = col(n); a = a[np.isfinite(a)]
    print("%-20s mean=%.3f p50=%.3f p90=%.3f p99=%.3f max=%.3f" % (
        n, a.mean(), np.percentile(a, 50), np.percentile(a, 90), np.percentile(a, 99), a.max()))
