# -*- coding: utf-8 -*-
"""Анализ записи Face Rig Live: сырые blendshape-веса с камеры (левая половина кадра)
против того, что рисует модель (правая половина)."""
import os, sys, json
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_085607.mp4")
OUT = os.path.join(ROOT, "train_out")
os.makedirs(OUT, exist_ok=True)

opts = vision.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
    min_face_detection_confidence=0.3,
    min_face_presence_confidence=0.3,
)
det = vision.FaceLandmarker.create_from_options(opts)

cap = cv2.VideoCapture(VIDEO)
nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("video frames:", nfr, "size:", cap.get(3), cap.get(4))
step = 2
scores = []
names = None
idxs = []
frames_store = {}
keep = {n: [] for n in ["mouthPucker", "mouthFunnel", "mouthClose", "jawOpen",
                        "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight",
                        "eyeWideLeft", "eyeWideRight", "mouthSmileLeft", "mouthSmileRight",
                        "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
                        "mouthRollLower", "mouthRollUpper", "mouthStretchLeft", "mouthStretchRight"]}
fi = 0
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        cam = frame[:, :640]
        rgb = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        row = {}
        if res.face_blendshapes:
            for b in res.face_blendshapes[0]:
                row[b.category_name] = float(b.score)
        for n in keep:
            keep[n].append(row.get(n, np.nan))
        idxs.append(i)
        if res.face_blendshapes and (row.get("mouthPucker", 0) + row.get("mouthFunnel", 0)) > 0.5:
            frames_store[i] = frame.copy()
    i += 1
cap.release()
np.savez(os.path.join(OUT, "live_bs.npz"), idx=np.array(idxs), **{k: np.array(v) for k, v in keep.items()})

for n in keep:
    a = np.array(keep[n]); a = a[np.isfinite(a)]
    if a.size:
        print("%-18s mean=%.3f p50=%.3f p90=%.3f p99=%.3f max=%.3f" % (n, a.mean(), np.percentile(a, 50), np.percentile(a, 90), np.percentile(a, 99), a.max()))
pucker = np.array(keep["mouthPucker"]) + np.array(keep["mouthFunnel"])
order = np.argsort(-np.nan_to_num(pucker))[:10]
print("top pucker frames:", [(idxs[k], round(float(pucker[k]), 3)) for k in order])

# монтаж: 3 лучших момента «трубочки»
sel = sorted(set(int(idxs[k]) for k in order[:3]))
if sel:
    tiles = []
    for fnum in sel:
        cap2 = cv2.VideoCapture(VIDEO)
        cap2.set(cv2.CAP_PROP_POS_FRAMES, fnum)
        ok, fr = cap2.read()
        cap2.release()
        tiles.append(cv2.resize(fr, (840, 270)))
    cv2.imwrite(os.path.join(OUT, "live_pucker_montage.jpg"), np.vstack(tiles))
    print("montage saved, frames:", sel)
