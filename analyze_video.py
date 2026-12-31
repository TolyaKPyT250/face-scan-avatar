# -*- coding: utf-8 -*-
"""Оффлайн-разбор любой записи лайва: MediaPipe по камере -> npz с весами."""
import os, sys
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = r"C:\Users\E393~1\AppData\Local\Temp\gigatool\face_landmarker.task"
OUT = os.path.join(ROOT, "train_out")
video = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "recordings", "face_live_20261231_093845.mp4")
name = os.path.splitext(os.path.basename(video))[0]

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

cap = cv2.VideoCapture(video)
nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("video:", video, "frames:", nfr)
step = 2
rows = []; idxs = []; bs_names = None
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
        rows.append(row); idxs.append(i)
    i += 1
cap.release()
arr = np.array(rows, np.float32)
np.savez(os.path.join(OUT, name + "_bs.npz"), idx=np.array(idxs), bs=arr,
         bs_names=np.array(bs_names if bs_names else []))
print("saved", os.path.join(OUT, name + "_bs.npz"), arr.shape)

names = [str(x) for x in bs_names]
def col(n): return arr[:, names.index(n)]
def top(score, k=6):
    sc = np.nan_to_num(score); o = np.argsort(-sc)[:k]
    return [(int(idxs[i]), round(float(sc[i]), 3)) for i in o]
print("smile top:", top(col("mouthSmileLeft") + col("mouthSmileRight")))
print("frown top:", top(col("mouthFrownLeft") + col("mouthFrownRight")))
print("sad top:", top(col("mouthFrownLeft") + col("mouthFrownRight") + 0.5 * col("browInnerUp")))
print("jawOpen top:", top(col("jawOpen")))
print("browInner top:", top(col("browInnerUp")))
print("browOuterL top:", top(col("browOuterUpLeft")))
print("browOuterR top:", top(col("browOuterUpRight")))
for n in ["mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "browInnerUp",
          "browOuterUpLeft", "browOuterUpRight", "jawOpen", "cheekSquintLeft", "cheekSquintRight",
          "eyeSquintLeft", "eyeSquintRight"]:
    a = col(n); a = a[np.isfinite(a)]
    print("%-18s mean=%.3f p50=%.3f p90=%.3f max=%.3f" % (n, a.mean(), np.percentile(a, 50), np.percentile(a, 90), a.max()))
