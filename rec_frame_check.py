# -*- coding: utf-8 -*-
"""Что реально попало в запись 005203: модель в кадре 294 + оффлайн-рендер."""
import os
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20270101_005203.mp4")
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, 294)
ok, fr = cap.read()
cap.release()
print("ok", ok, fr.shape if ok else None)
mod = fr[:360, 640:1120]   # модель в записи (480x360)
cam = fr[:360, :640]       # камера в записи (640x360, зеркальная? в приложении зеркалят)
z = cv2.resize(mod[160:310, 120:360], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
cz = cv2.resize(cam[160:310, 200:500], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
h = max(z.shape[0], cz.shape[0])
if z.shape[0] < h: z = cv2.copyMakeBorder(z, 0, h - z.shape[0], 0, 0, cv2.BORDER_CONSTANT)
if cz.shape[0] < h: cz = cv2.copyMakeBorder(cz, 0, h - cz.shape[0], 0, 0, cv2.BORDER_CONSTANT)
row = np.hstack([cz, z])
ok, buf = cv2.imencode(".png", row)
buf.tofile(os.path.join(OUT, "rec294_model_vs_cam.png"))
print("saved rec294_model_vs_cam.png", row.shape)
