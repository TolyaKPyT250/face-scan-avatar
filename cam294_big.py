# -*- coding: utf-8 -*-
"""Крупно: лицо на камере в кадре 294 записи 005203 (для формы носогубной складки)."""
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
cam = fr[:360, :640]
z = cv2.resize(cam[80:340, 130:510], (0, 0), fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
ok, buf = cv2.imencode(".png", z)
buf.tofile(os.path.join(OUT, "cam294_big.png"))
print("saved cam294_big.png", z.shape)
