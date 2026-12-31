# -*- coding: utf-8 -*-
"""Контактный лист модели из записи 005203 по кадрам — есть ли нарисованные дуги вокруг рта."""
import os
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20270101_005203.mp4")
cap = cv2.VideoCapture(VIDEO)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("frames", n)
frames = [40, 90, 150, 210, 270, 294, 330, 400, 480, 560, 640, 720]
tiles = []
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    if not ok:
        continue
    mod = fr[150:320, 640 + 120:640 + 360]
    t = cv2.resize(mod, (360, 255))
    cv2.putText(t, "f%d" % f, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    tiles.append(t)
cap.release()
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
buf.tofile(os.path.join(OUT, "rec005203_sheet.jpg"))
print("saved rec005203_sheet.jpg", mont.shape)
