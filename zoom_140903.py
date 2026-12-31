# -*- coding: utf-8 -*-
"""Крупный план глаз и рта из записи 140903: камера | модель в записи."""
import os
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_140903.mp4")
cap = cv2.VideoCapture(VIDEO)
rows = []
for f in (314, 860, 878):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    # камера: глаза ~ [70:130, 260:420]; модель: [60:140, 780:990]
    cam_e = cv2.resize(fr[50:140, 250:430], (540, 270), interpolation=cv2.INTER_CUBIC)
    mod_e = cv2.resize(fr[60:140, 790:990], (540, 216), interpolation=cv2.INTER_CUBIC)
    mod_e = cv2.copyMakeBorder(mod_e, 0, 54, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cam_m = cv2.resize(fr[150:260, 250:430], (540, 330), interpolation=cv2.INTER_CUBIC)
    mod_m = cv2.resize(fr[150:260, 790:990], (540, 297), interpolation=cv2.INTER_CUBIC)
    mod_m = cv2.copyMakeBorder(mod_m, 0, 33, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    row = np.vstack([np.hstack([cam_e, mod_e]), np.hstack([cam_m, mod_m])])
    cv2.putText(row, "f%d  cam | model" % f, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    rows.append(row)
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode('.jpg', mont)
buf.tofile(os.path.join(OUT, "zoom_140903.jpg"))
print("saved", mont.shape)
