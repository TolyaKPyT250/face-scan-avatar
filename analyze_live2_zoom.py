# -*- coding: utf-8 -*-
"""Кроп рта на кадрах «трубочки» из новой записи: камера vs модель."""
import os
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_090828.mp4")
cap = cv2.VideoCapture(VIDEO)
rows = []
for f in (718, 926, 1420):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    if not ok:
        continue
    cam = fr[:, :640]
    ren = fr[:, 640:]
    # камера: рот в центре лица примерно (250..420, 150..320)
    ccam = cv2.resize(cam[150:330, 230:450], (440, 360))
    # модель: лицо примерно центр правой половины: x 640+? .. возьмём центр рта
    # в рендере лицо примерно x=880 (640+240), рот y~215?
    # найдём тёмную область (рот) внизу лица: грубо кроп по центру
    cren = cv2.resize(ren[150:300, 120:360], (440, 360))
    row = np.hstack([ccam, cren])
    cv2.putText(row, "f%d cam | model" % f, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rows.append(row)
cap.release()
m = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", m)
buf.tofile(os.path.join(OUT, "live2_pucker_zoom.jpg"))
print("saved")
