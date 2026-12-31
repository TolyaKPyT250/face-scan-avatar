# -*- coding: utf-8 -*-
"""Смотрю две предыдущие записи (003935, 003244): есть ли старые тёмные дуги у рта."""
import os, sys
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
for name in ("face_live_20270101_003935.mp4", "face_live_20270101_003244.mp4"):
    VIDEO = os.path.join(ROOT, "recordings", name)
    cap = cv2.VideoCapture(VIDEO)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for f in range(20, n, max(1, n // 8)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            continue
        if fr.shape[1] >= 1120:
            mod = fr[150:320, 640 + 120:640 + 360]
        else:
            mod = fr[150:320, 120:360]
        t = cv2.resize(mod, (300, 212))
        cv2.putText(t, "%s f%d" % (name[-10:-4], f), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
    cap.release()
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    mont = np.vstack(rows)
    fn = os.path.join(OUT, "sheet_%s.jpg" % name[-10:-4])
    ok, buf = cv2.imencode(".jpg", mont, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    buf.tofile(fn)
    print("saved", fn, n, mont.shape)
