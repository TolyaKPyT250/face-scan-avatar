# -*- coding: utf-8 -*-
"""Разбор записи 010335: крупно глаза + веса век/прищура на ключевых кадрах."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20270101_010335.mp4")
D = np.load(os.path.join(OUT, "face_live_20270101_010335_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


cap = cv2.VideoCapture(VIDEO)
frames = [180, 300, 430, 518, 700, 900, 1100]
tiles = []
for f in frames:
    k = int(np.argmin(np.abs(idx - f)))
    rw = raw44(k); w = fa.live_weights(rw)
    print("f%-5d raw blink %.2f/%.2f squint %.2f/%.2f wide %.2f/%.2f | live blink %.2f/%.2f squint %.2f/%.2f wide %.2f/%.2f | smile %.2f" % (
        f, rw[8], rw[9], rw[10], rw[11], rw[12], rw[13], w[8], w[9], w[10], w[11], w[12], w[13], w[names.index('mouthSmileLeft')]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    if not ok:
        continue
    cam = fr[:360, :640]
    mod = fr[:360, 640:1120]
    camz = cv2.resize(cam[60:200, 200:520], (640, 280))
    modz = cv2.resize(mod[50:200, 120:360], (640, 400))
    row = np.vstack([camz, modz])
    cv2.putText(row, "f%d" % f, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(row)
cap.release()
# сетка 4 в ряд
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
buf.tofile(os.path.join(OUT, "eyes_010335_sheet.jpg"))
print("saved eyes_010335_sheet.jpg", mont.shape)
