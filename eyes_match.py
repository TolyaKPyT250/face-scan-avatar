# -*- coding: utf-8 -*-
"""Ищу кадр из записи 010335, похожий на скриншот пользователя (улыбка + поднятые брови + лёгкий blink),
и крупно смотрю глаза модели против камеры."""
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


# таргет по скриншоту: smile ~1.5, blink ~0.15, squint L/R ~0.2/0.3, browOuterUp ~0.5
best = []
for k in range(len(idx)):
    w = fa.live_weights(raw44(k))
    sm = 0.5 * (w[names.index('mouthSmileLeft')] + w[names.index('mouthSmileRight')])
    bl = 0.5 * (w[8] + w[9])
    sq = 0.5 * (w[10] + w[11])
    bo = 0.5 * (w[names.index('browOuterUpLeft')] + w[names.index('browOuterUpRight')])
    score = abs(sm - 1.5) * 1.0 + abs(bl - 0.15) * 3.0 + abs(sq - 0.25) * 4.0 + abs(bo - 0.5) * 1.5
    best.append((score, int(idx[k]), sm, bl, sq, bo))
best.sort()
for b in best[:6]:
    print("score=%.2f f=%d smile=%.2f blink=%.2f squint=%.2f browOuter=%.2f" % b)

pick = [b[1] for b in best[:4]]
cap = cv2.VideoCapture(VIDEO)
tiles = []
for f in pick:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    if not ok:
        continue
    cam = fr[:360, :640]; mod = fr[:360, 640:1120]
    # глаза: камера область [60:140, 220:500]? модельный рендер: глаза y 60..130, x 120..360 в 480x360
    camz = cv2.resize(cam[50:150, 210:500], (580, 200))
    modz = cv2.resize(mod[55:150, 130:350], (580, 240))
    row = np.vstack([camz, modz])
    cv2.putText(row, "f%d" % f, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    tiles.append(row)
cap.release()
mont = np.hstack(tiles)
ok, buf = cv2.imencode(".jpg", mont, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
buf.tofile(os.path.join(OUT, "eyes_like_screenshot.jpg"))
print("saved eyes_like_screenshot.jpg", mont.shape)
