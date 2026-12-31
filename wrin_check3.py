# -*- coding: utf-8 -*-
"""Проверка новых складок: улыбка (294), улыбка+прищур (90), нейтраль (480).
Выводит силу изменений (diff ON-OFF) и сохраняет зум-сравнение."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20270101_005203.mp4")
D = np.load(os.path.join(OUT, "face_live_20270101_005203_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names
ANCHOR = tr._anchor


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


def render(w, wrin_on=True):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    eye_m = {'blinkL': float(w[8]), 'blinkR': float(w[9]),
             'squintL': float(w[10]), 'squintR': float(w[11]),
             'wideL': float(w[12]), 'wideR': float(w[13])}
    wrin = None
    if wrin_on:
        wrin = {'smileL': float(w[names.index('mouthSmileLeft')]),
                'smileR': float(w[names.index('mouthSmileRight')]),
                'wideL': float(w[12]), 'wideR': float(w[13]),
                'squintL': float(w[10]), 'squintR': float(w[11])}
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=0.6, anchor=ANCHOR, eye_m=eye_m, wrin=wrin)
    return ren


cap = cv2.VideoCapture(VIDEO)
rows = []
for f in (294, 90, 480):
    k = int(np.argmin(np.abs(idx - f)))
    w = fa.live_weights(raw44(k))
    on = render(w, True)
    off = render(w, False)
    d = np.abs(on.astype(np.int16) - off.astype(np.int16)).max(axis=2)
    print("f%d smile=%.2f squint=%.2f/%.2f | maxdiff=%d n>15=%d n>40=%d" % (
        f, w[names.index('mouthSmileLeft')], w[10], w[11], int(d.max()), int((d > 15).sum()), int((d > 40).sum())))
    crop = (168, 140, 300, 348)
    za = cv2.resize(on[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    zb = cv2.resize(off[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    row = np.hstack([za, zb])
    cv2.putText(row, "f%d ON" % f, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(row, "f%d OFF" % f, (za.shape[1] + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    rows.append(row)
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
buf.tofile(os.path.join(OUT, "wrin_check3.jpg"))
print("saved train_out/wrin_check3.jpg", mont.shape)
