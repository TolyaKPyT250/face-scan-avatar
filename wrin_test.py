# -*- coding: utf-8 -*-
"""Проверка складок/морщин в живом рендере (internal=0.6, как в Face Rig Live).
Кадры записи 140903: камера | модель в записи | оффлайн с текущим кодом (кроп лица)."""
import os, sys
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_140903.mp4")
D = np.load(os.path.join(OUT, "face_live_20261231_140903_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names

_anchor = tr._anchor


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


def render(w):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    eye_m = {'blinkL': float(w[8]), 'blinkR': float(w[9]),
             'squintL': float(w[10]), 'squintR': float(w[11]),
             'wideL': float(w[12]), 'wideR': float(w[13])}
    wrin = {'smileL': float(w[names.index('mouthSmileLeft')]),
            'smileR': float(w[names.index('mouthSmileRight')]),
            'wideL': float(w[12]), 'wideR': float(w[13]),
            'squintL': float(w[10]), 'squintR': float(w[11])}
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=0.6, anchor=_anchor, eye_m=eye_m, wrin=wrin)
    return ren


cap = cv2.VideoCapture(VIDEO)
rows = []
for f in (860, 878):
    k = int(np.argmin(np.abs(idx - f)))
    w = fa.live_weights(raw44(k))
    ren = render(w)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = cv2.resize(fr[20:340, 200:500], (300, 320)) if ok else np.zeros((320, 300, 3), np.uint8)
    rn = cv2.resize(ren[20:340, 110:370], (300, 320))
    row = np.hstack([cam, rn])
    cv2.putText(row, "f%d smile=%.2f" % (f, w[names.index('mouthSmileLeft')]), (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    rows.append(row)
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont)
buf.tofile(os.path.join(OUT, "wrin_new_check.jpg"))
print("saved train_out/wrin_new_check.jpg")
