# -*- coding: utf-8 -*-
"""Крупно глаза модели в кадре 512 записи 010335: запись vs оффлайн (как есть / без век / без складок)."""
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

k = int(np.argmin(np.abs(idx - 512)))
raw = np.zeros(44, np.float32)
for n in names:
    if n in bn:
        raw[names.index(n)] = float(bs[k, bn.index(n)])
w = fa.live_weights(raw)
V = tr.apply_morphs(tr.V_base, w, tr.deltas)


def rend(em, wrin_on=True):
    wr = {'smileL': float(w[names.index('mouthSmileLeft')]), 'smileR': float(w[names.index('mouthSmileRight')]),
          'wideL': float(w[12]), 'wideR': float(w[13]), 'squintL': float(w[10]), 'squintR': float(w[11])} if wrin_on else None
    r, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                          eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                          eyeUv=(tr._eyeL_uv, tr._eyeR_uv), internal=0.6, anchor=tr._anchor,
                          eye_m=em, wrin=wr)
    return r


em_on = {'blinkL': float(w[8]), 'blinkR': float(w[9]), 'squintL': float(w[10]), 'squintR': float(w[11]),
         'wideL': float(w[12]), 'wideR': float(w[13])}
em_zero = {'blinkL': 0.0, 'blinkR': 0.0, 'squintL': 0.0, 'squintR': 0.0, 'wideL': 0.0, 'wideR': 0.0}
on = rend(em_on, True)
noeye = rend(em_zero, True)
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, 512)
ok, fr = cap.read()
cap.release()
rec = fr[:360, 640:1120]
print("diff rec vs offline_on:", round(float(np.abs(rec.astype(np.int16) - on.astype(np.int16)).mean()), 2))
print("eye_m:", em_on)
crop = (110, 120, 175, 360)  # y0,x0,y1,x1 (480x360): глаза выше носа
za = cv2.resize(rec[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
zb = cv2.resize(on[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
zc = cv2.resize(noeye[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
mont = np.hstack([za, zb, zc])
for i, t in enumerate(("rec", "offline (eye_m on)", "offline (eye_m 0)")):
    cv2.putText(mont, t, (i * za.shape[1] + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
ok, buf = cv2.imencode(".png", mont)
buf.tofile(os.path.join(OUT, "eyes_zoom512.png"))
print("saved eyes_zoom512.png", mont.shape)
