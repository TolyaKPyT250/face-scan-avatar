# -*- coding: utf-8 -*-
"""Сверяю модель в записи 005203 (кадр 294) с оффлайн-рендером нынешним кодом + крупный зум."""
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

k = int(np.argmin(np.abs(idx - 294)))
raw = np.zeros(44, np.float32)
for n in names:
    if n in bn:
        raw[names.index(n)] = float(bs[k, bn.index(n)])
w = fa.live_weights(raw)
V = tr.apply_morphs(tr.V_base, w, tr.deltas)
em = {'blinkL': float(w[8]), 'blinkR': float(w[9]), 'squintL': float(w[10]), 'squintR': float(w[11]),
      'wideL': float(w[12]), 'wideR': float(w[13])}
wr = {'smileL': float(w[names.index('mouthSmileLeft')]), 'smileR': float(w[names.index('mouthSmileRight')]),
      'wideL': float(w[12]), 'wideR': float(w[13]), 'squintL': float(w[10]), 'squintR': float(w[11])}
on, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                       eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                       eyeUv=(tr._eyeL_uv, tr._eyeR_uv), internal=0.6, anchor=tr._anchor, eye_m=em, wrin=wr)
off, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                        eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                        eyeUv=(tr._eyeL_uv, tr._eyeR_uv), internal=0.6, anchor=tr._anchor, eye_m=em, wrin=None)
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, 294)
ok, fr = cap.read()
cap.release()
rec = fr[:360, 640:1120]
d = np.abs(rec.astype(np.int16) - on.astype(np.int16)).mean()
print("mean|rec - offline_on| =", round(float(d), 2))
crop = (168, 140, 300, 348)  # y0,x0,y1,x1
za = cv2.resize(rec[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
zb = cv2.resize(on[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
zc = cv2.resize(off[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
mont = np.stack([za, zb, zc], 0).transpose(1, 0, 2, 3).reshape(za.shape[0], -1, 3)
for i, t in enumerate(("rec (в записи)", "offline ON", "offline OFF")):
    cv2.putText(mont, t, (i * za.shape[1] + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
ok, buf = cv2.imencode(".png", mont)
buf.tofile(os.path.join(OUT, "cmp_rec294.png"))
print("saved cmp_rec294.png", mont.shape)
