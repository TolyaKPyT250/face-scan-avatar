# -*- coding: utf-8 -*-
"""Крупный зум складок на улыбке (кадр 294 записи 005203) + координаты лендмарков."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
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


k = int(np.argmin(np.abs(idx - 294)))
w = fa.live_weights(raw44(k))
V = tr.apply_morphs(tr.V_base, w, tr.deltas)
center, scale = ANCHOR
W0, H0 = int(480 * 0.6), int(360 * 0.6)
xy = np.stack([W0 / 2 + scale * (V - center)[:, 0], H0 / 2 - scale * (V - center)[:, 1]], 1)
for i in (129, 61, 358, 291, 205, 425, 1, 4, 50, 280):
    print("lm %3d xy0=(%.1f, %.1f)  xy_live=(%.1f, %.1f) dx=%.1f dy=%.1f" % (
        i, xy[i][0], xy[i][1], xy[i][0], xy[i][1], 0, 0))
# сравнить с покоем
V0 = tr.V_base
xy0 = np.stack([W0 / 2 + scale * (V0 - center)[:, 0], H0 / 2 - scale * (V0 - center)[:, 1]], 1)
print("--- rest vs live")
for i in (129, 61, 358, 291, 205, 425):
    print("lm %3d rest=(%.1f, %.1f) live=(%.1f, %.1f) move=(%.1f, %.1f)" % (
        i, xy0[i][0], xy0[i][1], xy[i][0], xy[i][1], xy[i][0] - xy0[i][0], xy[i][1] - xy0[i][1]))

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
                        internal=0.6, anchor=ANCHOR, eye_m=eye_m, wrin=wrin)
ren0, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                         eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                         eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                         internal=0.6, anchor=ANCHOR, eye_m=eye_m, wrin=None)
# зум нижней половины лица x4
# render_face возвращает уже 480x360 (внутренний 288x216 растянут): нос/рот там y 170..300, x 130..350
crop = (168, 140, 300, 348)  # y0,x0,y1,x1
za = cv2.resize(ren[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
zb = cv2.resize(ren0[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
row = np.hstack([za, zb])
cv2.putText(row, "ON", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
cv2.putText(row, "OFF", (za.shape[1] + 8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
ok, buf = cv2.imencode(".png", row)
buf.tofile(os.path.join(OUT, "wrin_zoom_big.png"))
print("saved train_out/wrin_zoom_big.png", row.shape)
