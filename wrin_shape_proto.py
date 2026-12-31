# -*- coding: utf-8 -*-
"""Прототип формы носогубной складки: рисую кандидатную кривую поверх рендера (кадр 616)."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "face_live_20270101_010335_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names

k = int(np.argmin(np.abs(idx - 616)))
raw = np.zeros(44, np.float32)
for n in names:
    if n in bn:
        raw[names.index(n)] = float(bs[k, bn.index(n)])
w = fa.live_weights(raw)
V = tr.apply_morphs(tr.V_base, w, tr.deltas)

# рендер без складок
em = {'blinkL': float(w[8]), 'blinkR': float(w[9]), 'squintL': float(w[10]), 'squintR': float(w[11]),
      'wideL': float(w[12]), 'wideR': float(w[13])}
ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                        eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                        eyeUv=(tr._eyeL_uv, tr._eyeR_uv), internal=0.6, anchor=tr._anchor,
                        eye_m=em, wrin=None)
center, scale = tr._anchor
W0, H0 = int(480 * 0.6), int(360 * 0.6)
xy = np.stack([W0 / 2 + scale * (V - center)[:, 0], H0 / 2 - scale * (V - center)[:, 1]], 1)


def bez(p0, p1, p2, p3, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def to480(p):
    # xy в координатах internal 288x216; рендер возвращён в 480x360
    return np.stack([p[:, 0] * 480.0 / W0, p[:, 1] * 360.0 / H0], 1)


variants = []
for side, pn, pm in ((-1, 129, 61), (1, 358, 291)):
    a = xy[pn].astype(np.float64); b = xy[pm].astype(np.float64)
    span = float(np.hypot(*(b - a)))
    # вариант A: высокий старт у крыла, плавно вниз, обхват уголка снаружи, конец ниже уголка
    p0 = a + np.array([side * 0.04 * span, -0.05 * span])
    c1 = a + np.array([side * 0.03 * span, 0.35 * span])
    c2 = b + np.array([side * 0.26 * span, -0.04 * span])
    p3 = b + np.array([side * 0.03 * span, 0.22 * span])
    variants.append(bez(p0, c1, c2, p3))

img = ren.copy()
for pts in variants:
    p480 = np.round(to480(pts)).astype(np.int32)
    for i in range(len(p480) - 1):
        cv2.line(img, tuple(p480[i]), tuple(p480[i + 1]), (0, 0, 255), 1, cv2.LINE_AA)
# маркеры a, b
for pn in (129, 61, 358, 291):
    p480 = to480(xy[pn][None, :])[0]
    cv2.circle(img, (int(p480[0]), int(p480[1])), 2, (0, 255, 255), -1)
crop = (170, 150, 300, 330)
za = cv2.resize(ren[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
zb = cv2.resize(img[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
mont = np.hstack([za, zb])
cv2.imencode(".png", mont)[1].tofile(os.path.join(OUT, "wrin_shape_proto.png"))
print("saved wrin_shape_proto.png", mont.shape)
