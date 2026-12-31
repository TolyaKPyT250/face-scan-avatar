# -*- coding: utf-8 -*-
"""Сетка вариантов усиления: улыбка, грусть, широко открытый рот. Кропы рта и бровей."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "live_bs4.npz"))
idx = D["idx"]; bs = D["bs"]; bs_names = [str(x) for x in D["bs_names"]]
names = tr.names

# рендер в полном разрешении 480x360: масштаб anchor под internal=1.0
center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))

def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bs_names:
            w[names.index(n)] = float(bs[k, bs_names.index(n)])
    return w

def render(w, mouth_open=0.0):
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
                            internal=1.0, anchor=ANCHOR, eye_m=eye_m, wrin=wrin,
                            mouth_open=mouth_open)
    return ren, V

def proj(V):
    return np.stack([240 + ANCHOR[1] * (V[:, 0] - center0[0]),
                     180 - ANCHOR[1] * (V[:, 1] - center0[1])], 1)

def crop(ren, V, verts, padx=70, pady=55):
    p = proj(V)[verts]
    x0 = int(max(0, p[:, 0].min() - padx)); x1 = int(min(480, p[:, 0].max() + padx))
    y0 = int(max(0, p[:, 1].min() - pady)); y1 = int(min(360, p[:, 1].max() + pady))
    return ren[y0:y1, x0:x1]

# ================= 1) УЛЫБКА
k = int(np.argmin(np.abs(idx - 3782)))
raw = raw44(k)
w0 = fa.live_weights(raw)
tiles = []
variants = [('cur', 1.0, 0.0), ('x1.8+chk', 1.8, 0.65), ('x2.4+chk', 2.4, 0.8), ('x3.0+chk', 3.0, 0.9)]
for tag, amp, chk in variants:
    w = w0.copy()
    sL = min(amp, float(raw[names.index('mouthSmileLeft')]) * amp)
    sR = min(amp, float(raw[names.index('mouthSmileRight')]) * amp)
    w[names.index('mouthSmileLeft')] = sL
    w[names.index('mouthSmileRight')] = sR
    if chk > 0:
        w[names.index('cheekSquintLeft')] = min(1.0, chk * sL)
        w[names.index('cheekSquintRight')] = min(1.0, chk * sR)
        w[names.index('mouthDimpleLeft')] = min(1.0, 0.5 * sL)
        w[names.index('mouthDimpleRight')] = min(1.0, 0.5 * sR)
    ren, V = render(w)
    c = cv2.resize(crop(ren, V, [61, 291, 13, 14, 0, 17]), (360, 300))
    cv2.putText(c, "smile %s" % tag, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(c)
row = np.hstack(tiles)
ok, buf = cv2.imencode('.jpg', row); buf.tofile(os.path.join(OUT, "grid_smile.jpg"))

# ================= 2) ГРУСТЬ
k = int(np.argmin(np.abs(idx - 4832)))
raw = raw44(k)
w0 = fa.live_weights(raw)
tiles = []
for tag, amp in [('cur', 0.0), ('x1.8', 1.8), ('x2.6', 2.6), ('x3.4', 3.4)]:
    w = w0.copy()
    if amp > 0:
        w[names.index('mouthFrownLeft')] = float(raw[names.index('mouthFrownLeft')]) * amp
        w[names.index('mouthFrownRight')] = float(raw[names.index('mouthFrownRight')]) * amp
        w[names.index('mouthShrugLower')] = float(raw[names.index('mouthShrugLower')]) * 1.5
        w[names.index('browInnerUp')] = min(1.8, float(raw[names.index('browInnerUp')]) * 2.2)
    ren, V = render(w)
    c = cv2.resize(crop(ren, V, [61, 291, 13, 14, 0, 17]), (360, 300))
    cv2.putText(c, "sad %s" % tag, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(c)
row = np.hstack(tiles)
ok, buf = cv2.imencode('.jpg', row); buf.tofile(os.path.join(OUT, "grid_sad.jpg"))

# ================= 3) ШИРОКО ОТКРЫТЫЙ РОТ
k = int(np.argmin(np.abs(idx - 4016)))
raw = raw44(k)
w0 = fa.live_weights(raw)
tiles = []
for tag, mult, mo in [('cur', 1.0, 0.0), ('x1.5+mo', 1.5, 0.0), ('x2.0+mo', 2.0, 0.0),
                      ('x2.0+ellipse', 2.0, 0.66), ('x2.5+ellipse', 2.5, 0.82)]:
    w = w0.copy()
    w[names.index('jawOpen')] = min(2.5, w[names.index('jawOpen')] * mult)
    ren, V = render(w, mouth_open=mo)
    c = cv2.resize(crop(ren, V, [61, 291, 13, 14, 0, 17], padx=80, pady=80), (360, 300))
    cv2.putText(c, "jaw %s" % tag, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    tiles.append(c)
row = np.hstack(tiles)
ok, buf = cv2.imencode('.jpg', row); buf.tofile(os.path.join(OUT, "grid_jaw.jpg"))
print("saved grids")

# диагностика: как двигаются уголки рта при smile=1 и frown=1
for n in ['mouthSmileLeft', 'mouthFrownLeft']:
    d = tr.deltas[names.index(n)]
    print(n, 'delta at v61', np.round(d[61], 3), 'at v291', np.round(d[291], 3))
