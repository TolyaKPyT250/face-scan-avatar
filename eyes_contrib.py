# -*- coding: utf-8 -*-
"""Кто сужает видимый глаз в кадре 512 (запись 010335): морфы прищура, веки eye_m или наклон головы.
Метрика: число светлых пикселей (белок) в областях глаз + высота видимого глаза."""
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

k = int(np.argmin(np.abs(idx - 512)))
raw = np.zeros(44, np.float32)
for n in names:
    if n in bn:
        raw[names.index(n)] = float(bs[k, bn.index(n)])
w = fa.live_weights(raw)


def rend(wts, em_on=True, yaw=0.0, pitch=0.0):
    V = tr.apply_morphs(tr.V_base, wts, tr.deltas)
    em = {'blinkL': float(wts[8]), 'blinkR': float(wts[9]), 'squintL': float(wts[10]),
          'squintR': float(wts[11]), 'wideL': float(wts[12]), 'wideR': float(wts[13])} if em_on else \
         {'blinkL': 0.0, 'blinkR': 0.0, 'squintL': 0.0, 'squintR': 0.0, 'wideL': 0.0, 'wideR': 0.0}
    wr = {'smileL': float(wts[names.index('mouthSmileLeft')]), 'smileR': float(wts[names.index('mouthSmileRight')]),
          'wideL': float(wts[12]), 'wideR': float(wts[13]), 'squintL': float(wts[10]), 'squintR': float(wts[11])}
    r, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=yaw, pitch=pitch,
                          eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                          eyeUv=(tr._eyeL_uv, tr._eyeR_uv), internal=0.6, anchor=tr._anchor,
                          eye_m=em, wrin=wr)
    return r


def metric(img, label):
    # области глаз в 480x360 (примерно y 135..160, x 150..230 и 250..330)
    L = img[130:165, 145:235]; R = img[130:165, 245:335]
    scl = 0
    for E in (L, R):
        g = E.astype(np.int16)
        # белок: ярко и серовато-белый (высокая яркость, малая насыщенность синего)
        lum = g.mean(axis=2)
        scl += int((lum > 140).sum())
    print("%-34s sclera_px=%d" % (label, scl))


cases = []
cases.append(("live (как в окне)", w, True))
w_no_sq = w.copy(); w_no_sq[10] = 0; w_no_sq[11] = 0
cases.append(("live, eyeSquint морф=0", w_no_sq, True))
cases.append(("live, eye_m (веки) выкл", w, False))
cases.append(("live, squint+eye_m выкл", w_no_sq, False))
cases.append(("нейтраль", np.zeros(44, np.float32), True))
tiles = []
for label, ww, em in cases:
    r = rend(ww, em)
    metric(r, label)
    tiles.append(r[110:175, 120:360])
mont = np.hstack([cv2.resize(t, (0, 0), fx=3, fy=3, interpolation=cv2.INTER_CUBIC) for t in tiles])
ok, buf = cv2.imencode(".png", mont)
buf.tofile(os.path.join(OUT, "eyes_contrib_512.png"))
print("saved eyes_contrib_512.png", mont.shape)
print("live blink/squint:", w[8], w[9], w[10], w[11])
