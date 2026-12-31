# -*- coding: utf-8 -*-
"""Крупные планы бровей и рта: камера vs оффлайн-рендер (live_weights)."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_090828.mp4")
D = np.load(os.path.join(OUT, "live_bs3.npz"))
idx = D["idx"]; bs = D["bs"]; bs_names = [str(x) for x in D["bs_names"]]
names = tr.names

def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bs_names:
            w[names.index(n)] = float(bs[k, bs_names.index(n)])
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
                            internal=1.0, anchor=tr._anchor, eye_m=eye_m, wrin=wrin)
    return ren

cap = cv2.VideoCapture(VIDEO)
rows = []
for f in (268, 2560, 2078, 2220):
    k = int(np.argmin(np.abs(idx - f)))
    w = fa.live_weights(raw44(k))
    ren = render(w)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:, :640].copy()
    rows.append((f, cam, ren))
cap.release()

# Полный рендер 480x360; лицо в нём примерно в центре. Берём кропы:
# брови: y 90..190, x 130..350 ; рот: y 200..320, x 150..330
out = []
for f, cam, ren in rows:
    # камера: лицо примерно центр-лево (x 180..480, y 30..330)
    cb = cv2.resize(cam[60:200, 150:430], (560, 280))   # брови камеры
    rb = cv2.resize(ren[90:210, 120:360], (560, 280))    # брови рендера
    cm = cv2.resize(cam[170:330, 150:430], (560, 280))  # рот камеры
    rm = cv2.resize(ren[210:330, 120:360], (560, 280))   # рот рендера
    r1 = np.hstack([cb, rb]); r2 = np.hstack([cm, rm])
    cv2.putText(r1, "f%d brows: cam | render" % f, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(r2, "f%d mouth: cam | render" % f, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    out += [r1, r2]
mont = np.vstack(out)
mont = cv2.resize(mont, (1120, int(mont.shape[0] * 1120 / mont.shape[1])))
ok, buf = cv2.imencode(".jpg", mont)
buf.tofile(os.path.join(OUT, "live3_brow_mouth_zoom.jpg"))
print("saved")
