# -*- coding: utf-8 -*-
"""Ключевые кадры новой записи 092146: камера | модель в видео | оффлайн-рендер."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_092146.mp4")
D = np.load(os.path.join(OUT, "live_bs4.npz"))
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

frames = [3782, 4832, 4016, 1952, 1574]
cap = cv2.VideoCapture(VIDEO)
rows = []
for f in frames:
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    w = fa.live_weights(raw)
    ren = render(w)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:, :640] if ok else np.zeros((360, 640, 3), np.uint8)
    mod = fr[:, 640:] if ok else np.zeros((360, 480, 3), np.uint8)
    row = np.hstack([cv2.resize(cam, (420, 360)), cv2.resize(mod, (420, 360)), cv2.resize(ren, (420, 360))])
    cv2.putText(row, "f%d cam | model-in-video | offline" % f, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    rows.append(row)
    print("f%d raw: smile L/R=%.2f/%.2f frown=%.2f/%.2f browIn=%.2f browOutL/R=%.2f/%.2f jawOpen=%.2f" % (
        f, raw[names.index('mouthSmileLeft')], raw[names.index('mouthSmileRight')],
        raw[names.index('mouthFrownLeft')], raw[names.index('mouthFrownRight')],
        raw[names.index('browInnerUp')], raw[names.index('browOuterUpLeft')], raw[names.index('browOuterUpRight')],
        raw[names.index('jawOpen')]))
    print("     live: smile=%.2f/%.2f frown=%.2f/%.2f browIn=%.2f browOutL/R=%.2f/%.2f jawOpen=%.2f" % (
        w[names.index('mouthSmileLeft')], w[names.index('mouthSmileRight')],
        w[names.index('mouthFrownLeft')], w[names.index('mouthFrownRight')],
        w[names.index('browInnerUp')], w[names.index('browOuterUpLeft')], w[names.index('browOuterUpRight')],
        w[names.index('jawOpen')]))
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont)
buf.tofile(os.path.join(OUT, "live4_keyframes.jpg"))
print("saved")
