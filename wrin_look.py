# -*- coding: utf-8 -*-
"""Смотрю, как сейчас рисуются складки на улыбке из последней записи 005203."""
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
ANCHOR = tr._anchor  # как в живом режиме (internal=0.6)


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
for f in (294, 90):
    k = int(np.argmin(np.abs(idx - f)))
    rw = raw44(k)
    w = fa.live_weights(rw)
    with_w = render(w, True)
    no_w = render(w, False)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    print("frame", f, "smile raw %.2f/%.2f live %.2f/%.2f squint %.2f/%.2f wide %.2f/%.2f"
          % (rw[names.index('mouthSmileLeft')], rw[names.index('mouthSmileRight')],
             w[names.index('mouthSmileLeft')], w[names.index('mouthSmileRight')],
             w[10], w[11], w[12], w[13]))
    # кроп области носа/рта: в рендере 288x216 (internal=0.6)
    H, W = with_w.shape[:2]
    y0, y1, x0, x1 = int(H * 0.36), int(H * 0.92), int(W * 0.22), int(W * 0.78)
    z1 = cv2.resize(with_w[y0:y1, x0:x1], (0, 0), fx=3.2, fy=3.2, interpolation=cv2.INTER_NEAREST)
    z2 = cv2.resize(no_w[y0:y1, x0:x1], (0, 0), fx=3.2, fy=3.2, interpolation=cv2.INTER_NEAREST)
    if ok:
        mod = fr[:360, 640:1120]
        cam = fr[:360, :640]
        camz = cv2.resize(cam[60:340, 180:500], (z1.shape[1], z1.shape[0]))
    else:
        camz = np.zeros_like(z1)
    row = np.hstack([camz, z1, z2])
    cv2.putText(row, "f%d cam | wrin ON | wrin OFF" % f, (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    rows.append(row)
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
buf.tofile(os.path.join(OUT, "wrin_look_now.jpg"))
print("saved train_out/wrin_look_now.jpg", mont.shape)
