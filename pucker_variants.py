# -*- coding: utf-8 -*-
"""Подбор jawOpen при pucker: какие веса дают «трубочку»."""
import os
import numpy as np
import cv2
import train_refs as tr

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
names = tr.names

def render(w):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    eye_m = {'blinkL': float(w[8]), 'blinkR': float(w[9]),
             'squintL': float(w[10]), 'squintR': float(w[11]),
             'wideL': float(w[12]), 'wideR': float(w[13])}
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=1.0, anchor=tr._anchor, eye_m=eye_m, wrin=None)
    return ren, V

cap = cv2.VideoCapture(os.path.join(ROOT, "recordings", "face_live_20261231_085607.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 1732)
ok, fr = cap.read()
cap.release()
cam = fr[:, :640]
cc = cv2.resize(cam[60:340, 180:460], (390, 330))
row = [cc]
for jaw, puck, fun in ((0.75, 1.0, 0.64), (0.50, 1.0, 0.64), (0.30, 1.0, 0.64),
                       (0.75, 1.0, 0.0), (0.75, 1.0, 0.64)):
    if jaw == 0.75 and puck == 1.0 and fun == 0.64 and len(row) > 4:
        pass
    w = np.zeros(44, np.float32)
    w[names.index('mouthPucker')] = puck
    w[names.index('mouthFunnel')] = fun
    w[names.index('jawOpen')] = jaw
    ren, V = render(w)
    lip = V[[61, 291, 13, 14]]
    center, scale = tr._anchor
    px = 480 / 2 + scale * lip[:, 0]
    py = 360 / 2 - scale * lip[:, 1]
    cx, cy = int(px.mean()), int(py.mean())
    crop = ren[max(0, cy - 110):cy + 110, max(0, cx - 130):cx + 130]
    crop = cv2.resize(crop, (390, 330))
    cv2.putText(crop, "jaw=%.2f fun=%.2f" % (jaw, fun), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    row.append(crop)
mont = np.hstack(row)
ok, buf = cv2.imencode('.jpg', mont)
buf.tofile(os.path.join(OUT, "pucker_variants.jpg"))
print("saved")
