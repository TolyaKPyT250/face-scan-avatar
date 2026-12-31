# -*- coding: utf-8 -*-
"""Итоговое сравнение: камера | модель (новый код) на кадрах 616 (улыбка+брови) и 512 (улыбка)."""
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


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


def render(w):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    em = {'blinkL': float(w[8]), 'blinkR': float(w[9]), 'squintL': float(w[10]), 'squintR': float(w[11]),
          'wideL': float(w[12]), 'wideR': float(w[13])}
    wr = {'smileL': float(w[names.index('mouthSmileLeft')]), 'smileR': float(w[names.index('mouthSmileRight')]),
          'wideL': float(w[12]), 'wideR': float(w[13]), 'squintL': float(w[10]), 'squintR': float(w[11])}
    r, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                          eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                          eyeUv=(tr._eyeL_uv, tr._eyeR_uv), internal=0.6, anchor=tr._anchor,
                          eye_m=em, wrin=wr)
    return r


cap = cv2.VideoCapture(os.path.join(ROOT, "recordings", "face_live_20270101_010335.mp4"))
rows = []
for f in (616, 512):
    k = int(np.argmin(np.abs(idx - f)))
    w = fa.live_weights(raw44(k))
    ren = render(w)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:360, :640]
    camf = cv2.resize(cam[10:350, 190:530], (480, 360))
    row = np.hstack([camf, ren])
    cv2.putText(row, "cam f%d" % f, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    cv2.putText(row, "model NEW f%d" % f, (486, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    rows.append(row)
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
buf.tofile(os.path.join(OUT, "final_vs_cam_new.jpg"))
print("saved train_out/final_vs_cam_new.jpg", mont.shape)
