# -*- coding: utf-8 -*-
"""Финальная оффлайн-проверка обновлённых live_weights: 3 случая из записи 092146."""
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

center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))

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
                            internal=1.0, anchor=ANCHOR, eye_m=eye_m, wrin=wrin)
    return ren, V

def proj(V):
    return np.stack([240 + ANCHOR[1] * (V[:, 0] - center0[0]),
                     180 - ANCHOR[1] * (V[:, 1] - center0[1])], 1)

cap = cv2.VideoCapture(os.path.join(ROOT, "recordings", "face_live_20261231_092146.mp4"))
rows = []
for f, tag in ((3782, 'smile'), (4832, 'sad'), (4016, 'jaw'), (4004, 'pucker')):
    k = int(np.argmin(np.abs(idx - f)))
    w = fa.live_weights(raw44(k))
    ren, V = render(w)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:, :640]
    camc = cv2.resize(cam[30:350, 200:480], (280, 320))
    renc = cv2.resize(ren[30:350, 110:370], (280, 320))
    row = np.hstack([camc, renc])
    cv2.putText(row, "f%d %s cam|new" % (f, tag), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rows.append(row)
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode('.jpg', mont)
buf.tofile(os.path.join(OUT, "live4_final_check.jpg"))
print("saved train_out/live4_final_check.jpg")
