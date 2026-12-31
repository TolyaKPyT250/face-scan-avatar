# -*- coding: utf-8 -*-
"""Крупные планы рта и глаз текущего живого рендера (проверка складок/морщин) на f860/878."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "face_live_20261231_140903_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names
center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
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
    return ren


cap = cv2.VideoCapture(os.path.join(ROOT, "recordings", "face_live_20261231_140903.mp4"))
rows = []
for f in (860, 878):
    k = int(np.argmin(np.abs(idx - f)))
    w = fa.live_weights(raw44(k))
    ren = render(w)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    # модель в записи: окно 480x360 в [640:1120]
    mod = fr[0:360, 640:1120] if ok else np.zeros((360, 480, 3), np.uint8)
    # рот: кроп [170:300, 130:350] в обоих
    a = cv2.resize(mod[170:300, 130:350], (660, 390), interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(ren[170:300, 130:350], (660, 390), interpolation=cv2.INTER_CUBIC)
    row = np.hstack([a, b])
    cv2.putText(row, "f%d  recorded | offline" % f, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    rows.append(row)
    # глаза
    a = cv2.resize(mod[80:160, 140:340], (660, 264), interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(ren[80:160, 140:340], (660, 264), interpolation=cv2.INTER_CUBIC)
    row = np.hstack([a, b])
    cv2.putText(row, "f%d  recorded | offline" % f, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    rows.append(row)
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont)
buf.tofile(os.path.join(OUT, "wrin_zoom_now.jpg"))
print("saved train_out/wrin_zoom_now.jpg")
