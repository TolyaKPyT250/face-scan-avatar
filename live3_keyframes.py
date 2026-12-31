# -*- coding: utf-8 -*-
"""Кропы лица из записи на ключевых кадрах (брови/улыбка/грусть) + оффлайн-рендер live_weights."""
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
G = np.load(os.path.join(ROOT, "gains.npy")).astype(np.float32)

def row_at(k):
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

frames = [268, 2560, 2078, 2220, 1872, 718]
cap = cv2.VideoCapture(VIDEO)
rows = []
for f in frames:
    k = int(np.argmin(np.abs(idx - f)))
    raw = row_at(k)
    w = fa.live_weights(raw)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:, :640] if ok else np.zeros((360, 640, 3), np.uint8)
    model_in_video = fr[:, 640:] if ok else np.zeros((360, 480, 3), np.uint8)
    ren = render(w)
    cam_s = cv2.resize(cam, (420, 360))
    mvid = cv2.resize(model_in_video, (420, 360))
    rn = cv2.resize(ren, (420, 360))
    row = np.hstack([cam_s, mvid, rn])
    cv2.putText(row, "f%d cam | model-in-video | offline render(live_weights)" % f, (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    rows.append(row)
    # печать ключевых весов
    print("f%d  " % f + "  ".join("%s=%.2f" % (n, w[names.index(n)]) for n in
          ['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'browDownLeft', 'browDownRight',
           'mouthSmileLeft', 'mouthSmileRight', 'mouthFrownLeft', 'mouthFrownRight',
           'mouthDimpleLeft', 'mouthDimpleRight', 'mouthPressLeft', 'mouthPressRight', 'jawOpen'] if n in names))
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont)
buf.tofile(os.path.join(OUT, "live3_keyframes.jpg"))
print("saved train_out/live3_keyframes.jpg")
