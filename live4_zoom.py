# -*- coding: utf-8 -*-
"""Крупные планы трёх случаев из записи 092146: улыбка, грусть, широко открытый рот.
Камера | модель в видео | оффлайн с текущими весами | варианты усиления."""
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

# проекция вершин в 480x360
W0, H0 = int(480 * 0.6), int(360 * 0.6)
center, scale = tr._anchor
def proj(V):
    xy = np.stack([W0 / 2 + scale * (V[:, 0] - center[0]), H0 / 2 - scale * (V[:, 1] - center[1])], 1)
    return xy * (480.0 / W0)

lipw = proj(tr.V_base)[[61, 291, 13, 14, 0, 17]]
print("mouth px in 480x360: x %.0f..%.0f y %.0f..%.0f" % (lipw[:, 0].min(), lipw[:, 0].max(), lipw[:, 1].min(), lipw[:, 1].max()))
broww = proj(tr.V_base)[[1513, 914, 1496, 698, 257, 27]]
print("brow px:", np.round(broww).astype(int).tolist())
print("mouth_open ellipse center expected (145,163) in 288x216 -> (%.0f,%.0f) in 480x360" % (145 * 480 / W0, 163 * 360 / H0))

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
                            internal=0.6, anchor=tr._anchor, eye_m=eye_m, wrin=wrin,
                            mouth_open=mouth_open)
    return ren, V

def variant(raw, mode):
    w = fa.live_weights(raw)
    if mode == 'smile2':
        w[names.index('mouthSmileLeft')] = min(1.8, float(raw[names.index('mouthSmileLeft')]) * 2.0)
        w[names.index('mouthSmileRight')] = min(1.8, float(raw[names.index('mouthSmileRight')]) * 2.0)
        w[names.index('cheekSquintLeft')] = min(1.0, 0.6 * w[names.index('mouthSmileLeft')])
        w[names.index('cheekSquintRight')] = min(1.0, 0.6 * w[names.index('mouthSmileRight')])
        w[names.index('mouthDimpleLeft')] = min(1.0, 0.5 * w[names.index('mouthSmileLeft')])
        w[names.index('mouthDimpleRight')] = min(1.0, 0.5 * w[names.index('mouthSmileRight')])
    elif mode == 'sad2':
        w[names.index('mouthFrownLeft')] = min(1.8, float(raw[names.index('mouthFrownLeft')]) * 4.0)
        w[names.index('mouthFrownRight')] = min(1.8, float(raw[names.index('mouthFrownRight')]) * 4.0)
        w[names.index('browInnerUp')] = min(1.8, float(raw[names.index('browInnerUp')]) * 2.4)
    elif mode == 'jaw2':
        jo = w[names.index('jawOpen')]
        w[names.index('jawOpen')] = min(2.2, jo * 1.9)
        w[names.index('mouthLowerDownLeft')] = min(1.5, float(raw[names.index('mouthLowerDownLeft')]) * 1.5)
        w[names.index('mouthLowerDownRight')] = min(1.5, float(raw[names.index('mouthLowerDownRight')]) * 1.5)
    return w

frames_modes = [(3782, 'smile', 'smile2'), (4832, 'sad', 'sad2'), (4016, 'jaw', 'jaw2')]
cap = cv2.VideoCapture(VIDEO)
for f, tag, mode in frames_modes:
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    w0 = fa.live_weights(raw)
    ren0, _ = render(w0)
    wv = variant(raw, mode)
    renv, _ = render(wv)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:, :640]
    mod = fr[:, 640:]
    # кроп лица из камеры (лицо ближе к центру)
    camc = cv2.resize(cam[60:340, 230:470], (360, 420))
    # модель в видео: кроп 480x360 -> в 2х
    modc = cv2.resize(mod[20:340, 100:380], (360, 420))
    r0c = cv2.resize(ren0[20:340, 100:380], (360, 420))
    rvc = cv2.resize(renv[20:340, 100:380], (360, 420))
    row = np.hstack([camc, modc, r0c, rvc])
    cv2.putText(row, "f%d %s  cam | in-video | current | %s" % (f, tag, mode), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    ok2, buf = cv2.imencode(".jpg", row)
    buf.tofile(os.path.join(OUT, "live4_%s_%s.jpg" % (tag, mode)))
    print("saved live4_%s_%s.jpg" % (tag, mode))
cap.release()
