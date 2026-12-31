# -*- coding: utf-8 -*-
"""Крупный план рта: камера vs новый рендер на кадрах «трубочки»."""
import os
import numpy as np
import cv2
import train_refs as tr

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "live_bs.npz"))
idx = D["idx"]
names = tr.names
G = np.load(os.path.join(ROOT, "gains.npy")).astype(np.float32)
RAW_NAMES = [k for k in D.files if k != "idx"]

LIVE = {
    'eyeBlinkLeft': (0.15, 0.55, 1.0),
    'eyeBlinkRight': (0.12, 0.55, 1.0),
    'eyeSquintLeft': (0.42, 0.40, 1.0),
    'eyeSquintRight': (0.32, 0.38, 1.0),
    'eyeWideLeft': (0.0, 1.0, 1.0),
    'eyeWideRight': (0.0, 1.0, 1.0),
    'jawOpen': (0.10, 0.75, 1.0),
    'mouthPucker': (0.05, 0.90, 1.0),
    'mouthFunnel': (0.0, 0.55, 1.0),
    'mouthClose': (0.0, 0.50, 1.0),
}

def raw44(k):
    w = np.zeros(44, np.float32)
    for n in RAW_NAMES:
        if n in names:
            w[names.index(n)] = float(D[n][k])
    return w

def live_weights(raw):
    w = np.zeros(44, np.float32)
    for n in names:
        j = names.index(n)
        v = float(raw[j])
        if n in LIVE:
            off, span, g = LIVE[n]
            v = max(0.0, min(1.0, (v - off) / span)) * g
        else:
            v = float(np.clip(v * G[j], 0.0, 1.0))
        w[j] = v
    puck = max(w[names.index('mouthPucker')], 0.7 * w[names.index('mouthFunnel')])
    w[names.index('jawOpen')] *= (1.0 - 0.25 * puck)
    return w

def render(w, internal=1.0):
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
                            internal=internal, anchor=tr._anchor, eye_m=eye_m, wrin=wrin)
    return ren, V

cap = cv2.VideoCapture(os.path.join(ROOT, "recordings", "face_live_20261231_085607.mp4"))
rows = []
for f in (1732, 1154, 468):
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    w = live_weights(raw)
    ren, V = render(w, internal=1.0)
    # рот в рендере: ищем центр по вершинам губ
    lip = V[[61, 291, 13, 14]]
    # переводим в пиксели через anchor (W0=480,H0=360)
    center, scale = tr._anchor
    px = 480 / 2 + scale * lip[:, 0]
    py = 360 / 2 - scale * lip[:, 1]
    cx, cy = int(px.mean()), int(py.mean())
    crop_r = ren[max(0, cy - 110):cy + 110, max(0, cx - 130):cx + 130]
    crop_r = cv2.resize(crop_r, (390, 330))
    # камера
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:, :640] if ok else np.zeros((360, 640, 3), np.uint8)
    # приблизим лицо: центральная часть
    cc = cam[60:340, 180:460]
    cc = cv2.resize(cc, (390, 330))
    row = np.hstack([cc, crop_r])
    cv2.putText(row, "f%d cam | pucker=%.2f funnel=%.2f jaw=%.2f" % (
        f, w[names.index('mouthPucker')], w[names.index('mouthFunnel')], w[names.index('jawOpen')]),
        (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    rows.append(row)
    # диагностика губ
    base = tr.V_base[[61, 291, 13, 14]]
    print("f%d corners dx=%.3f/%.3f  upper_y=%.3f lower_y=%.3f (base) -> upper_y=%.3f lower_y=%.3f" % (
        f, V[61, 0] - base[0, 0], V[291, 0] - base[1, 0], base[2, 1], base[3, 1], V[13, 1], V[14, 1]))
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont)
buf.tofile(os.path.join(OUT, "live_pucker_zoom.jpg"))
print("saved")
