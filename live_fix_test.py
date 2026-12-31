# -*- coding: utf-8 -*-
"""Оффлайн-проверка живой калибровки весов: старые гейны vs живая карта."""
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


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in RAW_NAMES:
        if n in names:
            w[names.index(n)] = float(D[n][k])
    return w


# --- живая карта: (off, span, gain) или None => raw * gain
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


def live_weights(raw):
    w = np.zeros(44, np.float32)
    puck = 0.0
    for n in names:
        j = names.index(n)
        v = float(raw[j])
        if n in LIVE:
            off, span, g = LIVE[n]
            v = max(0.0, min(1.0, (v - off) / span)) * g
        else:
            v = float(np.clip(v * G[j], 0.0, 1.0))
        w[j] = v
    # при «трубочке»/выпячивании губ челюсть у MediaPipe ложно открывается — гасим
        pass
    puck = max(w[names.index('mouthPucker')], 0.7 * w[names.index('mouthFunnel')])
    w[names.index('jawOpen')] *= (1.0 - 0.25 * puck)
    return w


def render(w, yaw=0.0, pitch=0.0):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    eye_m = {'blinkL': float(w[8]), 'blinkR': float(w[9]),
             'squintL': float(w[10]), 'squintR': float(w[11]),
             'wideL': float(w[12]), 'wideR': float(w[13])}
    wrin = {'smileL': float(w[names.index('mouthSmileLeft')]),
            'smileR': float(w[names.index('mouthSmileRight')]),
            'wideL': float(w[12]), 'wideR': float(w[13]),
            'squintL': float(w[10]), 'squintR': float(w[11])}
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=yaw, pitch=pitch,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=0.6, anchor=tr._anchor, eye_m=eye_m, wrin=wrin)
    return ren


frames = [50, 112, 130, 1732, 1154, 468]
cap = cv2.VideoCapture(os.path.join(ROOT, "recordings", "face_live_20261231_085607.mp4"))
rows = []
for f in frames:
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    w_old = np.clip(raw * G, 0, 2.0)
    w_new = live_weights(raw)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = cv2.resize(fr[:, :640], (360, 203)) if ok else np.zeros((203, 360, 3), np.uint8)
    r_old = cv2.resize(render(w_old), (270, 203))
    r_new = cv2.resize(render(w_new), (270, 203))
    row = np.hstack([cam, r_old, r_new])
    cv2.putText(row, "f%d  cam | old | new" % f, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    rows.append(row)
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont)
buf.tofile(os.path.join(OUT, "live_fix_compare.jpg"))
print("saved train_out/live_fix_compare.jpg")

# печать весов для pucker-кадра
k = int(np.argmin(np.abs(idx - 1732)))
raw = raw44(k)
w_old = np.clip(raw * G, 0, 2.0)
w_new = live_weights(raw)
for n in ['eyeBlinkLeft', 'eyeSquintLeft', 'eyeSquintRight', 'jawOpen', 'mouthPucker', 'mouthFunnel']:
    j = names.index(n)
    print("%-16s raw=%.3f old=%.3f new=%.3f" % (n, raw[j], w_old[j], w_new[j]))
