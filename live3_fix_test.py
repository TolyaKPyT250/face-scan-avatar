# -*- coding: utf-8 -*-
"""Проверка поправленных живых весов: брови, улыбка, грусть."""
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
G = fa.gains

# амплификация слабых морфов в живом режиме (дельта мала в риге)
LIVE_AMP = {
    'browInnerUp': 1.9,
    'browOuterUpLeft': 1.7, 'browOuterUpRight': 1.7,
    'browDownLeft': 1.6, 'browDownRight': 1.6,
    'mouthSmileLeft': 1.0, 'mouthSmileRight': 1.0,
    'mouthFrownLeft': 2.6, 'mouthFrownRight': 2.6,
    'mouthDimpleLeft': 1.5, 'mouthDimpleRight': 1.5,
    'mouthUpperUpLeft': 1.0, 'mouthUpperUpRight': 1.0,
    'mouthLowerDownLeft': 1.0, 'mouthLowerDownRight': 1.0,
    'mouthPressLeft': 2.0, 'mouthPressRight': 2.0,
}


def live_weights_v2(raw):
    """Как fa.live_weights, но выражения лица (брови/рот) берутся из raw*AMP, не из gains."""
    w = np.zeros(44, np.float32)
    for j, n in enumerate(names):
        v = float(raw[j])
        if n in fa.LIVE_CAL:
            off, span = fa.LIVE_CAL[n]
            v = max(0.0, min(1.0, (v - off) / span))
        elif n in LIVE_AMP:
            v = float(np.clip(v * LIVE_AMP[n], 0.0, 1.8))
        else:
            v = float(np.clip(v * G[j], 0.0, 1.0))
        w[j] = v
    jp = names.index('mouthPucker'); jf = names.index('mouthFunnel'); jj = names.index('jawOpen')
    puck = max(w[jp], 0.7 * w[jf])
    w[jj] *= (1.0 - 0.25 * puck)
    return w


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


cap = cv2.VideoCapture(VIDEO)
rows = []
for f in (268, 2560, 2078, 2220, 1872):
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    w_old = fa.live_weights(raw)
    w_new = live_weights_v2(raw)
    ren_old = render(w_old)
    ren_new = render(w_new)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:, :640] if ok else np.zeros((360, 640, 3), np.uint8)
    cs = cv2.resize(cam, (420, 360))
    ro = cv2.resize(ren_old, (420, 360))
    rn = cv2.resize(ren_new, (420, 360))
    row = np.hstack([cs, ro, rn])
    cv2.putText(row, "f%d cam | current | v2" % f, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rows.append(row)
    print("f%d  " % f + "  ".join("%s=%.2f/%.2f" % (n, w_old[names.index(n)], w_new[names.index(n)]) for n in
          ['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'browDownLeft', 'browDownRight',
           'mouthSmileLeft', 'mouthSmileRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthPressLeft']))
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", mont)
buf.tofile(os.path.join(OUT, "live3_fix_compare.jpg"))
print("saved train_out/live3_fix_compare.jpg")
