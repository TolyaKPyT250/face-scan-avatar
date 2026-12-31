# -*- coding: utf-8 -*-
"""Проверка v2: крупные планы рта (улыбка/грусть) и бровей + численный сдвиг."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "live_bs3.npz"))
idx = D["idx"]; bs = D["bs"]; bs_names = [str(x) for x in D["bs_names"]]
names = tr.names
G = fa.gains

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
    return ren, V

def proj(V):
    center, scale = tr._anchor
    return np.stack([240 + scale * (V[:, 0] - center[0]), 180 - scale * (V[:, 1] - center[1])], 1)

rows = []
for f, tag, verts in ((268, "smile", [61, 291, 13, 14]), (2560, "sad", [61, 291, 13, 14]),
                      (2078, "brows", [1513, 259, 698])):
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    w_old = fa.live_weights(raw)
    w_new = live_weights_v2(raw)
    r_old, V_old = render(w_old)
    r_new, V_new = render(w_new)
    p_old = proj(V_old); p_new = proj(V_new)
    # кроп по ключевым вершинам с запасом
    pts = np.vstack([p_old[verts], p_new[verts]])
    x0 = int(max(0, pts[:, 0].min() - 60)); x1 = int(min(480, pts[:, 0].max() + 60))
    y0 = int(max(0, pts[:, 1].min() - 55)); y1 = int(min(360, pts[:, 1].max() + 55))
    co = cv2.resize(r_old[y0:y1, x0:x1], (420, 320))
    cn = cv2.resize(r_new[y0:y1, x0:x1], (420, 320))
    row = np.hstack([co, cn])
    cv2.putText(row, "f%d %s current | v2" % (f, tag), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rows.append(row)
    dy = (p_new[verts] - p_old[verts])
    print("f%d %s moved px (new-old):" % (f, tag), [(int(v), round(float(d[0]), 1), round(float(d[1]), 1)) for v, d in zip(verts, dy)])
m = np.vstack(rows)
ok, buf = cv2.imencode(".jpg", m)
buf.tofile(os.path.join(OUT, "live3_fix_verify.jpg"))
print("saved")

# заодно величина дельты cheekSquint
for n in ['cheekSquintLeft', 'cheekSquintRight', 'mouthDimpleLeft']:
    d = tr.deltas[names.index(n)]
    print(n, "max delta", round(float(np.linalg.norm(d, axis=1).max()), 3))
