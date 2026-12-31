# -*- coding: utf-8 -*-
"""Проверка v3 весов: усиленная улыбка (+cheekSquint/dimple), грусть, jawOpen, pucker."""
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
G = fa.gains

# ---- предлагаемые веса v3
LIVE_AMP3 = {
    'browInnerUp': 2.4,
    'browOuterUpLeft': 1.7, 'browOuterUpRight': 1.7,
    'browDownLeft': 1.6, 'browDownRight': 1.6,
    'mouthSmileLeft': 2.4, 'mouthSmileRight': 2.4,
    'mouthFrownLeft': 5.5, 'mouthFrownRight': 5.5,
    'mouthDimpleLeft': 1.5, 'mouthDimpleRight': 1.5,
    'mouthUpperUpLeft': 1.0, 'mouthUpperUpRight': 1.0,
    'mouthLowerDownLeft': 1.4, 'mouthLowerDownRight': 1.4,
    'mouthPressLeft': 2.0, 'mouthPressRight': 2.0,
    'mouthShrugLower': 2.0,
}

def live_weights_v3(raw):
    w = np.zeros(44, np.float32)
    for j, n in enumerate(names):
        v = float(raw[j])
        if n in fa.LIVE_CAL:
            off, span = fa.LIVE_CAL[n]
            v = max(0.0, min(1.0, (v - off) / span))
        elif n in LIVE_AMP3:
            v = float(np.clip(v * LIVE_AMP3[n], 0.0, 2.4))
        else:
            v = float(np.clip(v * G[j], 0.0, 1.0))
        w[j] = v
    # синтез щёк/ямочек от улыбки
    for side in ('Left', 'Right'):
        sm = w[names.index('mouthSmile' + side)]
        w[names.index('cheekSquint' + side)] = max(w[names.index('cheekSquint' + side)], min(1.0, 0.8 * sm))
        w[names.index('mouthDimple' + side)] = max(w[names.index('mouthDimple' + side)], min(1.0, 0.5 * sm))
    # jawOpen: усиление ×2 и сильнее гасим при «трубочке»
    jp = names.index('mouthPucker'); jf = names.index('mouthFunnel'); jj = names.index('jawOpen')
    w[jj] = min(2.2, w[jj] * 2.0)
    puck = max(w[jp], 0.7 * w[jf])
    w[jj] *= (1.0 - 0.65 * puck)
    return w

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
    raw = raw44(k)
    w_cur = fa.live_weights(raw)
    w_v3 = live_weights_v3(raw)
    r_cur, Vc = render(w_cur)
    r_v3, Vn = render(w_v3)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:, :640]
    # кроп камеры вокруг лица
    camc = cv2.resize(cam[30:350, 200:480], (280, 320))
    # кропы рендера вокруг рта/глаз (область лица)
    r1 = cv2.resize(r_cur[30:350, 110:370], (280, 320))
    r2 = cv2.resize(r_v3[30:350, 110:370], (280, 320))
    row = np.hstack([camc, r1, r2])
    cv2.putText(row, "f%d %s cam|cur|v3" % (f, tag), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rows.append(row)
    print("f%d %s: cur smile=%.2f frown=%.2f jaw=%.2f | v3 smile=%.2f/%.2f frown=%.2f/%.2f browIn=%.2f jaw=%.2f" % (
        f, tag,
        w_cur[names.index('mouthSmileLeft')], w_cur[names.index('mouthFrownLeft')], w_cur[names.index('jawOpen')],
        w_v3[names.index('mouthSmileLeft')], w_v3[names.index('mouthSmileRight')],
        w_v3[names.index('mouthFrownLeft')], w_v3[names.index('mouthFrownRight')],
        w_v3[names.index('browInnerUp')], w_v3[names.index('jawOpen')]))
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode('.jpg', mont)
buf.tofile(os.path.join(OUT, "live4_v3_compare.jpg"))
print("saved")
