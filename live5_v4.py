# -*- coding: utf-8 -*-
"""v4: ещё сильнее улыбка/грусть/челюсть/брови. Сравнение cur vs v4 на кадрах 093845."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_093845.mp4")
D = np.load(os.path.join(OUT, "face_live_20261231_093845_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names
G = fa.gains

AMP4 = {
    'browInnerUp': 3.6,
    'browOuterUpLeft': 2.8, 'browOuterUpRight': 2.8,
    'browDownLeft': 2.4, 'browDownRight': 2.4,
    'mouthSmileLeft': 4.0, 'mouthSmileRight': 4.0,
    'mouthFrownLeft': 11.0, 'mouthFrownRight': 11.0,
    'mouthDimpleLeft': 2.0, 'mouthDimpleRight': 2.0,
    'mouthUpperUpLeft': 1.5, 'mouthUpperUpRight': 1.5,
    'mouthLowerDownLeft': 1.8, 'mouthLowerDownRight': 1.8,
    'mouthPressLeft': 2.0, 'mouthPressRight': 2.0,
    'mouthShrugLower': 2.0,
}

def live_weights_v4(raw):
    w = np.zeros(44, np.float32)
    for j, n in enumerate(names):
        v = float(raw[j])
        if n in fa.LIVE_CAL:
            off, span = fa.LIVE_CAL[n]
            v = max(0.0, min(1.0, (v - off) / span))
        elif n in AMP4:
            v = float(np.clip(v * AMP4[n], 0.0, 4.5))
        else:
            v = float(np.clip(v * G[j], 0.0, 1.0))
        w[j] = v
    for side in ('Left', 'Right'):
        s_i = names.index('mouthSmile' + side); c_i = names.index('cheekSquint' + side); d_i = names.index('mouthDimple' + side)
        sm = w[s_i]
        w[c_i] = max(w[c_i], min(1.0, 0.8 * sm))
        w[d_i] = max(w[d_i], min(1.0, 0.5 * sm))
    jp = names.index('mouthPucker'); jf = names.index('mouthFunnel'); jj = names.index('jawOpen')
    w[jj] = min(3.6, w[jj] * 3.2)
    puck = max(w[jp], 0.7 * w[jf])
    decay = min(1.0, max(0.0, (puck - 0.5) * 2.0))
    w[jj] *= (1.0 - 0.65 * decay)
    return w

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
    wrin = {'smileL': float(np.clip(w[names.index('mouthSmileLeft')], 0, 1.5)),
            'smileR': float(np.clip(w[names.index('mouthSmileRight')], 0, 1.5)),
            'wideL': float(w[12]), 'wideR': float(w[13]),
            'squintL': float(w[10]), 'squintR': float(w[11])}
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=1.0, anchor=ANCHOR, eye_m=eye_m, wrin=wrin)
    return ren

cap = cv2.VideoCapture(VIDEO)
rows = []
for f, tag in ((242, 'smile'), (498, 'sad'), (1288, 'jaw'), (1186, 'brows'), (36, 'browOuter')):
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    wc = fa.live_weights(raw)
    w4 = live_weights_v4(raw)
    rc = render(wc); r4 = render(w4)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = cv2.resize(fr[20:340, 180:480], (300, 320))
    mod = cv2.resize(fr[20:340, 640 + 110:640 + 370], (300, 320))
    rcc = cv2.resize(rc[20:340, 110:370], (300, 320))
    r4c = cv2.resize(r4[20:340, 110:370], (300, 320))
    row = np.hstack([cam, mod, rcc, r4c])
    cv2.putText(row, "f%d %s cam|video|cur|v4" % (f, tag), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rows.append(row)
    print("f%d %s live_cur smile=%.2f frown=%.2f jaw=%.2f browIn=%.2f | v4 smile=%.2f frown=%.2f jaw=%.2f browIn=%.2f browOut=%.2f" % (
        f, tag, wc[names.index('mouthSmileLeft')], wc[names.index('mouthFrownLeft')], wc[names.index('jawOpen')], wc[names.index('browInnerUp')],
        w4[names.index('mouthSmileLeft')], w4[names.index('mouthFrownLeft')], w4[names.index('jawOpen')], w4[names.index('browInnerUp')], w4[names.index('browOuterUpLeft')]))
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode('.jpg', mont)
buf.tofile(os.path.join(OUT, "live5_v4_compare.jpg"))
print("saved")
