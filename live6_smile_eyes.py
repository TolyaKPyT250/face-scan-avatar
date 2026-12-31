# -*- coding: utf-8 -*-
"""Разбор улыбки из записи 094448: глаза-щели — от чего закрываются."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_094448.mp4")
D = np.load(os.path.join(OUT, "face_live_20261231_094448_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names

center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))

def proj(V):
    return np.stack([240 + ANCHOR[1] * (V[:, 0] - center0[0]),
                     180 - ANCHOR[1] * (V[:, 1] - center0[1])], 1)

def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w

def render(w, eye_m_override=None):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    eye_m = {'blinkL': float(w[8]), 'blinkR': float(w[9]),
             'squintL': float(w[10]), 'squintR': float(w[11]),
             'wideL': float(w[12]), 'wideR': float(w[13])}
    if eye_m_override:
        eye_m.update(eye_m_override)
    wrin_d = {'smileL': float(w[names.index('mouthSmileLeft')]),
              'smileR': float(w[names.index('mouthSmileRight')]),
              'wideL': float(w[12]), 'wideR': float(w[13]),
              'squintL': float(w[10]), 'squintR': float(w[11])}
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=1.0, anchor=ANCHOR, eye_m=eye_m, wrin=wrin_d)
    return ren, V

loops = tr._get_eye_loops()

def eye_h(V):
    p = proj(V)
    return [float(p[lp, 1].max() - p[lp, 1].min()) for lp in loops]

f = 2290
k = int(np.argmin(np.abs(idx - f)))
raw = raw44(k)
w = fa.live_weights(raw)
print("f%d raw eye: blinkL=%.3f blinkR=%.3f squintL=%.3f squintR=%.3f wideL=%.3f wideR=%.3f" % (
    f, raw[8], raw[9], raw[10], raw[11], raw[12], raw[13]))
print("f%d live w: blinkL=%.3f blinkR=%.3f squintL=%.3f squintR=%.3f wideL=%.3f wideR=%.3f" % (
    f, w[8], w[9], w[10], w[11], w[12], w[13]))
print("live smile=%.2f cheekSquint=%.2f/%.2f dimple=%.2f/%.2f" % (
    w[names.index('mouthSmileLeft')], w[names.index('cheekSquintLeft')], w[names.index('cheekSquintRight')],
    w[names.index('mouthDimpleLeft')], w[names.index('mouthDimpleRight')]))

print("eye aperture height base: %.1f / %.1f px" % tuple(eye_h(tr.V_base)))
print("eye aperture height live weights: %.1f / %.1f px" % tuple(eye_h(tr.apply_morphs(tr.V_base, w, tr.deltas))))

for nm in ['eyeBlinkLeft', 'eyeBlinkRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight',
           'cheekSquintLeft', 'cheekSquintRight', 'mouthSmileLeft', 'mouthSmileRight']:
    ww = w.copy(); ww[names.index(nm)] = 0.0
    h = eye_h(tr.apply_morphs(tr.V_base, ww, tr.deltas))
    print("without %-16s: %.1f / %.1f px" % (nm, h[0], h[1]))

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, f)
ok, fr = cap.read()
cap.release()
ren, _ = render(w)
ren2, _ = render(w, eye_m_override={'blinkL': 0.0, 'blinkR': 0.0, 'squintL': 0.0, 'squintR': 0.0})
tiles = [
    cv2.resize(fr[20:340, 180:480], (300, 320)),
    cv2.resize(fr[20:340, 640 + 110:640 + 370], (300, 320)),
    cv2.resize(ren[20:340, 110:370], (300, 320)),
    cv2.resize(ren2[20:340, 110:370], (300, 320)),
]
row = np.hstack(tiles)
cv2.putText(row, "f%d cam|video|cur|no-eye_m" % f, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
ok, buf = cv2.imencode('.jpg', row)
buf.tofile(os.path.join(OUT, "live6_smile_eyes.jpg"))
print("saved train_out/live6_smile_eyes.jpg")
