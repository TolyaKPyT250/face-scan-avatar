# -*- coding: utf-8 -*-
"""Разбор улыбки в новой записи 140903: веса, глаза, уголки."""
import os
import numpy as np
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(ROOT, "train_out", "face_live_20261231_140903_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names

center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))


def proj(V, W0=288, H0=216):
    # рендер идёт с internal=0.6 (288x216) и anchor от rest-pose 480x360
    return np.stack([W0 / 2 + ANCHOR[1] * (V[:, 0] - center0[0]),
                     H0 / 2 - ANCHOR[1] * (V[:, 1] - center0[1])], 1)


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


loops = tr._get_eye_loops()

def eye_h(V):
    p = proj(V)
    return [float(p[lp, 1].max() - p[lp, 1].min()) for lp in loops]

V0 = tr.apply_morphs(tr.V_base, np.zeros(44, np.float32), tr.deltas)
print("rest eye_h: %.1f / %.1f" % tuple(eye_h(V0)))

for f in (860, 878, 314, 862):
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    w = fa.live_weights(raw)
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    h = eye_h(V)
    p = proj(V)
    print("f%d raw: smileL=%.2f smileR=%.2f eyeSqL=%.2f eyeSqR=%.2f blinkL=%.2f blinkR=%.2f eyeWideL=%.2f eyeWideR=%.2f" % (
        f, raw[names.index('mouthSmileLeft')], raw[names.index('mouthSmileRight')],
        raw[names.index('eyeSquintLeft')], raw[names.index('eyeSquintRight')],
        raw[names.index('eyeBlinkLeft')], raw[names.index('eyeBlinkRight')],
        raw[names.index('eyeWideLeft')], raw[names.index('eyeWideRight')]))
    print("    live: smileL=%.2f smileR=%.2f dimpleL=%.2f dimpleR=%.2f cheekL=%.2f cheekR=%.2f squintL=%.2f squintR=%.2f blinkL=%.2f blinkR=%.2f wideL=%.2f wideR=%.2f" % (
        w[names.index('mouthSmileLeft')], w[names.index('mouthSmileRight')],
        w[names.index('mouthDimpleLeft')], w[names.index('mouthDimpleRight')],
        w[names.index('cheekSquintLeft')], w[names.index('cheekSquintRight')],
        w[10], w[11], w[8], w[9], w[12], w[13]))
    print("    eye_h: %.1f / %.1f | corners y: %.1f / %.1f center y: %.1f" % (
        h[0], h[1], p[61, 1], p[291, 1], (p[13, 1] + p[14, 1]) / 2))
    print("    top weights:", sorted([(round(float(v), 2), names[j]) for j, v in enumerate(w) if v > 0.15], reverse=True))
