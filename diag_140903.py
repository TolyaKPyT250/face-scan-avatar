# -*- coding: utf-8 -*-
"""Диагностика кривизны улыбки и закрытых глаз на f860 (140903)."""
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
loops = tr._get_eye_loops()


def proj(V, W0=480, H0=360):
    return np.stack([W0 / 2 + ANCHOR[1] * (V[:, 0] - center0[0]),
                     H0 / 2 - ANCHOR[1] * (V[:, 1] - center0[1])], 1)


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


k = int(np.argmin(np.abs(idx - 860)))
raw = raw44(k)
w = fa.live_weights(raw)

print("raw asym pairs:")
for a, b in (('mouthSmileLeft', 'mouthSmileRight'), ('mouthUpperUpLeft', 'mouthUpperUpRight'),
             ('mouthLowerDownLeft', 'mouthLowerDownRight'), ('mouthStretchLeft', 'mouthStretchRight'),
             ('mouthPressLeft', 'mouthPressRight'), ('mouthDimpleLeft', 'mouthDimpleRight'),
             ('eyeSquintLeft', 'eyeSquintRight'), ('eyeBlinkLeft', 'eyeBlinkRight'),
             ('browOuterUpLeft', 'browOuterUpRight'), ('browDownLeft', 'browDownRight'),
             ('noseSneerLeft', 'noseSneerRight'), ('cheekSquintLeft', 'cheekSquintRight')):
    print("  %-22s raw %.3f | %-22s raw %.3f   live %.3f / %.3f" % (
        a, raw[names.index(a)], b, raw[names.index(b)],
        w[names.index(a)], w[names.index(b)]))


def geom(V):
    p = proj(V)
    return dict(c61=float(p[61, 1]), c291=float(p[291, 1]), cy=float((p[13, 1] + p[14, 1]) / 2),
                eh=[float(p[lp, 1].max() - p[lp, 1].min()) for lp in loops])


def render_with(wtest, tag):
    V = tr.apply_morphs(tr.V_base, wtest, tr.deltas)
    g = geom(V)
    print("%-28s corner61=%.1f corner291=%.1f (diff %.1f) center=%.1f | eye_h %.1f / %.1f" % (
        tag, g["c61"], g["c291"], g["c291"] - g["c61"], g["cy"], g["eh"][0], g["eh"][1]))


render_with(w, "all live")
# по очереди выключаем асимметричные добавки
for nm in ('mouthUpperUpLeft', 'mouthUpperUpRight', 'mouthLowerDownLeft', 'mouthLowerDownRight',
           'mouthStretchLeft', 'mouthStretchRight', 'mouthPressLeft', 'mouthPressRight',
           'jawOpen', 'mouthDimpleLeft', 'mouthDimpleRight'):
    wt = w.copy(); wt[names.index(nm)] = 0.0
    render_with(wt, "-" + nm)

# симметричная версия: усредняем пары
ws = w.copy()
for a, b in (('mouthUpperUpLeft', 'mouthUpperUpRight'), ('mouthLowerDownLeft', 'mouthLowerDownRight'),
             ('mouthStretchLeft', 'mouthStretchRight'), ('mouthPressLeft', 'mouthPressRight'),
             ('mouthDimpleLeft', 'mouthDimpleRight'), ('eyeSquintLeft', 'eyeSquintRight'),
             ('eyeBlinkLeft', 'eyeBlinkRight'), ('browOuterUpLeft', 'browOuterUpRight')):
    ia, ib = names.index(a), names.index(b)
    m = 0.5 * (w[ia] + w[ib]); ws[ia] = m; ws[ib] = m
render_with(ws, "symmetrized pairs")

# без squint/blink вообще (что будет с глазами)
we = ws.copy()
for nm in ('eyeSquintLeft', 'eyeSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight'):
    we[names.index(nm)] = 0.0
render_with(we, "symm + no squint/blink")
