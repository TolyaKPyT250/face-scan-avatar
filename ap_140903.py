# -*- coding: utf-8 -*-
"""Сколько глаза закрыты на кадре улыбки f860 (140903): разбор по векам и весам."""
import os
import numpy as np
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(ROOT, "train_out", "face_live_20261231_140903_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names
center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))  # для canvas 480x360 (internal=1)
loops = tr._get_eye_loops()


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


def aperture(w, canvas=(480, 360)):
    """доля видимого проёма глаза после рисования век в render_face (internal=1)."""
    W0, H0 = canvas
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    sc = ANCHOR[1] * (min(W0 / 480.0, H0 / 360.0))
    # scale берём как в render_face для internal=1: W0=480,H0=360 -> ANCHOR[1]
    p = np.stack([W0 / 2 + ANCHOR[1] * (V[:, 0] - center0[0]),
                  H0 / 2 - ANCHOR[1] * (V[:, 1] - center0[1])], 1)
    eye_m = {'blinkL': float(w[8]), 'blinkR': float(w[9]),
             'squintL': float(w[10]), 'squintR': float(w[11]),
             'wideL': float(w[12]), 'wideR': float(w[13])}
    res = []
    for k, side in enumerate(('L', 'R')):
        poly = np.round(p[loops[k]]).astype(np.int32)
        x0, x1 = int(poly[:, 0].min()), int(poly[:, 0].max())
        y0, y1 = int(poly[:, 1].min()), int(poly[:, 1].max())
        import cv2
        ap = np.zeros((H0, W0), np.uint8)
        cv2.fillPoly(ap, [poly], 1)
        xs = np.where(ap.any(0))[0]
        blink = eye_m['blink' + side]; squint = eye_m['squint' + side]
        lid_frac = min(1.0, blink * 1.05)
        sq_frac = min(0.45, squint * 0.35)
        total = 0.0; vis = 0.0
        for x in xs:
            col = np.where(ap[:, x])[0]
            if col.size < 2:
                continue
            top, bot = int(col.min()), int(col.max())
            span = bot - top
            nx = (x - (poly[:, 0].min() + poly[:, 0].max()) / 2) / max(1.0, (poly[:, 0].max() - poly[:, 0].min()) / 2)
            arc = max(0.0, 1.0 - nx * nx)
            dep = int(round(lid_frac * span * (0.55 + 0.45 * arc))) if lid_frac > 0 else 0
            dep = min(dep, span)
            dep2 = int(round(sq_frac * span * 0.6)) if sq_frac > 0 else 0
            covered = min(span, dep + dep2)
            total += span; vis += (span - covered)
        res.append(vis / max(1.0, total))
    return res


k = int(np.argmin(np.abs(idx - 860)))
w = fa.live_weights(raw44(k))
print("f860 live: blink %.2f/%.2f squint %.2f/%.2f" % (w[8], w[9], w[10], w[11]))
print("visible aperture f860:", aperture(w))
wz = np.zeros(44, np.float32)
print("visible aperture rest:", aperture(wz))
wt = w.copy(); wt[10] = 0; wt[11] = 0
print("no squint:", aperture(wt))
wt2 = w.copy(); wt2[10] = 0; wt2[11] = 0; wt2[8] = 0; wt2[9] = 0
print("no squint/blink:", aperture(wt2))

# симметрия улыбки: равняем L/R у пар
ws = w.copy()
for a, b in (('mouthSmileLeft', 'mouthSmileRight'), ('mouthUpperUpLeft', 'mouthUpperUpRight'),
             ('mouthLowerDownLeft', 'mouthLowerDownRight'), ('mouthStretchLeft', 'mouthStretchRight'),
             ('mouthPressLeft', 'mouthPressRight'), ('mouthDimpleLeft', 'mouthDimpleRight')):
    ia, ib = names.index(a), names.index(b)
    m = 0.5 * (w[ia] + w[ib]); ws[ia] = m; ws[ib] = m
V = tr.apply_morphs(tr.V_base, ws, tr.deltas)
p = np.stack([240 + ANCHOR[1] * (V[:, 0] - center0[0]),
              180 - ANCHOR[1] * (V[:, 1] - center0[1])], 1)
print("symmetrized corner y: %.1f / %.1f (diff %.1f)" % (p[61, 1], p[291, 1], p[291, 1] - p[61, 1]))
