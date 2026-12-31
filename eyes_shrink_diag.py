# -*- coding: utf-8 -*-
"""Диагностика «глаз-щелей» при улыбке: кто сжимает глазную щель (кадр 512 записи 010335)."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "face_live_20270101_010335_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names

k = int(np.argmin(np.abs(idx - 512)))
raw = np.zeros(44, np.float32)
for n in names:
    if n in bn:
        raw[names.index(n)] = float(bs[k, bn.index(n)])
w = fa.live_weights(raw)
print("live: blink %.2f/%.2f squint %.2f/%.2f wide %.2f/%.2f smile %.2f cheekSq %.2f/%.2f dimple %.2f/%.2f" % (
    w[8], w[9], w[10], w[11], w[12], w[13], w[names.index('mouthSmileLeft')],
    w[names.index('cheekSquintLeft')], w[names.index('cheekSquintRight')],
    w[names.index('mouthDimpleLeft')], w[names.index('mouthDimpleRight')]))

loops = tr._get_eye_loops()
center, scale = tr._anchor
W0, H0 = int(480 * 0.6), int(360 * 0.6)


def slit(wts, label):
    V = tr.apply_morphs(tr.V_base, wts, tr.deltas)
    xy = np.stack([W0 / 2 + scale * (V - center)[:, 0], H0 / 2 - scale * (V - center)[:, 1]], 1)
    hs = []
    for lp in loops:
        ys = xy[lp, 1]
        xs = xy[lp, 0]
        hs.append((ys.max() - ys.min(), xs.max() - xs.min()))
    print("%-28s slit h/w L=(%.1f, %.1f) R=(%.1f, %.1f)" % (label, hs[0][0], hs[0][1], hs[1][0], hs[1][1]))


slit(w, "live")
w2 = w.copy(); w2[names.index('cheekSquintLeft')] = 0; w2[names.index('cheekSquintRight')] = 0
slit(w2, "без cheekSquint")
w3 = w.copy(); w3[10] = 0; w3[11] = 0
slit(w3, "без eyeSquint")
w4 = w.copy()
for n in ('mouthSmileLeft', 'mouthSmileRight', 'cheekSquintLeft', 'cheekSquintRight',
          'mouthDimpleLeft', 'mouthDimpleRight', 'eyeSquintLeft', 'eyeSquintRight',
          'mouthUpperUpLeft', 'mouthUpperUpRight', 'mouthLowerDownLeft', 'mouthLowerDownRight'):
    if n in names:
        w4[names.index(n)] = 0
slit(w4, "без улыбки/щур/щёк")
slit(np.zeros(44, np.float32), "нейтраль")

# кто из морфов двигает петлю глаза: дельта на вершинах петель
print("--- дельты морфов на вершинах петли левого глаза (средн. |dy|, макс dy вверх(-)):")
allv = np.unique(np.concatenate(loops))
for j, n in enumerate(names):
    d = tr.deltas[j][allv]
    if np.abs(d).max() > 0.02:
        print("  %-22s max|d|=%.3f  mean_dy=%+.3f (вверх если <0)" % (n, np.abs(d).max(), d[:, 1].mean()))
# вклад каждого морфа в движение петель при live-весах
V0 = tr.V_base
print("--- вклад в сжатие щели (высота петли live vs без морфа):")
base = None
for nm in ('mouthSmileLeft', 'mouthSmileRight', 'cheekSquintLeft', 'cheekSquintRight',
           'mouthDimpleLeft', 'mouthDimpleRight', 'eyeSquintLeft', 'eyeSquintRight'):
    if nm not in names:
        continue
    wt = w.copy(); wt[names.index(nm)] = 0
    V = tr.apply_morphs(V0, wt, tr.deltas)
    xy = np.stack([W0 / 2 + scale * (V - center)[:, 0], H0 / 2 - scale * (V - center)[:, 1]], 1)
    h = [(xy[lp, 1].max() - xy[lp, 1].min()) for lp in loops]
    print("  без %-20s hL=%.2f hR=%.2f" % (nm, h[0], h[1]))
