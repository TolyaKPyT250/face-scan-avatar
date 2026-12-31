# -*- coding: utf-8 -*-
"""Смотрю, что нарисовало обучение: T (цель) vs D (обученные складки) и лицо модели."""
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_wrin as tw
import train_refs as tr

frames = tw.prepare_probe()
print("frames", len(frames))
par = dict(tr.WRIN_PARAMS)
L, maps = tw.loss(par, frames, with_maps=True)
print("loss learned = %.5f" % L)
for k, v in par.items():
    print("  %-8s %.4f" % (k, v))
for i, fr in enumerate(frames[:4]):
    T = fr["T"]; m = fr["mask"] > 0.5; D = maps[i]
    print("f%d sm=%.2f  T: mean %.4f p95 %.4f max %.4f | D: mean %.4f p95 %.4f max %.4f" % (
        fr["f"], fr["wrin"]["smileL"], T[m].mean(), np.percentile(T[m], 95), T[m].max(),
        D[m].mean(), np.percentile(D[m], 95), D[m].max()))
# визуализация
rows = []
for i in (3, 1):
    fr = frames[i]; T = fr["T"]; m = fr["mask"] > 0.5; D = maps[i]
    mx = max(0.08, float(np.percentile(T[m], 95)))
    tv = (cv2.applyColorMap((np.clip(T / mx, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO) * m[..., None]).astype(np.uint8)
    dv = (cv2.applyColorMap((np.clip(D / mx, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO) * m[..., None]).astype(np.uint8)
    al = fr["al"].copy(); al[~m] = (al[~m] * 0.4).astype(np.uint8)
    row = np.hstack([al, tv, dv])
    row = cv2.resize(row, (0, 0), fx=2.2, fy=2.2, interpolation=cv2.INTER_NEAREST)
    cv2.putText(row, "f%d sm %.2f  cam | T | D (learned)" % (fr["f"], fr["wrin"]["smileL"]), (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    rows.append(row)
mont = np.vstack(rows)
cv2.imencode(".png", mont)[1].tofile(os.path.join(tw.OUT, "wrin_learned_check.png"))
print("saved train_out/wrin_learned_check.png", mont.shape)
