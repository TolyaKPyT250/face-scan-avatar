# -*- coding: utf-8 -*-
"""Эксперимент с функцией потерь: старые ручные параметры против обученных.
Считает relMSE и косинусную близость (D к T) и подсказывает, какая цель лучше."""
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_wrin as tw
import train_refs as tr

frames = tw.prepare_probe()
OLD = dict(tr.WRIN_DEFAULTS)
NEW = dict(tr.WRIN_PARAMS)
print("frames", len(frames))


def metrics(par, label):
    rmse = 0.0; cos = 0.0
    for fr in frames:
        D = tw.darkening(fr["xy"], fr["wrin"], par)
        T = fr["T"]; m = fr["mask"]
        rmse += float((m * (D - T) ** 2).sum()) / (float((m * T * T).sum()) + 1e-8)
        a = (m * D).ravel(); b = (m * T).ravel()
        cos += float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
    n = len(frames)
    print("%-10s relMSE=%.4f  cos=%.3f  (1-cos=%.3f)" % (label, rmse / n, cos / n, 1 - cos / n))


metrics(OLD, "OLD")
metrics(NEW, "LEARNED")
# что даёт T в среднем: доля ярких пикселей
for fr in frames[:3]:
    T = fr["T"]; m = fr["mask"] > 0.5
    print("f%d T in mask: p50=%.3f p75=%.3f p90=%.3f p95=%.3f max=%.3f  frac>0.05=%.2f" % (
        fr["f"], *np.percentile(T[m], [50, 75, 90, 95]), T[m].max(), float((T[m] > 0.05).mean())))
