# -*- coding: utf-8 -*-
"""Отладка цели: выровненный кадр улыбки, карта впадин и текущая кривая складки поверх."""
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_wrin as tw
import train_refs as tr
import facelive_app as fa

ROOT = tw.ROOT; OUT = tw.OUT
W0, H0 = tw.W0, tw.H0
det = tw._mp_detector()
D = np.load(os.path.join(OUT, "face_live_20270101_010335_bs.npz"))
idx = D["idx"]; BS = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names
tw.ANCH = [33, 263, 133, 362, 159, 145, 168, 6, 4, 1, 10]


def raw_k(f):
    k = int(np.argmin(np.abs(idx - f)))
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(BS[k, bn.index(n)])
    return k, w


def cur_pts(xy, par):
    side = -1; a = xy[129].astype(float); b = xy[61].astype(float)
    span = max(1e-6, float(np.hypot(*(b - a))))
    p0 = a + np.array([side * par["k0x"] * span, par["k0y"] * span])
    c1 = a + np.array([side * par["k1x"] * span, par["k1y"] * span])
    c2 = b + np.array([side * par["k2x"] * span, par["k2y"] * span])
    p3 = b + np.array([side * par["k3x"] * span, par["k3y"] * span])
    t = np.linspace(0, 1, 32)[:, None]
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * p3)


par = dict(tr.WRIN_PARAMS)
cap = cv2.VideoCapture(os.path.join(ROOT, "recordings", "face_live_20270101_010335.mp4"))
tiles = []
for f in (588, 644):
    k, raw = raw_k(f)
    w = fa.live_weights(raw)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read()
    cam = fr[:360, :640]
    lm = tw.detect_lm(det, cam)
    xy = tw.model_xy(w)
    al, err = tw.align_to_model(cam, lm, xy)
    print("f%d err=%.2f" % (f, err))
    g = cv2.cvtColor(al, cv2.COLOR_BGR2GRAY)
    val = tw.valley(g)
    m = tw.fold_mask(xy)
    # карта впадин только в маске полосы
    vv = np.clip(val / 0.12, 0, 1) * (m > 0.5)
    heat = cv2.applyColorMap((vv * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    # выровненный кадр с наложенной текущей кривой и лэндмарками
    al2 = al.copy()
    pts = cur_pts(xy, par)
    pts_r = cur_pts(xy * np.array([1, 1]), par)  # левая сторона (129/61)
    for i in range(31):
        cv2.line(al2, tuple(np.round(pts_r[i]).astype(int)), tuple(np.round(pts_r[i + 1]).astype(int)), (0, 0, 255), 1, cv2.LINE_AA)
    # правая сторона: зеркалим по x относительно середины 129/358
    midx = 0.5 * (xy[129][0] + xy[358][0])
    pr = pts.copy(); pr[:, 0] = 2 * midx - pr[:, 0]
    for i in range(31):
        cv2.line(al2, tuple(np.round(pr[i]).astype(int)), tuple(np.round(pr[i + 1]).astype(int)), (0, 0, 255), 1, cv2.LINE_AA)
    for lm_i in (129, 61, 358, 291):
        p = xy[lm_i]
        cv2.circle(al2, (int(round(p[0])), int(round(p[1]))), 2, (0, 255, 255), -1)
    row = np.hstack([al2, heat])
    row = cv2.resize(row, (0, 0), fx=2.2, fy=2.2, interpolation=cv2.INTER_NEAREST)
    cv2.putText(row, "f%d aligned+curve | valley heat in mask" % f, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    tiles.append(row)
cap.release()
mont = np.vstack(tiles)
cv2.imencode(".png", mont)[1].tofile(os.path.join(OUT, "wrin_target_dbg.png"))
print("saved wrin_target_dbg.png", mont.shape)
