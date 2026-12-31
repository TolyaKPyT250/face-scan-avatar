# -*- coding: utf-8 -*-
"""Отладка выравнивания и цели: один кадр улыбки и нейтраль, крупно."""
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_wrin as tw

ROOT = tw.ROOT
OUT = tw.OUT
det = tw._mp_detector()
D = np.load(os.path.join(OUT, "face_live_20270101_010335_bs.npz"))
idx = D["idx"]; BS = D["bs"]; bn = [str(x) for x in D["bs_names"]]
import train_refs as tr
import facelive_app as fa
names = tr.names


def raw_k(f):
    k = int(np.argmin(np.abs(idx - f)))
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(BS[k, bn.index(n)])
    return k, w


cap = cv2.VideoCapture(os.path.join(ROOT, "recordings", "face_live_20270101_010335.mp4"))
tiles = []
for f, label in ((588, "smile1.8"), (46, "neutral")):
    k, raw = raw_k(f)
    w = fa.live_weights(raw)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = fr[:360, :640]
    lm_cam = tw.detect_lm(det, cam)
    xy = tw.model_xy(w)
    A = np.array(tw.ANCH)
    P = xy[A]; Q = lm_cam[A]
    M, inl = cv2.estimateAffinePartial2D(P, Q, method=cv2.LMEDS)
    pred = P @ M[:, :2].T + M[:, 2]
    errs = np.sqrt(((pred - Q) ** 2).sum(1))
    print(label, "f%d err=%.2f" % (f, np.sqrt((errs ** 2).mean())), "per-anchor:", np.round(errs, 1).tolist())
    print("   anchors:", A.tolist())
    al, err = tw.align_to_model(cam, lm_cam, xy)
    print("   align_to_model err=%.2f" % err)
    tiles.append((label, al, xy, w))
cap.release()
vis = []
for label, al, xy, w in tiles:
    wa = cv2.cvtColor(al, cv2.COLOR_BGR2GRAY)
    v = tw.valley(wa)
    g8 = cv2.cvtColor(al, cv2.COLOR_BGR2GRAY)
    z = cv2.resize(g8, (0, 0), fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC)
    z3 = cv2.cvtColor(z, cv2.COLOR_GRAY2BGR)
    cv2.putText(z3, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    vis.append(z3)
# T = улыбка - нейтраль
T = np.clip(tiles[0][1].astype(np.float32).mean(2)/255 - tiles[1][1].astype(np.float32).mean(2)/255, -1, 1)
T = np.abs(T)
Tv = np.clip(T / 0.10, 0, 1)
tvis = cv2.applyColorMap((Tv * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
tvis = cv2.resize(tvis, (0, 0), fx=2.4, fy=2.4, interpolation=cv2.INTER_NEAREST)
cv2.putText(tvis, "|smile-neutral| bright grayscale", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
vis.append(tvis)
mont = np.hstack(vis)
cv2.imencode(".png", mont)[1].tofile(os.path.join(OUT, "wrin_probe_dbg.png"))
print("saved wrin_probe_dbg.png", mont.shape)
