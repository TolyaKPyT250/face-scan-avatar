# -*- coding: utf-8 -*-
"""Понимаю, почему на кадре 616 (улыбка+брови) глаз выглядит щелью:
считаю маски видимости глазного яблока live vs нейтраль."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa
from softrender import rasterize, vertex_normals

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "face_live_20270101_010335_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names


def raw44(f):
    k = int(np.argmin(np.abs(idx - f)))
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


def eye_masks(w, label):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    center, scale = tr._anchor
    W0, H0 = int(480 * 0.6), int(360 * 0.6)
    xy = np.stack([W0 / 2 + scale * (V - center)[:, 0], H0 / 2 - scale * (V - center)[:, 1]], 1)
    depth = -(V - center)[:, 2]
    vn = vertex_normals(V, tr.tris)
    abuf, zbuf, mask = rasterize(xy, depth, vn, tr.tris, W0, H0)
    loops = tr._get_eye_loops()
    out = {}
    for k, (ve, vf, vu) in enumerate(zip((tr._eyeL_v, tr._eyeR_v), (tr._eyeL_f, tr._eyeR_f),
                                          (tr._eyeL_uv, tr._eyeR_uv))):
        Vc2 = (ve - center)
        xy2 = np.stack([W0 / 2 + scale * Vc2[:, 0], H0 / 2 - scale * Vc2[:, 1]], 1)
        d2 = -Vc2[:, 2]
        n2 = vertex_normals(ve, vf)
        ab2, zb2, m2 = rasterize(xy2, d2, n2, vf, W0, H0)
        ap = np.zeros((H0, W0), np.uint8)
        cv2.fillPoly(ap, [np.round(xy[loops[k]]).astype(np.int32)], 1)
        apb = ap.astype(bool)
        vis = m2 & (zb2 < zbuf) & apb
        print("%s eye%d: apb=%d m2&apb=%d vis=%d  (zb fail=%d)" % (
            label, k, int(apb.sum()), int((m2 & apb).sum()), int(vis.sum()),
            int((m2 & apb & ~(zb2 < zbuf)).sum())))
        out[k] = (apb, m2, vis)
    return out


wl = fa.live_weights(raw44(616))
mL = eye_masks(wl, "f616 ")
mN = eye_masks(np.zeros(44, np.float32), "neutr")
# где живой vis не совпадает с нейтральным
for k in (0, 1):
    aL = mL[k][2]; aN = mN[k][2]
    print("eye%d vis live=%d neutral=%d onlyNeutral=%d onlyLive=%d" % (
        k, int(aL.sum()), int(aN.sum()), int((aN & ~aL).sum()), int((aL & ~aN).sum())))
