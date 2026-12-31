# -*- coding: utf-8 -*-
"""Превью body_geo2.npz (скульпт тела) в 3 ракурсах."""
import sys, os
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_glb as rg
from softrender import vertex_normals
import gen_body2 as gb

if __name__ == "__main__":
    D = np.load(r"D:\face-scan\body_geo2.npz")
    V = D["V"].astype(np.float64); F = D["F"].astype(np.int64); Fm = D["Fmat"].astype(np.int64)
    parts = []
    for mi in range(4):
        fm = F[Fm == mi]
        if not len(fm):
            continue
        used = np.unique(fm)
        remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
        P = V[used]; tris = remap[fm]
        parts.append(dict(name=gb.MAT_NAMES[mi], P=P, tris=tris, Nrm=vertex_normals(P, tris),
                          uv=None, tex=None, color=np.array(gb.MAT_COLORS[mi], np.float32)))
    allp = np.vstack([p["P"] for p in parts])
    center = (allp.min(0) + allp.max(0)) / 2
    scale = 0.95 * 1100 / (allp.max(0) - allp.min(0)).max()
    imgs = []
    for yaw, pitch, nm in ((0, 0, "front"), (90, 0, "side"), (180, 0, "back"), (35, 0, "q")):
        img = rg.render_parts(parts, 420, 1100, yaw, pitch, center=center, scale=scale)
        cv2.putText(img, nm, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        imgs.append(img)
    out = r"D:\face-scan\train_out\body2_preview.jpg"
    cv2.imencode(".jpg", np.hstack(imgs), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(out)
    print("saved", out)
