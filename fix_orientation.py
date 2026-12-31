# -*- coding: utf-8 -*-
"""Ориентация треугольников «наружу» от центра головы (устойчивее BFS для неориентируемых участков)."""
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
S = np.load(os.path.join(DATA_DIR, "shape_sub.npz"))
V = S["V"].astype(np.float64)
tris = S["tris"].astype(np.int64).copy()

def fnorm(tris, V):
    return np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])

cen = V[tris].mean(1)
n = fnorm(tris, V)
head_center = np.array([0.0, V[:, 1].mean() * 0.2, -1.0])
outward = np.einsum("ij,ij->i", n, cen - head_center) > 0
flip = ~outward
tris[flip] = tris[flip][:, ::-1]
n2 = fnorm(tris, V)
out2 = np.einsum("ij,ij->i", n2, cen - head_center) > 0
print("flipped %d of %d, outward now %.3f" % (flip.sum(), len(tris), out2.mean()))

np.savez(os.path.join(DATA_DIR, "shape_sub.npz"), V=V.astype(np.float32), tris=tris.astype(np.int32),
         edge_map_keys=S["edge_map_keys"])
print("saved shape_sub.npz in", DATA_DIR)
