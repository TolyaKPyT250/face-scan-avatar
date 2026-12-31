# -*- coding: utf-8 -*-
import os, json
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
S = np.load(os.path.join(ROOT, "shape_sub.npz"))
V = S["V"].astype(np.float64)
TOPO = json.load(open(os.path.join(ROOT, "topology.json"), encoding="utf-8"))
for i in [0, 1, 2, 4, 5, 6, 9, 10, 13, 14, 17, 61, 291, 33, 133, 263, 362, 152, 234, 454, 168, 6, 197, 195, 98, 327, 48, 278, 70, 107, 46, 336, 300, 276, 105, 334, 50, 280, 425, 205, 118, 347]:
    print("%3d  x=%6.2f y=%6.2f z=%6.2f" % (i, *V[i]))
print("eyeL contour x:", np.round(V[TOPO["eyeL"], 0], 2))
print("eyeR contour x:", np.round(V[TOPO["eyeR"], 0], 2))
print("eyeL contour y range:", V[TOPO["eyeL"], 1].min(), V[TOPO["eyeL"], 1].max())
print("eyeR contour y range:", V[TOPO["eyeR"], 1].min(), V[TOPO["eyeR"], 1].max())
print("eyeL contour z range:", V[TOPO["eyeL"], 2].min(), V[TOPO["eyeL"], 2].max())
print("eyeR contour z range:", V[TOPO["eyeR"], 2].min(), V[TOPO["eyeR"], 2].max())
print("eyeL center:", V[TOPO["eyeL"]].mean(0), "eyeR center:", V[TOPO["eyeR"]].mean(0))
print("oval z:", np.round(V[TOPO["boundary"]][:, 2], 2))
