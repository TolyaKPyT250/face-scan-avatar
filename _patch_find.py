# -*- coding: utf-8 -*-
"""Подбор однородного участка текстуры кожи под цвет кромки лица (для затылка/шеи)."""
import os
import numpy as np
import cv2

D = r"D:\face-scan\profiles\Толик (основное)"
S = np.load(os.path.join(D, "shape_sub.npz"))
V = S["V"].astype(np.float64); tris = S["tris"].astype(np.int64)
uv = np.load(os.path.join(D, "uv_data.npz"))["uv"].astype(np.float64)
img = cv2.imdecode(np.fromfile(os.path.join(D, "face_albedo_v2.png"), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
H, W = img.shape[:2]

E = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
Es = np.sort(E, axis=1); u, c = np.unique(Es, axis=0, return_counts=True)
adj = {}
for a, b in u[c == 1]:
    adj.setdefault(int(a), []).append(int(b)); adj.setdefault(int(b), []).append(int(a))
seen = set(); loops = []
for s in adj:
    if s in seen: continue
    lp = [s]; seen.add(s); cur = s; prev = None
    while True:
        nx = [x for x in adj[cur] if x != prev and x not in seen]
        if not nx: break
        prev, cur = cur, nx[0]; lp.append(cur); seen.add(cur)
    loops.append(np.array(lp))
rim = max(loops, key=len)
# sample the texture at rim uv (exclude dark hair pixels)
px = np.clip((uv[rim, 0] * W).astype(int), 0, W - 1)
py = np.clip((uv[rim, 1] * H).astype(int), 0, H - 1)
cols = img[py, px]  # BGR
gr = cols.mean(1)
good = gr > np.percentile(gr, 40)
col_mean = cols[good].mean(0)
print("rim uv color (BGR):", np.round(col_mean, 1), "n good", good.sum(), "/", len(rim))

# search uniform skin patch
blur = cv2.blur(img, (25, 25))
bsq = cv2.blur(img * img, (25, 25))
var = bsq - blur * blur
score = ((blur - col_mean) ** 2).sum(-1) + 0.8 * var.sum(-1)
# limits: inside face area
u0, u1, v0, v1 = 0.22, 0.78, 0.25, 0.75
best = None
for v in np.linspace(v0, v1, 26):
    for uu in np.linspace(u0, u1, 26):
        x = int(uu * W); y = int(v * H)
        sc = score[y, x]
        if best is None or sc < best[0]:
            best = (sc, uu, v, blur[y, x])
print("best patch uv=(%.3f,%.3f) score=%.1f color BGR=%s" % (best[1], best[2], best[0], np.round(best[3], 1)))
