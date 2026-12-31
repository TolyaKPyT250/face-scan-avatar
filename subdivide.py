# -*- coding: utf-8 -*-
"""Loop subdivision на 1 уровень для меша лица (сохраняет исходные вершины в индексах 0..N-1)."""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
S = np.load(os.path.join(DATA_DIR, "shape.npz"))
V = S["V"].astype(np.float64)
TOPO = json.load(open(os.path.join(ROOT, "topology.json"), encoding="utf-8"))
tris = np.array(TOPO["tris"], np.int64)
N = len(V)

# --- рёбра и соседство
edge_map = {}
edge_opp = {}  # edge -> list of opposite vertices
for t in tris:
    a, b, c = t
    for u, v, o in ((a, b, c), (b, c, a), (c, a, b)):
        e = (min(u, v), max(u, v))
        if e not in edge_map:
            edge_map[e] = len(edge_map)
        edge_opp.setdefault(e, []).append(o)
E = list(edge_map.keys())
NE = len(E)
print("V, tris, edges:", N, len(tris), NE)

# --- новые вершины на рёбрах
VE = np.zeros((NE, 3))
is_boundary_edge = np.zeros(NE, bool)
nbrs = [[] for _ in range(N)]
bnbrs = [[] for _ in range(N)]
for ei, (a, b) in enumerate(E):
    opp = edge_opp[(a, b)]
    nbrs[a].append(b); nbrs[b].append(a)
    if len(opp) == 1:
        is_boundary_edge[ei] = True
        VE[ei] = 0.5 * (V[a] + V[b])
        bnbrs[a].append(b); bnbrs[b].append(a)
    else:
        VE[ei] = (3.0 / 8.0) * (V[a] + V[b]) + (1.0 / 8.0) * (V[opp[0]] + V[opp[1]])

# --- старые вершины
V_old = np.zeros_like(V)
for i in range(N):
    if len(bnbrs[i]) >= 2:  # граничная вершина
        V_old[i] = 0.75 * V[i] + 0.125 * (V[bnbrs[i][0]] + V[bnbrs[i][1]])
    else:
        n = len(nbrs[i])
        beta = (1.0 / n) * (5.0 / 8.0 - (3.0 / 8.0 + 0.25 * np.cos(2 * np.pi / n)) ** 2)
        V_old[i] = (1.0 - n * beta) * V[i] + beta * np.sum(V[nbrs[i]], axis=0)

V_new = np.vstack([V_old, VE])
print("V_new:", V_new.shape)

# --- новые треугольники
tris_new = []
for a, b, c in tris:
    mab = N + edge_map[(min(a, b), max(a, b))]
    mbc = N + edge_map[(min(b, c), max(b, c))]
    mca = N + edge_map[(min(c, a), max(c, a))]
    tris_new += [[a, mab, mca], [mab, b, mbc], [mca, mbc, c], [mab, mbc, mca]]
tris_new = np.array(tris_new, np.int64)
print("tris_new:", tris_new.shape)

# ориентация: средняя нормаль должна смотреть в +Z (лицо вперёд)
def face_normals(V, tris):
    n = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    return n

fn = face_normals(V_new, tris_new)
area = np.linalg.norm(fn, axis=1) + 1e-12
nz = (fn / area[:, None])[:, 2]
print("mean nz (before flip):", float((nz * area).sum() / area.sum()))
if (nz * area).sum() < 0:
    tris_new = tris_new[:, ::-1].copy()
    print("flipped to face +Z")

np.savez(os.path.join(DATA_DIR, "shape_sub.npz"), V=V_new.astype(np.float32), tris=tris_new.astype(np.int32),
         edge_map_keys=np.array(E, np.int32))
print("saved shape_sub.npz in", DATA_DIR)
