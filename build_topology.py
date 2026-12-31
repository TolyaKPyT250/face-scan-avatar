# -*- coding: utf-8 -*-
"""Извлекает треугольную топологию из рёбер MediaPipe FACEMESH_TESSELATION и проверяет глаза."""
import os, json
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import FACEMESH_TESSELATION
from mediapipe.python.solutions.face_mesh_connections import FACEMESH_LEFT_EYE, FACEMESH_RIGHT_EYE, FACEMESH_FACE_OVAL, FACEMESH_LIPS

ROOT = os.path.dirname(os.path.abspath(__file__))
edges = set()
for a, b in FACEMESH_TESSELATION:
    edges.add((min(a, b), max(a, b)))
print("tessellation edges:", len(edges))

# собираем треугольники как клики в графе рёбер
adj = {}
for a, b in edges:
    adj.setdefault(a, set()).add(b)
    adj.setdefault(b, set()).add(a)

tris = set()
for (a, b) in edges:
    common = adj[a] & adj[b]
    for c in common:
        t = tuple(sorted((a, b, c)))
        tris.add(t)
tris = sorted(tris)
print("triangles:", len(tris))

# вершины границы (ребро принадлежит только одному треугольнику)
from collections import defaultdict
ec = defaultdict(int)
for t in tris:
    for e in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
        ec[tuple(sorted(e))] += 1
boundary = sorted({v for e, c in ec.items() if c == 1 for v in e})
print("boundary verts:", len(boundary), boundary[:20], "...")
oval = sorted({v for e in FACEMESH_FACE_OVAL for v in e})
print("face oval count:", len(oval))
print("boundary set == oval set:", set(boundary) == set(oval), "diff:", len(set(boundary) ^ set(oval)))

# вершины контуров глаз
eyeL = sorted({v for e in FACEMESH_LEFT_EYE for v in e})
eyeR = sorted({v for e in FACEMESH_RIGHT_EYE for v in e})
print("eyeL contour:", eyeL)
print("eyeR contour:", eyeR)
# треугольники, целиком лежащие в контуре глаза (заполняют глазницу)
fillL = [t for t in tris if all(v in eyeL for v in t)]
fillR = [t for t in tris if all(v in eyeR for v in t)]
print("fill triangles left:", len(fillL), "right:", len(fillR))
# какие треугольники имеют и верхние и нижние веки
upperL = set([33, 246, 161, 160, 159, 158, 157, 173, 133]) & set(eyeL)
lowerL = set([33, 7, 163, 144, 145, 153, 154, 155, 133]) & set(eyeL)
print("L upper/lower sets:", sorted(upperL), sorted(lowerL))

np.save(os.path.join(ROOT, "topology_tris.npy"), np.array(tris, np.int32))
json.dump({"tris": [list(map(int, t)) for t in tris],
           "boundary": [int(v) for v in boundary],
           "eyeL": [int(v) for v in eyeL], "eyeR": [int(v) for v in eyeR],
           "fillL": [list(map(int, t)) for t in fillL],
           "fillR": [list(map(int, t)) for t in fillR]},
          open(os.path.join(ROOT, "topology.json"), "w"))
print("saved topology.json")
