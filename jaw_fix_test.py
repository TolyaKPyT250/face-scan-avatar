# -*- coding: utf-8 -*-
"""Эксперимент: нормальные веса jawOpen (верхняя губа стоит, нижняя уходит вниз)."""
import numpy as np
import cv2
from collections import Counter, defaultdict, deque
import train_refs as tr


def boundary_loops(V, tris):
    ec = Counter()
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for u, w in ((a, b), (b, c), (c, a)):
            ec[(min(u, w), max(u, w))] += 1
    adj = defaultdict(set)
    for (a, b), c in ec.items():
        if c == 1:
            adj[a].add(b); adj[b].add(a)
    seen = set(); loops = []
    for s in list(adj):
        if s in seen:
            continue
        loop = [s]; seen.add(s); prev = None; cur = s
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur); seen.add(cur)
        loops.append(loop)
    return loops


def mouth_loop(V, tris):
    for l in boundary_loops(V, tris):
        P = V[l]
        if len(l) >= 30 and P[:, 2].mean() > 4.5 and -5.0 < P[:, 1].mean() < -3.5:
            return l
    return None


def rot_x(points, pivot, deg):
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    rel = points - pivot
    out = rel.copy()
    out[:, 1] = rel[:, 1] * c - rel[:, 2] * s
    out[:, 2] = rel[:, 1] * s + rel[:, 2] * c
    return out - rel


V = tr.V_base
tris = tr.tris
N = len(V)
loop = mouth_loop(V, tris)
n = len(loop)
print('mouth loop len', n)

# top center = near |x|~0 with greatest y
cands = [i for i in loop if abs(V[i, 0]) < 0.12]
top = max(cands, key=lambda i: V[i, 1])
t = loop.index(top)
loop = loop[t:] + loop[:t]
print('top vertex', top, V[top])

upper = set(); lower = set()
for p in range(n):
    if p == 0 or 1 <= p <= 9 or 31 <= p <= 39:
        upper.add(loop[p])
    elif 11 <= p <= 29:
        lower.add(loop[p])
# corners p=10,30 — общие
corners = {loop[10 % n], loop[30 % n]}
print('upper', len(upper), 'lower', len(lower), 'corners', corners)

# BFS distances from upper / lower через рёбра меша
adjm = [[] for _ in range(N)]
for t3 in tris:
    a, b, c = int(t3[0]), int(t3[1]), int(t3[2])
    adjm[a] += [b, c]; adjm[b] += [a, c]; adjm[c] += [a, b]


def bfs(sources):
    d = np.full(N, -1, np.int32)
    dq = deque()
    for s in sources:
        d[s] = 0; dq.append(s)
    while dq:
        u = dq.popleft()
        for w in adjm[u]:
            if d[w] < 0:
                d[w] = d[u] + 1
                dq.append(w)
    return d


du = bfs(upper)
dl = bfs(lower)
print('du range', du.min(), du.max(), 'dl range', dl.min(), dl.max())
w_bfs = du.astype(np.float64) / np.maximum(1.0, (du + dl).astype(np.float64))
# для источника (du=0) w=0; dl=0 -> w=1
for i in [13, 14, 78, 308]:
    print('vert', i, 'du', du[i], 'dl', dl[i], 'w_bfs %.3f' % w_bfs[i])

# посмотрим пару точек
for desc, idx in [('chin', int(np.argmin(V[:, 1]))), ('nose', int(np.argmax(V[:, 2])))]:
    print(desc, idx, 'du', du[idx], 'dl', dl[idx], 'w %.2f' % w_bfs[idx])

# гладкое поле по y как fallback/смесь: используем только BFS
w = w_bfs
# углы: 0.5
for c in corners:
    w[c] = 0.5

jaw_pivot = tr.R['jaw_pivot'].astype(np.float64)
delta_new = w[:, None] * rot_x(V, jaw_pivot, 10.5)

# Применяем: заменяем delta jawOpen
i_jaw = tr.names.index('jawOpen')
print('old jaw delta max %.3f, new max %.3f' % (np.linalg.norm(tr.deltas[i_jaw], axis=1).max(), np.linalg.norm(delta_new, axis=1).max()))
tr.deltas[i_jaw] = delta_new

# Рендер кадров 0 и 77 и 40 (жало + смайл)
for fi in (0, 77, 40):
    ren, weights, bs, yaw, pitch = tr.render_frame(tr.refs[0], fi)
    cv2.imencode('.png', ren)[1].tofile('train_out/test_jaw_%03d.png' % fi)
    print('saved test_jaw_%03d.png' % fi)

# склейка
ims = [cv2.imdecode(np.fromfile('train_out/test_jaw_%03d.png' % fi, np.uint8), 1) for fi in (0, 77, 40)]
cv2.imencode('.png', np.hstack(ims))[1].tofile('train_out/test_jaw_cmp.png')
print('saved test_jaw_cmp.png')
