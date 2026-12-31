# -*- coding: utf-8 -*-
"""Эксперимент 2: веса jawOpen по дугам петли рта + плавный переход к базовому градиенту."""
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

# top center
cands = [i for i in loop if abs(V[i, 0]) < 0.12]
top = max(cands, key=lambda i: V[i, 1])
t = loop.index(top)
loop = loop[t:] + loop[:t]

upper = set(); lower = set()
for p in range(n):
    if p == 0 or 1 <= p <= 9 or 31 <= p <= 39:
        upper.add(loop[p])
    elif 11 <= p <= 29:
        lower.add(loop[p])
corners = {loop[10 % n], loop[30 % n]}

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
w_arc = du.astype(np.float64) / np.maximum(1.0, (du + dl).astype(np.float64))

# базовая весов (как в rig_data)
w0 = tr.R['w_jaw'].astype(np.float64).copy()
jaw_pivot = tr.R['jaw_pivot'].astype(np.float64)

K = 2.5
amin = np.minimum(du, dl).astype(np.float64)
a = np.exp(-amin / K)
w = (1 - a) * w0 + a * w_arc
for u in upper:
    w[u] = 0.0
for u in lower:
    w[u] = 1.0
for c in corners:
    w[c] = 0.5

print('weights check:')
for nm, idx in [('upper lip center 13', 13), ('lower lip center 14', 14), ('chin', int(np.argmin(V[:,1]))), ('nose', int(np.argmax(V[:,2])))]:
    print(' %s: w=%.3f (base %.3f)' % (nm, w[idx], w0[idx]))
R_ = tr.names.index('jawOpen')
print('w min/max:', w.min(), w.max())

delta_new = w[:, None] * rot_x(V, jaw_pivot, 10.5)
tr.deltas[R_] = delta_new

# рендер: ref1 frame 0 (нейтр), 77 (рот открыт), ref2 frame 33 (jawOpen 0.69)
ren0, *_ = tr.render_frame(tr.refs[0], 0)
ren77, *_ = tr.render_frame(tr.refs[0], 77)
ren2_33, *_ = tr.render_frame(tr.refs[1], 33)
cv2.imencode('.png', np.hstack([ren0, ren77, ren2_33]))[1].tofile('train_out/test_jaw2_cmp.png')
print('saved train_out/test_jaw2_cmp.png')

# также сохраню саму таблицу весов
np.save('jaw_weights_new.npy', w)
print('saved jaw_weights_new.npy')
