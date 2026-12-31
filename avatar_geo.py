# -*- coding: utf-8 -*-
"""Геометрия нового аватара (единицы — см, как у shape_sub.npz).

Функции:
  boundary_loops(tris)         — граничные петли сетки лица
  build_skull_back(...)        — затылок (замыкает кромку лица)
  build_neck(...)             — шея (труба от основания черепа к плечам)
  build_mouth_cavity(...)      — полость рта (мешок от петли губ вглубь)
  build_arch(...)              — зубная дуга (верхняя/нижняя)
  build_tongue(...)            — язык
  build_hair(...)              — объём волос (купол с разной линией по азимуту)
"""
import numpy as np


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def boundary_loops(tris):
    tris = np.asarray(tris, np.int64)
    E = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    Es = np.sort(E, axis=1)
    u, c = np.unique(Es, axis=0, return_counts=True)
    adj = {}
    for a, b in u[c == 1]:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    seen = set()
    loops = []
    for s in adj:
        if s in seen:
            continue
        lp = [s]; seen.add(s); cur = s; prev = None
        while True:
            nx = [x for x in adj[cur] if x != prev and x not in seen]
            if not nx:
                break
            prev, cur = cur, nx[0]
            lp.append(cur); seen.add(cur)
        loops.append(np.array(lp, np.int64))
    return loops


def get_loops(tris):
    """-> (rim, hole, eyes) — внешний контур лица, петля рта, петли глаз."""
    loops = boundary_loops(tris)
    rim = max(loops, key=len)
    rest = [l for l in loops if l is not rim]
    # петля рта — самая широкая по X среди маленьких (y в районе -4.3)
    hole = max(rest, key=lambda l: (l.size == 40, float(np.ptp(l)) if l.size == 40 else -1))
    eyes = [l for l in rest if l is not hole]
    return rim, hole, eyes


def vertex_normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    vn = np.zeros_like(P, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def orient_faces_outward(V, F, center):
    cen = V[F].mean(1)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    d = cen - np.asarray(center, np.float64)
    if (np.einsum("ij,ij->i", fn, d) < 0).mean() > 0.5:
        F = F[:, ::-1].copy()
    return F


def ellipsoid(cx, cy, cz, rx, ry, rz, n_az=24, n_lat=10):
    V = [np.array([cx, cy + ry, cz], np.float64)]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        s, c = np.sin(phi), np.cos(phi)
        for j in range(n_az):
            theta = 2.0 * np.pi * j / n_az
            V.append([cx + rx * s * np.sin(theta), cy + ry * c, cz + rz * s * np.cos(theta)])
    V.append(np.array([cx, cy - ry, cz], np.float64))
    V = np.array(V, np.float64)
    F = []
    for j in range(n_az):
        j2 = (j + 1) % n_az
        F.append([0, 1 + j, 1 + j2])
    for i in range(1, n_lat - 1):
        base, nxt = 1 + (i - 1) * n_az, 1 + i * n_az
        for j in range(n_az):
            j2 = (j + 1) % n_az
            F.append([base + j, nxt + j2, nxt + j])
            F.append([base + j, base + j2, nxt + j2])
    bottom = len(V) - 1
    last = 1 + (n_lat - 2) * n_az
    for j in range(n_az):
        j2 = (j + 1) % n_az
        F.append([bottom, last + j, last + j2])
    return V, np.array(F, np.int64)


# ------------------------------------------------------------------ затылок
def build_skull_back(V, rim, center=(0.0, -0.6, 0.6), radii=(7.8, 10.2, 10.0), n_rings=8):
    """Замыкает кромку лица (rim) назад до затылка (сфера-эллипсоид).
    Возвращает V2 (вершины), F2, tparam (0 у кромки .. 1 у полюса), n_ring_cols."""
    C = np.array(center, np.float64)
    rx, ry, rz = radii
    P0 = V[rim]
    n = len(rim)
    rel = P0 - C
    r0 = np.linalg.norm(rel, axis=1)
    d0 = rel / r0[:, None]
    b = np.array([0.0, 0.0, -1.0])
    cosang = np.clip(d0 @ b, -1.0, 1.0)
    ang = np.arccos(cosang)
    sinang = np.sin(ang)

    def slerp_dirs(t):
        t = float(t)
        s1 = np.sin((1 - t) * ang)
        s2 = np.sin(t * ang)
        out = (s1[:, None] * d0 + s2[:, None] * b[None, :]) / np.maximum(sinang[:, None], 1e-9)
        small = sinang < 1e-6
        if small.any():
            out[small] = (1 - t) * d0[small] + t * b[None, :]
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    verts = [P0]
    ts = [np.zeros(n)]
    for k in range(1, n_rings + 1):
        t = k / (n_rings + 1.0)
        u = slerp_dirs(t)
        rel_r = 1.0 / np.sqrt((u[:, 0] / rx) ** 2 + (u[:, 1] / ry) ** 2 + (u[:, 2] / rz) ** 2)
        w = smoothstep(0.0, 0.40, t)
        r = (1 - w) * r0 + w * rel_r
        verts.append(C + u * r[:, None])
        ts.append(np.full(n, t))
    pole = C + b * rz
    V2 = np.vstack(verts)
    F = []
    for k in range(n_rings):
        a0 = k * n; b0 = (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            F.append([a0 + i, a0 + j, b0 + j])
            F.append([a0 + i, b0 + j, b0 + i])
    last = n_rings * n
    pole_i = len(V2)
    V2 = np.vstack([V2, pole[None, :]])
    for i in range(n):
        j = (i + 1) % n
        F.append([last + i, last + j, pole_i])
    F = np.array(F, np.int64)
    F = orient_faces_outward(V2, F, C)
    tpar = np.concatenate(ts + [np.ones(1)])
    idx_col = np.tile(np.arange(n), n_rings + 1)
    idx_col = np.concatenate([idx_col, [0]])
    return V2, F, tpar, idx_col, n


# ------------------------------------------------------------------ шея
def build_neck(rings, sides=24):
    """rings: список (y, zc, rx, rz) сверху вниз. Возвращает V, F, y."""
    R = len(rings)
    V = []
    for (y, zc, rx, rz) in rings:
        for j in range(sides):
            a = 2.0 * np.pi * j / sides
            V.append([rx * np.sin(a), y, zc + rz * np.cos(a)])
    V = np.array(V, np.float64)
    F = []
    for i in range(R - 1):
        for j in range(sides):
            j2 = (j + 1) % sides
            a = i * sides + j; b = i * sides + j2
            c = (i + 1) * sides + j; d = (i + 1) * sides + j2
            F.append([a, b, c])
            F.append([b, d, c])
    F = np.array(F, np.int64)
    # ориентация наружу: радиально от оси
    cen = V[F].mean(1)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    rad = np.stack([cen[:, 0], np.zeros(len(cen)), cen[:, 2] - np.interp(cen[:, 1], [r[0] for r in rings][::-1], [r[1] for r in rings][::-1])], 1)
    if (np.einsum("ij,ij->i", fn, rad) < 0).mean() > 0.5:
        F = F[:, ::-1].copy()
    return V, F, V[:, 1].copy()


# ------------------------------------------------------------------ полость рта
def build_mouth_cavity(V, hole, w0, n_rings=4, specs=None):
    """Мешок полости рта от петли губ (hole) вглубь (-z).
    w0: веса челюсти у вершин петли (из фиксированных весов лица).
    Возвращает V (n*(K+1)+1, 3), F, w (вес челюсти на вершину), col_idx."""
    P0 = V[hole]
    n = len(hole)
    cx = 0.0
    cy = float(P0[:, 1].mean())
    cz = float(P0[:, 2].mean())
    if specs is None:
        specs = [(0.88, 0.55), (0.72, 1.35), (0.52, 2.35), (0.30, 3.15)]
    rings = [P0]
    ws = [np.asarray(w0, np.float64).copy()]
    K = len(specs)
    for si, (s, dz) in enumerate(specs, start=1):
        R = P0.copy()
        R[:, 0] = cx + (P0[:, 0] - cx) * s
        R[:, 1] = cy + (P0[:, 1] - cy) * s
        R[:, 2] = P0[:, 2] - dz
        t = si / (K + 1.0)
        rings.append(R)
        ws.append(w0 + (0.5 - w0) * t)
    apex = np.array([[cx, cy, cz - 3.7]])
    Vm = np.vstack(rings + [apex])
    wm = np.concatenate(ws + [np.array([0.5])])
    F = []
    for k in range(K):
        a0 = k * n; b0 = (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            F.append([a0 + i, a0 + j, b0 + j])
            F.append([a0 + i, b0 + j, b0 + i])
    last = K * n
    apex_i = len(Vm) - 1
    for i in range(n):
        j = (i + 1) % n
        F.append([last + i, last + j, apex_i])
    F = np.array(F, np.int64)
    col = np.concatenate([np.tile(np.arange(n), K + 1), [0]])
    return Vm, F, wm, col


# ------------------------------------------------------------------ зубы
def build_arch(y_top, y_bot, x_half=2.05, z_front=5.50, curve=0.16, thick=0.22,
               n=30, teeth=8, groove=0.05, scallop="bottom"):
    """Зубная дуга (изогнутая полоса-коробка). scallop: 'bottom' (верхние зубы)
    или 'top' (нижние). Возвращает V, F."""
    rings = []
    for i in range(n):
        u = -1.0 + 2.0 * i / (n - 1)
        x = x_half * u
        z = z_front - curve * x * x
        e = groove * 0.5 * (1.0 + np.cos(np.pi * teeth * u))
        yt, yb = y_top, y_bot
        if scallop == "bottom":
            yb = y_bot + e
        else:
            yt = y_top - e
        zo, zi = z + thick * 0.5, z - thick * 0.5
        rings.append(np.array([[x, yt, zo], [x, yb, zo], [x, yb, zi], [x, yt, zi]]))
    V = np.vstack(rings)
    F = []
    for i in range(n - 1):
        a = i * 4; b = (i + 1) * 4
        for q in range(4):
            q2 = (q + 1) % 4
            F.append([a + q, a + q2, b + q2])
            F.append([a + q, b + q2, b + q])
    # торцы
    F.append([0, 2, 1]); F.append([0, 3, 2])
    e0 = (n - 1) * 4
    F.append([e0, e0 + 1, e0 + 2]); F.append([e0, e0 + 2, e0 + 3])
    F = np.array(F, np.int64)
    # ориентация: наружу от центра дуги
    cen = V[F].mean(1)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ctr = np.array([0.0, 0.5 * (y_top + y_bot), z_front - 0.5])
    if (np.einsum("ij,ij->i", fn, cen - ctr) < 0).mean() > 0.5:
        F = F[:, ::-1].copy()
    return V, F


# ------------------------------------------------------------------ язык
def build_tongue(cx=0.0, cy=-4.98, cz=3.95, rx=1.55, ry=0.55, rz=1.6):
    return ellipsoid(cx, cy, cz, rx, ry, rz, n_az=20, n_lat=8)


# ------------------------------------------------------------------ волосы
def build_hair(cx=0.0, cy=1.0, cz=-2.6, rx=8.7, ry=9.3, rz=8.6,
               y_front=7.2, y_side=1.6, y_back=-5.4, n_az=44, n_phi=14):
    """Купол волос: спереди линия роста (y_front), с боков y_side, сзади до шеи y_back."""
    def y_bottom(th):
        c = np.cos(th)
        if c >= 0:
            return y_side + (y_front - y_side) * c
        return y_side + (y_back - y_side) * (-c)

    verts = [np.array([cx, cy + ry, cz], np.float64)]
    phis = []
    for j in range(n_az):
        th = 2.0 * np.pi * j / n_az
        yb = y_bottom(th)
        pm = np.arccos(np.clip((yb - cy) / ry, -1.0, 1.0))
        phis.append(pm)
    phis = np.array(phis)
    for i in range(1, n_phi + 1):
        t = i / n_phi
        for j in range(n_az):
            th = 2.0 * np.pi * j / n_az
            phi = phis[j] * t
            s, c = np.sin(phi), np.cos(phi)
            verts.append([cx + rx * s * np.sin(th), cy + ry * c, cz + rz * s * np.cos(th)])
    V = np.array(verts, np.float64)
    F = []
    for j in range(n_az):
        j2 = (j + 1) % n_az
        F.append([0, 1 + j, 1 + j2])
    for i in range(1, n_phi):
        base, nxt = 1 + (i - 1) * n_az, 1 + i * n_az
        for j in range(n_az):
            j2 = (j + 1) % n_az
            F.append([base + j, nxt + j2, nxt + j])
            F.append([base + j, base + j2, nxt + j2])
    F = np.array(F, np.int64)
    F = orient_faces_outward(V, F, (cx, cy, cz))
    return V, F
