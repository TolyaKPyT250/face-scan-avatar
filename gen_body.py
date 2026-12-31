# -*- coding: utf-8 -*-
"""Генерация обычного стройного тела (≈172 см) в системе координат лица.
Максимум 0.72 м... нет — метры, ось +Y вверх: макушка ~ +0.109, ступни ~ -1.61.
Face mask остаётся без изменений; тело добавляется как отдельный mesh/node в GLB.
"""
import numpy as np

TORSO = [
    (-0.087, 0.060, 0.045, 0.000, 0.000),   # основание шеи (под подбородком)
    (-0.100, 0.068, 0.048, 0.000, 0.000),
    (-0.118, 0.085, 0.058, 0.000, 0.000),
    (-0.150, 0.198, 0.105, 0.000, 0.000),   # трапеция/плечи
    (-0.185, 0.235, 0.115, 0.000, 0.000),   # плечи (широко)
    (-0.260, 0.215, 0.108, 0.000, 0.001),   # грудь
    (-0.400, 0.182, 0.096, 0.000, 0.000),   # низ груди
    (-0.520, 0.168, 0.090, 0.000, 0.000),   # косые
    (-0.640, 0.158, 0.086, 0.000, 0.000),   # талия
    (-0.760, 0.172, 0.093, 0.000, 0.000),   # живот
    (-0.880, 0.196, 0.104, 0.000, 0.000),   # таз
    (-0.960, 0.162, 0.093, 0.000, 0.001),   # дно таза
]
LEG_PTS_SIDE = [
    (-0.90, 0.100, 0.100, 0.105),
    (-1.05, 0.084, 0.088, 0.104),
    (-1.18, 0.068, 0.073, 0.106),
    (-1.28, 0.062, 0.068, 0.105),
    (-1.40, 0.054, 0.058, 0.103),
    (-1.52, 0.038, 0.042, 0.102),
]
UPPER_ARM_PTS = [
    (-0.155, 0.076, 0.078, 0.218),
    (-0.250, 0.058, 0.060, 0.228),
    (-0.400, 0.048, 0.050, 0.238),
    (-0.550, 0.042, 0.044, 0.246),
]
FOREARM_PTS = [
    (-0.550, 0.040, 0.042, 0.246),
    (-0.730, 0.030, 0.032, 0.252),
    (-0.920, 0.024, 0.026, 0.256),
]


def interp_profile(pts, step=0.025):
    y = np.array([p[0] for p in pts], dtype=np.float64)
    rx = np.array([p[1] for p in pts], dtype=np.float64)
    rz = np.array([p[2] for p in pts], dtype=np.float64)
    x = np.array([p[3] for p in pts], dtype=np.float64)
    z = np.array([p[4] if len(p) > 4 else 0.0 for p in pts], dtype=np.float64)
    order = np.argsort(y)
    y, rx, rz, x, z = y[order], rx[order], rz[order], x[order], z[order]
    span = abs(y[-1] - y[0])
    n = max(2, int(span / step) + 1)
    ys = np.linspace(y[0], y[-1], n)
    rxs = np.interp(ys, y, rx)
    rzs = np.interp(ys, y, rz)
    xs = np.interp(ys, y, x)
    zs = np.interp(ys, y, z)
    return ys, rxs, rzs, xs, zs


def ring_tube(ys, rxs, rzs, xs, zs, sides=28):
    R = len(ys)
    S = sides
    V = np.zeros((R * S, 3), np.float64)
    for i in range(R):
        for j in range(S):
            a = 2.0 * np.pi * j / S
            V[i * S + j, 0] = xs[i] + rxs[i] * np.sin(a)
            V[i * S + j, 1] = ys[i]
            V[i * S + j, 2] = zs[i] + rzs[i] * np.cos(a)
    F = []
    for i in range(R - 1):
        for j in range(S):
            j2 = (j + 1) % S
            a = i * S + j
            b = i * S + j2
            c = (i + 1) * S + j
            d = (i + 1) * S + j2
            F.append([a, b, c])
            F.append([b, d, c])
    return V, np.array(F, np.int64)


def ellipsoid(cx, cy, cz, rx, ry, rz, n_az=28, n_lat=14):
    V = [np.array([cx, cy + ry, cz], np.float64)]  # top pole, index 0
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        s, c = np.sin(phi), np.cos(phi)
        for j in range(n_az):
            theta = 2.0 * np.pi * j / n_az
            V.append(np.array([cx + rx * s * np.sin(theta), cy + ry * c, cz + rz * s * np.cos(theta)], np.float64))
    V.append(np.array([cx, cy - ry, cz], np.float64))  # bottom pole
    V = np.array(V, np.float64)
    # ring k (k=1..n_lat-1) at V[1 + (k-1)*n_az : 1 + k*n_az]
    F = []
    top = 0
    # top fan (pole -> ring 1)
    for j in range(n_az):
        j2 = (j + 1) % n_az
        F.append([top, 1 + j, 1 + j2])
    # middle quads (ring i -> ring i+1, i=1..n_lat-2)
    for i in range(1, n_lat - 1):
        base = 1 + (i - 1) * n_az
        next_base = 1 + i * n_az
        for j in range(n_az):
            j2 = (j + 1) % n_az
            F.append([base + j, next_base + j2, next_base + j])
            F.append([base + j, base + j2, next_base + j2])
    # bottom fan (last ring -> bottom pole)
    bottom = len(V) - 1
    last_base = 1 + (n_lat - 2) * n_az
    for j in range(n_az):
        j2 = (j + 1) % n_az
        F.append([bottom, last_base + j, last_base + j2])
    return V, np.array(F, np.int64)


def normals(V, F):
    N = np.zeros((len(V), 3), np.float64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return N


def flip_faces(F):
    Ff = F.copy()
    Ff[:, 1], Ff[:, 2] = F[:, 2], F[:, 1]
    return Ff


def fix_tube_faces(V, F, ys, xs, zs, sides):
    R = len(ys)
    out = np.zeros((len(V), 3), np.float64)
    for i in range(R):
        m = np.arange(len(V)) // sides == i
        out[m, 0] = V[m, 0] - xs[i]
        out[m, 2] = V[m, 2] - zs[i]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    N = normals(V, F)
    dots = (N * out).sum(axis=1)
    if (dots > 0).mean() < 0.7:
        F = flip_faces(F)
    return F


def fix_ellipsoid_faces(V, F, center):
    out = V - center
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    N = normals(V, F)
    dots = (N * out).sum(axis=1)
    if (dots > 0).mean() < 0.7:
        F = flip_faces(F)
    return F


def make_part_tube(pts, sides, step=0.025):
    ys, rxs, rzs, xs, zs = interp_profile(pts, step)
    V, F = ring_tube(ys, rxs, rzs, xs, zs, sides)
    F = fix_tube_faces(V, F, ys, xs, zs, sides)
    return V, F


def make_part_ellipsoid(cx, cy, cz, rx, ry, rz, n_az, n_lat):
    V, F = ellipsoid(cx, cy, cz, rx, ry, rz, n_az, n_lat)
    center = np.array([cx, cy, cz], np.float64)
    F = fix_ellipsoid_faces(V, F, center)
    return V, F


def build():
    parts_V = []
    parts_F = []
    off = 0

    # 1) Торс (шея -> дно таза)
    V, F = make_part_tube(TORSO, 30, 0.025)
    parts_V.append(V); parts_F.append(F + off); off += len(V)

    # 2) Ноги
    for s in (1, -1):
        pts = [(y, rx, rz, s * xs_, 0.0) for (y, rx, rz, xs_) in LEG_PTS_SIDE]
        V, F = make_part_tube(pts, 24, 0.025)
        parts_V.append(V); parts_F.append(F + off); off += len(V)

    # 3) Руки
    for s in (1, -1):
        pts = [(y, rx, rz, s * xs_, 0.0) for (y, rx, rz, xs_) in UPPER_ARM_PTS]
        V, F = make_part_tube(pts, 22, 0.025)
        parts_V.append(V); parts_F.append(F + off); off += len(V)
        pts = [(y, rx, rz, s * xs_, 0.0) for (y, rx, rz, xs_) in FOREARM_PTS]
        V, F = make_part_tube(pts, 20, 0.025)
        parts_V.append(V); parts_F.append(F + off); off += len(V)

    # 4) Плечи
    for s in (1, -1):
        V, F = make_part_ellipsoid(s * 0.225, -0.175, 0.0, 0.088, 0.082, 0.088, 26, 12)
        parts_V.append(V); parts_F.append(F + off); off += len(V)

    # 5) Кисти
    for s in (1, -1):
        V, F = make_part_ellipsoid(s * 0.256, -1.005, 0.005, 0.040, 0.095, 0.050, 20, 14)
        parts_V.append(V); parts_F.append(F + off); off += len(V)

    # 6) Стопы
    for s in (1, -1):
        V, F = make_part_ellipsoid(s * 0.102, -1.572, 0.040, 0.050, 0.038, 0.100, 22, 12)
        parts_V.append(V); parts_F.append(F + off); off += len(V)

    V = np.concatenate(parts_V, axis=0)
    F = np.concatenate(parts_F, axis=0)
    N = normals(V, F)
    return V, F, N


if __name__ == "__main__":
    V, F, N = build()
    # внешняя проверка: нормаль должна смотреть наружу именно по разумным точкам
    # (грудная клетка)
    m = (V[:, 1] > -0.32) & (V[:, 1] < -0.20)
    cen = np.array([0.0, -0.26, 0.0])
    dirs = V[m] - cen
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    frac = (N[m] * dirs).sum(axis=1)
    outward = (frac > 0).mean()
    print("outward fraction (chest):", round(float(outward), 3))
    print("verts:", len(V), "tris:", len(F))
    print("y range:", V[:, 1].min(), V[:, 1].max())
    print("x range:", V[:, 0].min(), V[:, 0].max())
    print("z range:", V[:, 2].min(), V[:, 2].max())
    print("body height (crown+0.03 to feet):", 0.079 + 0.03 - V[:, 1].min())
    np.savez("body_geo.npz", V=V.astype(np.float32), F=F.astype(np.int64), N=N.astype(np.float32))
    print("saved body_geo.npz")
