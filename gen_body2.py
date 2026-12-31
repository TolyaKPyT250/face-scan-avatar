# -*- coding: utf-8 -*-
"""Скульптинг тела: SDF из анатомических примитивов + marching cubes (skimage).
Пропорции — по референсным фото (стройный молодой мужчина, ~148 см от макушки до стоп в масштабе лица).
Результат: V (n,3) см, F (m,3), Fmat (m,) — материал каждой грани (0 кожа, 1 футболка, 2 штаны, 3 обувь)."""
import numpy as np
from skimage.measure import marching_cubes

import character_spec as cs

MAT_SKIN, MAT_SHIRT, MAT_PANTS, MAT_SHOES = 0, 1, 2, 3
MAT_NAMES = ["BodySkin", "Shirt", "Pants", "Shoes"]
MAT_COLORS = [(0.80, 0.62, 0.52), (0.43, 0.44, 0.46), (0.055, 0.055, 0.065), (0.045, 0.045, 0.05)]


def defaults():
    return dict(
        floor=-138.0,        # подошва (y низа обуви), см
        shoulder=16.2,       # полуширина плеч (суставы)
        chest_w=16.0, chest_d=9.4,
        waist_w=12.0, waist_d=8.0,
        hip_w=14.8, hip_d=9.4,
        hip_y=-67.0, knee_y=-96.0, ankle_y=-131.0,
        arm_r=1.0, leg_r=1.0,   # множители толщины
        sleeve_y=-33.0,      # низ рукава
        hem_y=-63.0,         # низ футболки
        shoe_y=-129.5,
        fat=0.0, muscle=0.0,
    )


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _sd_ell(p, c, r):
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / r, axis=-1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def _sd_rcone(p, a, b, r1, r2):
    """Капсула с разными радиусами (round cone) — стандартная SDF."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    ba = b - a
    l2 = float(np.dot(ba, ba))
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / max(l2, 1e-9)
    pa = p - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - np.outer(y, ba)
    x2 = np.einsum("ij,ij->i", xv, xv)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d1 = np.sqrt(x2 + z2) * il2 - r2
    d2 = np.sqrt(x2 + y2) * il2 - r1
    d3 = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))


def _seg_dist(p, a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(p - proj, axis=1)


def _clip_polygon_y(poly, threshold, keep_above):
    """Clip an ordered polygon by a horizontal Y plane."""
    if not poly:
        return []
    out = []
    prev = np.asarray(poly[-1], dtype=np.float64)
    prev_in = prev[1] >= threshold if keep_above else prev[1] <= threshold
    for current in poly:
        current = np.asarray(current, dtype=np.float64)
        current_in = current[1] >= threshold if keep_above else current[1] <= threshold
        if current_in != prev_in:
            denom = current[1] - prev[1]
            t = 0.0 if abs(denom) < 1e-12 else (threshold - prev[1]) / denom
            point = prev + t * (current - prev)
            point[1] = threshold
            out.append(point)
        if current_in:
            out.append(current)
        prev, prev_in = current, current_in
    # Remove consecutive duplicates introduced by vertices exactly on the plane.
    clean = []
    for point in out:
        if not clean or np.linalg.norm(point - clean[-1]) > 1e-8:
            clean.append(point)
    if len(clean) > 1 and np.linalg.norm(clean[0] - clean[-1]) <= 1e-8:
        clean.pop()
    return clean


def _split_material_boundaries(vertices, faces, is_arm, sleeve_y, hem_y, shoe_y):
    """Split triangles at exact analytic clothing planes, removing Marching Cubes saw edges."""
    out_v = []
    out_f = []
    out_m = []
    vertex_map = {}

    def vertex_id(point):
        key = tuple(np.round(np.asarray(point, dtype=np.float64), 7))
        found = vertex_map.get(key)
        if found is not None:
            return found
        idx = len(out_v)
        vertex_map[key] = idx
        out_v.append(np.asarray(point, dtype=np.float64))
        return idx

    def add_polygon(poly, material):
        if len(poly) < 3:
            return
        ids = [vertex_id(p) for p in poly]
        for k in range(1, len(ids) - 1):
            tri = (ids[0], ids[k], ids[k + 1])
            a, b, c = (out_v[i] for i in tri)
            area2 = np.linalg.norm(np.cross(b - a, c - a))
            if area2 <= 1e-10:
                continue
            out_f.append(tri)
            out_m.append(int(material))

    for face, arm_face in zip(faces, is_arm):
        tri = [vertices[int(i)] for i in face]
        if bool(arm_face):
            add_polygon(_clip_polygon_y(tri, sleeve_y, True), MAT_SHIRT)
            add_polygon(_clip_polygon_y(tri, sleeve_y, False), MAT_SKIN)
            continue

        add_polygon(_clip_polygon_y(tri, hem_y, True), MAT_SHIRT)
        below_hem = _clip_polygon_y(tri, hem_y, False)
        add_polygon(_clip_polygon_y(below_hem, shoe_y, True), MAT_PANTS)
        add_polygon(_clip_polygon_y(below_hem, shoe_y, False), MAT_SHOES)

    return (
        np.asarray(out_v, dtype=np.float32),
        np.asarray(out_f, dtype=np.int64),
        np.asarray(out_m, dtype=np.int32),
    )


def build_body(params=None, step=0.7, bounds=None):
    P = defaults()
    if params:
        P.update({k: float(v) for k, v in params.items() if k in P})
    fl = P["floor"]
    legk = P["leg_r"]
    armk = P["arm_r"]
    fat = P["fat"]
    mus = P["muscle"]

    # Суставы берём из общей спецификации, которую использует и body_rig.py.
    core = cs.core_joints(P)
    S = {
        "sh": core["shoulder"], "el": core["elbow"], "wr": core["wrist"],
        "hip": core["hip"], "kn": core["knee"], "an": core["ankle"],
    }

    cy = -4.0

    def torso_terms(q):
        cw = P["chest_w"] + fat + 0.6 * mus
        cd = P["chest_d"] + fat + 0.4 * mus
        ww = P["waist_w"] + fat
        wd = P["waist_d"] + fat
        hw = P["hip_w"] + fat
        hd = P["hip_d"] + fat
        d = _sd_ell(q, np.array([0, -29.0, 0.4]), np.array([cw, 17.0, cd]))          # грудь
        d = _smin(d, _sd_ell(q, np.array([0, -47.0, 0.2]), np.array([ww, 16.0, wd])), 4.0)  # талия
        d = _smin(d, _sd_ell(q, np.array([0, -64.0, 0.0]), np.array([hw, 13.0, hd])), 4.0)  # таз
        # Трапеция: читаемый скат от основания шеи к акромиону,
        # затем отдельная дельтовидная зона плеча.
        for s in (1, -1):
            trap_a = np.array([s * 3.0, -10.0, -0.8])
            trap_b = np.array([s * 9.0, -15.0, 0.0])
            d = _smin(d, _sd_rcone(q, trap_a, trap_b, 2.5 + 0.2 * mus, 4.0 + 0.3 * mus), 2.0)
            a = np.array([s * 3.5, -12.5, -0.5]); b = np.array([s * P["shoulder"], S["sh"][1] + 0.3, 0.0])
            d = _smin(d, _sd_rcone(q, a, b, 3.8 + 0.4 * mus, 4.4 + 0.5 * mus + fat), 2.6)
            d = _smin(d, np.linalg.norm(q - np.array([s * P["shoulder"], S["sh"][1], 0.0]), axis=1) - (4.4 + 0.5 * mus + fat), 2.0)
        # шея (узкая заглушка под воротник, её перекрывает отдельная шея-труба)
        d = _smin(d, _sd_ell(q, np.array([0, -8.0, -0.8]), np.array([4.7, 6.0, 4.3])), 2.5)
        return d

    def arm_terms(q):
        d = None
        for s in (1, -1):
            a = S["sh"] * [s, 1, 1]
            b = S["el"] * [s, 1, 1]
            c = S["wr"] * [s, 1, 1]
            r_sh = 4.5 + 0.6 * mus + fat
            r_el = 3.4 + 0.5 * mus + fat
            r_wr = 2.6 + 0.2 * mus + 0.6 * fat
            da = _sd_rcone(q, a, b, r_sh, r_el)
            dc = _sd_rcone(q, b, c, r_el * 1.05, r_wr)
            dd = np.minimum(da, dc)
            # Кисть остаётся частью SDF до отдельного hand_geo.py в спринте 2.
            # Положение ладони и всех пальцев берётся из общей спецификации.
            hand_spec = cs.hand_layout(c, s)
            hand = hand_spec["palm"]
            dh = _sd_ell(q, hand, np.array([2.7 + 0.5 * fat, 5.8, 2.4 + 0.4 * fat]))
            dd = _smin(dd, dh, 1.8)

            for digit in hand_spec["fingers"]:
                finger = _sd_rcone(q, digit["base"], digit["tip"], 0.48, 0.30)
                dd = _smin(dd, finger, 0.24)

            thumb = hand_spec["thumb"]
            thumb_a = _sd_rcone(q, thumb["base"], thumb["middle"], 1.00, 0.84)
            thumb_b = _sd_rcone(q, thumb["middle"], thumb["tip"], 0.84, 0.64)
            dd = _smin(dd, thumb_a, 0.40)
            dd = _smin(dd, thumb_b, 0.40)

            d = dd if d is None else np.minimum(d, dd)
        return d

    def leg_terms(q):
        d = None
        for s in (1, -1):
            a = S["hip"] * [s, 1, 1]
            b = S["kn"] * [s, 1, 1]
            c = S["an"] * [s, 1, 1]
            r_hip = 7.6 * legk + 0.4 * mus + fat
            r_kn = 5.3 * legk + 0.3 * mus + 0.6 * fat
            r_an = 4.9 * legk + 0.5 * fat
            da = _sd_rcone(q, a, b, r_hip, r_kn)
            dc = _sd_rcone(q, b, c, r_kn * 1.08, r_an)
            dd = np.minimum(da, dc)
            # стопа/обувь
            foot = np.array([c[0], fl + 3.3, 5.2])
            df = _sd_ell(q, foot, np.array([4.4, 3.4, 11.2]))
            dd = _smin(dd, df, 1.3)
            d = dd if d is None else np.minimum(d, dd)
        return d

    def total(q):
        d = torso_terms(q)
        d = _smin(d, arm_terms(q), 2.2)
        d = _smin(d, leg_terms(q), 2.6)
        return d

    if bounds is None:
        # Большой палец и кисть выходят за прежние ±25 см; границы считаем
        # от выбранных пропорций, чтобы marching cubes не обрезал поверхность.
        hand_extent = (P["shoulder"] + 4.8 * armk) * 1.03 + 6.0
        x_bound = max(25.0, hand_extent)
        bounds = ((-x_bound, x_bound), (fl - 3.0, 13.0), (-15.0, 22.0))
    xs = np.arange(bounds[0][0], bounds[0][1] + 1e-6, step)
    ys = np.arange(bounds[1][0], bounds[1][1] + 1e-6, step)
    zs = np.arange(bounds[2][0], bounds[2][1] + 1e-6, step)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    q = np.stack([X, Y, Z], -1).reshape(-1, 3)
    d = total(q).reshape(X.shape)

    verts, faces, _, _ = marching_cubes(d, level=0.0, spacing=(step, step, step))
    verts = verts + np.array([xs[0], ys[0], zs[0]])
    faces = faces.astype(np.int64)

    # --- ориентация граней наружу
    cen = verts[faces].mean(1)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    # градиент SDF в центрах граней — направление наружу
    g = np.stack([(total(cen + e) - total(cen - e)) / 0.10
                  for e in (np.array([0.05, 0, 0]), np.array([0, 0.05, 0]), np.array([0, 0, 0.05]))], 1)
    if (np.einsum("ij,ij->i", fn, g) < 0).mean() > 0.5:
        faces = faces[:, ::-1]

    # --- материалы: границы строятся по точным горизонтальным сечениям,
    # а не по центрам случайных треугольников marching cubes.
    cen = verts[faces].mean(1)
    arm_d = arm_terms(cen)
    leg_d = leg_terms(cen)
    torso_d = torso_terms(cen)
    is_arm = (arm_d < torso_d) & (arm_d < leg_d)
    Vout, Fout, Fmout = _split_material_boundaries(
        verts, faces, is_arm, P["sleeve_y"], P["hem_y"], P["shoe_y"]
    )
    return dict(V=Vout, F=Fout, Fmat=Fmout, params=P)


def connected_cleanup(V, F, Fmat, min_area=0.15):
    """Удаляет только очень мелкие изолированные компоненты (min_area в см²)."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    Fmat = np.asarray(Fmat, dtype=np.int32)
    if len(F) == 0:
        return V.astype(np.float32), F, Fmat

    parent = np.arange(len(V), dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in F:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra

    face_roots = np.asarray([find(int(face[0])) for face in F], dtype=np.int64)
    tri = V[F]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    roots, inverse = np.unique(face_roots, return_inverse=True)
    component_areas = np.bincount(inverse, weights=areas, minlength=len(roots))
    keep_components = component_areas >= float(min_area)
    if not np.any(keep_components):
        keep_components[np.argmax(component_areas)] = True
    keep_roots = roots[keep_components]
    keep = np.isin(face_roots, keep_roots)
    F2 = F[keep]
    Fm2 = Fmat[keep]
    used = np.unique(F2)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used].astype(np.float32), remap[F2], Fm2

if __name__ == "__main__":
    import time
    t0 = time.time()
    b = build_body(step=0.7)
    print("body verts", len(b["V"]), "faces", len(b["F"]), "time %.2fs" % (time.time() - t0))
    V2, F2, Fm2 = connected_cleanup(b["V"], b["F"], b["Fmat"])
    print("clean verts", len(V2), "faces", len(F2), "mats", np.bincount(Fm2, minlength=4))
    print("bbox", V2.min(0), V2.max(0))
    np.savez("body_geo2.npz", V=V2, F=F2, Fmat=Fm2)
    print("saved body_geo2.npz")
