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


def srgb_to_linear(color):
    """Convert normalized sRGB RGB values to linear-light values for glTF factors."""
    value = np.asarray(color, dtype=np.float64)
    if np.any(value < 0.0) or np.any(value > 1.0):
        raise ValueError("sRGB values must be normalized to [0, 1]")
    return np.where(
        value <= 0.04045,
        value / 12.92,
        ((value + 0.055) / 1.055) ** 2.4,
    )


def sample_cheek_skin_color(vertices, uv, texture_rgb):
    """Robust sRGB cheek/temple median sampled from FaceSkin geometry and UVs.

    texture_rgb must be an RGB uint8/float array in sRGB space. The geometric
    mask deliberately ignores the outer face rim, mouth, nose and central shadow.
    """
    points = np.asarray(vertices, dtype=np.float64)
    coords = np.asarray(uv, dtype=np.float64)
    texture = np.asarray(texture_rgb)
    if points.ndim != 2 or points.shape[1] != 3 or coords.shape != (len(points), 2):
        raise ValueError("Expected vertices (N,3) and matching UVs (N,2)")
    if texture.ndim != 3 or texture.shape[2] != 3 or texture.size == 0:
        raise ValueError("Expected a non-empty RGB texture")
    if np.issubdtype(texture.dtype, np.integer):
        texture = texture.astype(np.float64) / np.iinfo(texture.dtype).max
    else:
        texture = texture.astype(np.float64)
    mask = (
        (np.abs(points[:, 0]) >= 2.5)
        & (np.abs(points[:, 0]) <= 7.0)
        & (points[:, 1] >= -5.0)
        & (points[:, 1] <= 4.0)
        & (points[:, 2] > 1.0)
    )
    if int(mask.sum()) < 16:
        mask = (
            (np.abs(points[:, 0]) >= 2.0)
            & (np.abs(points[:, 0]) <= 7.5)
            & (points[:, 1] >= -6.0)
            & (points[:, 1] <= 4.5)
            & (points[:, 2] > 0.5)
        )
    if int(mask.sum()) < 8:
        raise ValueError("Not enough cheek/temple vertices to sample skin tone")
    tex_h, tex_w = texture.shape[:2]
    selected_uv = coords[mask]
    px = np.clip(np.rint(selected_uv[:, 0] * (tex_w - 1)).astype(np.int64), 0, tex_w - 1)
    py = np.clip(np.rint((1.0 - selected_uv[:, 1]) * (tex_h - 1)).astype(np.int64), 0, tex_h - 1)
    samples = texture[py, px]
    return np.clip(np.median(samples, axis=0), 0.0, 1.0)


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


# ------------------------------------------------------------------ уши
def _ear_shell(side, anchor, sides=10):
    """Build one mirrored low-poly auricle with a raised helix and recessed concha."""
    side = 1.0 if float(side) >= 0.0 else -1.0
    anchor = np.asarray(anchor, dtype=np.float64)
    cy = float(anchor[1] - 0.12)
    cz = float(anchor[2] - 0.38)
    stations = [
        (-0.42, 1.18, 0.58, -0.02, 0.02),
        (0.18, 1.85, 0.78, 0.05, 0.04),
        (0.82, 2.28, 0.91, 0.02, 0.00),
        (1.42, 1.92, 0.78, -0.12, -0.04),
        (1.58, 1.48, 0.61, -0.20, -0.06),
    ]
    rings, centers = [], []
    for dx, ry, rz, dy, dz in stations:
        center = np.array([anchor[0] + side * dx, cy + dy, cz + dz], dtype=np.float64)
        centers.append(center)
        ring = []
        for j in range(sides):
            a = 2.0 * np.pi * j / sides
            ca, sa = np.cos(a), np.sin(a)
            sy = np.sign(ca) * np.abs(ca) ** (2.0 / 2.5)
            sz = np.sign(sa) * np.abs(sa) ** (2.0 / 2.5)
            # Tilt the upper helix slightly backwards and the whole auricle outward.
            z = center[2] + rz * sz - 0.22 * sy - side * 0.10 * dx
            ring.append([center[0], center[1] + ry * sy, z])
        rings.append(np.asarray(ring, dtype=np.float64))

    vertices = np.vstack(rings).tolist()
    faces, materials = [], []

    def add_face(tri, material, radial=None):
        tri = list(tri)
        if radial is not None:
            p0, p1, p2 = (np.asarray(vertices[k], dtype=np.float64) for k in tri)
            if float(np.dot(np.cross(p1 - p0, p2 - p0), radial)) < 0.0:
                tri[1], tri[2] = tri[2], tri[1]
        faces.append(tri)
        materials.append(int(material))

    # Outer auricle wall.
    for k in range(len(rings) - 1):
        for j in range(sides):
            j2 = (j + 1) % sides
            radial = np.array([
                0.0,
                0.5 * (rings[k][j, 1] + rings[k + 1][j, 1]) - 0.5 * (centers[k][1] + centers[k + 1][1]),
                0.5 * (rings[k][j, 2] + rings[k + 1][j, 2]) - 0.5 * (centers[k][2] + centers[k + 1][2]),
            ])
            a = k * sides
            b = (k + 1) * sides
            add_face([a + j, a + j2, b + j], 3, radial)
            add_face([a + j2, b + j2, b + j], 3, radial)

    # Inset the attachment end into the scanned face/skull surface.
    attach_center = len(vertices)
    vertices.append(np.mean(rings[0], axis=0).tolist())
    for j in range(sides):
        j2 = (j + 1) % sides
        add_face([attach_center, j2, j], 3, np.array([-side, 0.0, 0.0]))

    # Replace the exposed outer cap with a continuous helix rim and a recessed basin.
    outer_base = (len(rings) - 1) * sides
    outer_ring = rings[-1]
    center_yz = np.mean(outer_ring[:, 1:3], axis=0)
    outer_x = float(np.mean(outer_ring[:, 0]))
    ridge_start = len(vertices)
    inset_start = ridge_start + sides
    for j in range(sides):
        p = outer_ring[j]
        radial_yz = p[1:3] - center_yz
        ridge = np.array([
            outer_x + side * 0.07,
            center_yz[0] + radial_yz[0] * 0.82,
            center_yz[1] + radial_yz[1] * 0.82,
        ])
        inset = np.array([
            outer_x - side * 0.40,
            center_yz[0] + radial_yz[0] * 0.50,
            center_yz[1] + radial_yz[1] * 0.50,
        ])
        vertices.extend([ridge.tolist(), inset.tolist()])

    # The arrays above are interleaved ridge/inset pairs.
    ridge_ids = np.arange(ridge_start, ridge_start + 2 * sides, 2, dtype=np.int64)
    inset_ids = ridge_ids + 1
    for j in range(sides):
        j2 = (j + 1) % sides
        add_face([outer_base + j, outer_base + j2, ridge_ids[j2]], 3, np.array([side, 0.0, 0.0]))
        add_face([outer_base + j, ridge_ids[j2], ridge_ids[j]], 3, np.array([side, 0.0, 0.0]))
        add_face([ridge_ids[j], ridge_ids[j2], inset_ids[j2]], 3, np.array([side, 0.0, 0.0]))
        add_face([ridge_ids[j], inset_ids[j2], inset_ids[j]], 3, np.array([side, 0.0, 0.0]))

    basin_center = len(vertices)
    vertices.append([
        outer_x - side * 0.56,
        float(center_yz[0]),
        float(center_yz[1]),
    ])
    for j in range(sides):
        j2 = (j + 1) % sides
        add_face([inset_ids[j], inset_ids[j2], basin_center], 10, np.array([side, 0.0, 0.0]))

    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(materials, dtype=np.int32),
    )


def build_ears(V, rim, sides=10):
    """Build paired mirrored low-poly ears fitted to the actual facial boundary.

    The helix/rim is skin material 3; the recessed concha basin is material 10.
    Each ear is appended with its own vertex offset, preventing left/right overlap.
    """
    face = np.asarray(V, dtype=np.float64)
    boundary = face[np.asarray(rim, dtype=np.int64)]
    if len(boundary) < 12:
        raise ValueError("Ear placement requires a valid facial boundary loop")

    y_min, y_max = float(boundary[:, 1].min()), float(boundary[:, 1].max())
    height = max(y_max - y_min, 1e-6)
    target_y = y_min + 0.62 * height
    band = np.abs(boundary[:, 1] - target_y) <= max(0.16 * height, 1.25)
    candidates = boundary[band] if np.count_nonzero(band) >= 3 else boundary
    vertices_all, faces_all, materials = [], [], []

    for side in (1.0, -1.0):
        anchor = candidates[int(np.argmax(candidates[:, 0] * side))].copy()
        outer_v, outer_f, outer_m = _ear_shell(side, anchor, sides=sides)
        offset = len(vertices_all)
        vertices_all.extend(outer_v.tolist())
        faces_all.extend((outer_f + offset).tolist())
        materials.extend(outer_m.tolist())

    return (
        np.asarray(vertices_all, dtype=np.float64),
        np.asarray(faces_all, dtype=np.int64),
        np.asarray(materials, dtype=np.int32),
    )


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
def neck_ao_colors(vertices, rings, strength=0.16, center_y=-4.25, sigma=1.05):
    """Return subtle linear vertex-colour multipliers for the under-jaw neck shadow."""
    points = np.asarray(vertices, dtype=np.float64)
    profile = np.asarray(rings, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or profile.ndim != 2 or profile.shape[1] != 4:
        raise ValueError("Expected neck vertices (N,3) and ring profile (R,4)")
    ys = points[:, 1]
    rz = np.interp(ys, profile[::-1, 0], profile[::-1, 3])
    zc = np.interp(ys, profile[::-1, 0], profile[::-1, 1])
    frontness = np.clip((points[:, 2] - zc) / np.maximum(rz, 1e-8), 0.0, 1.0)
    underjaw = np.exp(-0.5 * ((ys - float(center_y)) / max(float(sigma), 1e-6)) ** 2)
    shade = np.clip(1.0 - float(strength) * frontness * underjaw, 0.78, 1.0)
    return np.column_stack([shade, shade, shade, np.ones(len(points))]).astype(np.float32)


def build_neck(rings, sides=24, cap_bottom=True):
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

    if cap_bottom:
        # A visible open neck is undesirable in head-only renders. Cap the last
        # ring with an outward-facing low-poly fan; in the full avatar this cap
        # remains buried inside the shirt/collar.
        ring_base = (R - 1) * sides
        center_index = len(V)
        center_point = V[ring_base:ring_base + sides].mean(axis=0)
        V = np.vstack([V, center_point[None, :]])
        cap = []
        for j in range(sides):
            j2 = (j + 1) % sides
            tri = [center_index, ring_base + j2, ring_base + j]
            p0, p1, p2 = V[tri]
            normal = np.cross(p1 - p0, p2 - p0)
            if float(np.dot(normal, np.array([0.0, -1.0, 0.0]))) < 0.0:
                tri[1], tri[2] = tri[2], tri[1]
            cap.append(tri)
        F = np.vstack([F, np.asarray(cap, dtype=np.int64)])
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
def hairline_y(theta):
    """Периодическая Catmull–Rom линия роста: лоб, виски, бакенбарды, затылок."""
    anchors = np.array([
        [0.0, 6.0],
        [np.pi / 3.0, 4.25],
        [np.pi / 2.0, 3.25],
        [2.0 * np.pi / 3.0, -2.5],
        [np.pi, -6.0],
        [4.0 * np.pi / 3.0, -2.5],
        [3.0 * np.pi / 2.0, 3.25],
        [5.0 * np.pi / 3.0, 4.25],
    ], dtype=np.float64)
    ax, ay = anchors[:, 0], anchors[:, 1]
    values = np.mod(np.asarray(theta, dtype=np.float64), 2.0 * np.pi)
    flat = values.reshape(-1)
    output = np.empty_like(flat)
    n = len(ax)
    for k, value in enumerate(flat):
        i = int(np.searchsorted(ax, value, side="right") - 1)
        if i < 0:
            i = n - 1
        j = (i + 1) % n
        t0 = ax[i]
        t1 = ax[j] if j > i else ax[j] + 2.0 * np.pi
        local_value = value if value >= t0 else value + 2.0 * np.pi
        u = (local_value - t0) / max(t1 - t0, 1e-12)
        p0, p1 = ay[(i - 1) % n], ay[i]
        p2, p3 = ay[j], ay[(j + 1) % n]
        output[k] = 0.5 * (
            2.0 * p1
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u * u
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u * u * u
        )
    result = output.reshape(values.shape)
    return float(result) if result.ndim == 0 else result


def _prepare_ray_surface(head_front, head_back=None):
    """Precompute triangle data for ray projection against FaceSkin + SkullBack."""
    meshes = [head_front]
    if head_back is not None:
        meshes.append(head_back)
    triangles = []
    for vertices, faces in meshes:
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        if len(faces):
            triangles.append(vertices[faces])
    if not triangles:
        raise ValueError("Hair construction requires a non-empty head surface")
    tri = np.concatenate(triangles, axis=0)
    a = tri[:, 0]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    normals = np.cross(e1, e2)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return a, e1, e2, normals


def _raycast_head(origin, direction, ray_data):
    """Nearest positive ray/triangle intersection and outward triangle normal."""
    origin = np.asarray(origin, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64).copy()
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    a, e1, e2, normals = ray_data

    pvec = np.cross(np.broadcast_to(direction, e2.shape), e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    valid = np.abs(det) > 1e-10
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    tvec = origin[None, :] - a
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.einsum("ij,ij->i", np.broadcast_to(direction, e1.shape), qvec) * inv_det
    distance = np.einsum("ij,ij->i", e2, qvec) * inv_det
    valid &= (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1.0 + 1e-8) & (distance > 1e-7)
    if not np.any(valid):
        return None
    masked_distance = np.where(valid, distance, np.inf)
    index = int(np.argmin(masked_distance))
    t = float(masked_distance[index])
    normal = normals[index].copy()
    if float(np.dot(normal, direction)) < 0.0:
        normal *= -1.0
    return origin + direction * t, normal, t


def _hairline_surface_point(theta, target_y, origin, ray_data):
    """Project a hairline sample to the real head surface along its azimuth."""
    lo, hi = 0.002, 2.85
    best = None
    best_error = np.inf
    for _ in range(24):
        phi = 0.5 * (lo + hi)
        direction = np.array([
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
            np.sin(phi) * np.cos(theta),
        ], dtype=np.float64)
        hit = _raycast_head(origin, direction, ray_data)
        if hit is None:
            phi = min(hi, phi + 0.02)
            direction = np.array([
                np.sin(phi) * np.sin(theta), np.cos(phi), np.sin(phi) * np.cos(theta)
            ], dtype=np.float64)
            hit = _raycast_head(origin, direction, ray_data)
        if hit is None:
            continue
        error = abs(float(hit[0][1]) - float(target_y))
        if error < best_error:
            best, best_error = (hit, phi), error
        if float(hit[0][1]) > float(target_y):
            lo = phi
        else:
            hi = phi
    if best is None:
        raise RuntimeError("Could not project hairline onto the supplied head mesh")
    hit, phi = best
    if best_error > 1.25:
        raise RuntimeError("Hairline target is outside the head surface (Y error %.2f cm)" % best_error)
    return hit[0], hit[1], float(phi)


def build_hair(head_front=None, head_back=None, center=(0.0, -0.6, 0.6),
               n_az=24, n_rings=6, shell_offset=0.65, rim_offset=0.28,
               strand_count=5):
    """Build a scalp shell offset from the actual head surface, not an intersecting ellipsoid.

    head_front/head_back are (vertices, triangles) tuples. If omitted, a closed
    ellipsoid is created only for standalone previews and geometry tests.
    """
    if head_front is None:
        test_v, test_f = ellipsoid(0.0, -0.6, 0.6, 7.8, 8.3, 8.2, n_az=40, n_lat=18)
        head_front = (test_v, test_f)
        head_back = None

    origin = np.asarray(center, dtype=np.float64)
    ray_data = _prepare_ray_surface(head_front, head_back)
    thetas = np.arange(n_az, dtype=np.float64) * (2.0 * np.pi / n_az)
    boundary_hits, boundary_phis = [], []
    for theta in thetas:
        hit, normal, phi = _hairline_surface_point(
            float(theta), float(hairline_y(theta)), origin, ray_data
        )
        boundary_hits.append((hit, normal))
        boundary_phis.append(phi)
    boundary_phis = np.asarray(boundary_phis, dtype=np.float64)

    top_hit = _raycast_head(origin, np.array([0.0, 1.0, 0.0]), ray_data)
    if top_hit is None:
        raise RuntimeError("Could not find the crown point on the head mesh")
    vertices = [(top_hit[0] + top_hit[1] * shell_offset).tolist()]
    rings = []
    for ring_index in range(1, n_rings + 1):
        t = ring_index / float(n_rings)
        ring = []
        for j, theta in enumerate(thetas):
            if ring_index == n_rings:
                hit, normal = boundary_hits[j]
            else:
                phi = boundary_phis[j] * t
                direction = np.array([
                    np.sin(phi) * np.sin(theta),
                    np.cos(phi),
                    np.sin(phi) * np.cos(theta),
                ], dtype=np.float64)
                result = _raycast_head(origin, direction, ray_data)
                if result is None:
                    raise RuntimeError("Hair shell ray missed the head surface at ring %d" % ring_index)
                hit, normal = result[0], result[1]
            ring.append(hit + normal * shell_offset)
        ring = np.asarray(ring, dtype=np.float64)
        rings.append(ring)
        vertices.extend(ring.tolist())

    faces = []
    # Crown fan.
    for j in range(n_az):
        j2 = (j + 1) % n_az
        tri = [0, 1 + j, 1 + j2]
        p0, p1, p2 = (np.asarray(vertices[k]) for k in tri)
        normal = np.cross(p1 - p0, p2 - p0)
        if float(np.dot(normal, (p0 + p1 + p2) / 3.0 - origin)) < 0.0:
            tri[1], tri[2] = tri[2], tri[1]
        faces.append(tri)

    # Faceted scalp panels.
    for ring_index in range(n_rings - 1):
        upper = 1 + ring_index * n_az
        lower = upper + n_az
        for j in range(n_az):
            j2 = (j + 1) % n_az
            for tri in ([upper + j, lower + j2, upper + j2],
                        [upper + j, lower + j, lower + j2]):
                p0, p1, p2 = (np.asarray(vertices[k]) for k in tri)
                normal = np.cross(p1 - p0, p2 - p0)
                if float(np.dot(normal, (p0 + p1 + p2) / 3.0 - origin)) < 0.0:
                    tri[1], tri[2] = tri[2], tri[1]
                faces.append(tri)

    # Inner edge remains outside the head and forms a real lower rim.
    inner_start = len(vertices)
    for hit, normal in boundary_hits:
        vertices.append((hit + normal * rim_offset).tolist())
    outer_start = 1 + (n_rings - 1) * n_az
    for j in range(n_az):
        j2 = (j + 1) % n_az
        oa, ob = outer_start + j, outer_start + j2
        ia, ib = inner_start + j, inner_start + j2
        faces.extend([[oa, ob, ia], [ob, ib, ia]])

    # Angular forelocks are projected at both ends and lifted along local normals.
    front_angles = np.linspace(-0.60, 0.60, max(2, int(strand_count)))
    for k, angle in enumerate(front_angles):
        theta = float(angle % (2.0 * np.pi))
        j = int(round(theta * n_az / (2.0 * np.pi))) % n_az
        base_point, base_normal = boundary_hits[j]
        prev_point = rings[-1][(j - 1) % n_az]
        next_point = rings[-1][(j + 1) % n_az]
        width_axis = next_point - prev_point
        width_axis /= max(float(np.linalg.norm(width_axis)), 1e-12)

        base_y = float(hairline_y(theta))
        tip_y = max(5.20, base_y - (0.52 + 0.10 * (0.5 + 0.5 * np.cos(k * 1.7))))
        tip_hit, tip_normal, _ = _hairline_surface_point(theta, tip_y, origin, ray_data)
        # Lift the fringe farther than the cap: lateral corners span a curved
        # surface, so a small extra normal offset prevents them cutting into the brow.
        base = base_point + base_normal * 0.45
        tip = tip_hit + tip_normal * 0.82
        half_width, tip_width = 0.66, 0.34
        front_points = [
            base - width_axis * half_width,
            base + width_axis * half_width,
            tip + width_axis * tip_width,
            tip - width_axis * tip_width,
        ]
        back_points = [
            front_points[0] - base_normal * 0.18,
            front_points[1] - base_normal * 0.18,
            front_points[2] - tip_normal * 0.18,
            front_points[3] - tip_normal * 0.18,
        ]
        start = len(vertices)
        vertices.extend([point.tolist() for point in front_points + back_points])
        faces.extend([
            [start + 0, start + 1, start + 2], [start + 0, start + 2, start + 3],
            [start + 5, start + 4, start + 7], [start + 5, start + 7, start + 6],
            [start + 0, start + 4, start + 5], [start + 0, start + 5, start + 1],
            [start + 1, start + 5, start + 6], [start + 1, start + 6, start + 2],
            [start + 2, start + 6, start + 7], [start + 2, start + 7, start + 3],
            [start + 3, start + 7, start + 4], [start + 3, start + 4, start + 0],
        ])

    # Short temple locks frame the front of each ear. They descend only to
    # y≈1.7 cm and remain in front of the auricle rather than covering it.
    for theta in (1.02, 2.0 * np.pi - 1.02):
        j = int(round(theta * n_az / (2.0 * np.pi))) % n_az
        base_point, base_normal = boundary_hits[j]
        prev_point = rings[-1][(j - 1) % n_az]
        next_point = rings[-1][(j + 1) % n_az]
        width_axis = next_point - prev_point
        width_axis /= max(float(np.linalg.norm(width_axis)), 1e-12)
        tip_hit, tip_normal, _ = _hairline_surface_point(
            theta, 1.72, origin, ray_data
        )
        base = base_point + base_normal * 0.45
        tip = tip_hit + tip_normal * 0.82
        half_width, tip_width = 0.42, 0.22
        front_points = [
            base - width_axis * half_width,
            base + width_axis * half_width,
            tip + width_axis * tip_width,
            tip - width_axis * tip_width,
        ]
        back_points = [
            front_points[0] - base_normal * 0.18,
            front_points[1] - base_normal * 0.18,
            front_points[2] - tip_normal * 0.18,
            front_points[3] - tip_normal * 0.18,
        ]
        start = len(vertices)
        vertices.extend([point.tolist() for point in front_points + back_points])
        faces.extend([
            [start + 0, start + 1, start + 2], [start + 0, start + 2, start + 3],
            [start + 5, start + 4, start + 7], [start + 5, start + 7, start + 6],
            [start + 0, start + 4, start + 5], [start + 0, start + 5, start + 1],
            [start + 1, start + 5, start + 6], [start + 1, start + 6, start + 2],
            [start + 2, start + 6, start + 7], [start + 2, start + 7, start + 3],
            [start + 3, start + 7, start + 4], [start + 3, start + 4, start + 0],
        ])

    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def hair_surface_clearance(vertices, head_front, head_back=None, center=(0.0, -0.6, 0.6)):
    """Radial clearance of hair vertices from the supplied head surface, in cm."""
    origin = np.asarray(center, dtype=np.float64)
    ray_data = _prepare_ray_surface(head_front, head_back)
    points = np.asarray(vertices, dtype=np.float64)
    clearance = np.full(len(points), np.nan, dtype=np.float64)
    for i, point in enumerate(points):
        direction = point - origin
        distance = float(np.linalg.norm(direction))
        if distance <= 1e-10:
            continue
        hit = _raycast_head(origin, direction / distance, ray_data)
        if hit is not None:
            clearance[i] = distance - hit[2]
    return clearance