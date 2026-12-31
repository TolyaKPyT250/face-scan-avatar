# -*- coding: utf-8 -*-
"""Видимая тренировка модели на двух референсах.

Загружает 3D-риг (1790 вершин, 44 морфинга, глаза) и проигрывает по кадрам
оба референса (frames_video2_2fps и frames_video_ref). Для каждого кадра:
  - числит веса морфингов из blendshapes
  - применяет морфинги к базовой сетке
  - рендерит лицо
  - показывает окно: слева кадр референса, справа рендер модели, внизу прогресс и веса

Управление: q — выход.
"""
import os, sys, time, json
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
sys.path.insert(0, ROOT)
from softrender import vertex_normals, look_rotation, rasterize

# ---------- загрузка модели ----------
S = np.load(os.path.join(DATA_DIR, "shape_sub.npz"))
V_base = S["V"].astype(np.float64)
tris = S["tris"].astype(np.int64)
UVd = np.load(os.path.join(DATA_DIR, "uv_data.npz"))
uv_face = UVd["uv"].astype(np.float32)
R = np.load(os.path.join(DATA_DIR, "rig_data.npz"), allow_pickle=False)
names = [str(x) for x in R["names"]]
deltas = R["deltas"].astype(np.float64)
w_jaw = R["w_jaw"].astype(np.float64)
_eyeL_v = R["eyeL_v"].astype(np.float64); _eyeL_uv = R["eyeL_uv"].astype(np.float32); _eyeL_f = R["eyeL_f"].astype(np.int64)
_eyeR_v = R["eyeR_v"].astype(np.float64); _eyeR_uv = R["eyeR_uv"].astype(np.float32); _eyeR_f = R["eyeR_f"].astype(np.int64)

def load_tex(path, size=None):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA) if size else img

tex_face = load_tex(os.path.join(DATA_DIR, "face_albedo_v2.png" if os.path.exists(os.path.join(DATA_DIR, "face_albedo_v2.png")) else "face_albedo.png"), (512, 512))
tex_eye = load_tex(os.path.join(DATA_DIR, "eye_albedo.png"), (256, 128))


# ---------- фикс весов jawOpen: рот открывается, а не только растягиваются губы ----------
from collections import Counter, defaultdict, deque


W_JAW_FIXED = w_jaw.copy()


def _fix_jaw_delta():
    """В rig_data веса w_jaw у верхней и нижней губы почти равны (0.39/0.40),
    поэтому jawOpen двигает обе губы одинаково. Строим веса по дугам петли рта
    (верхняя/нижняя) через BFS по рёбрам меша."""
    global W_JAW_FIXED
    ec = Counter()
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for u, w in ((a, b), (b, c), (c, a)):
            ec[(min(u, w), max(u, w))] += 1
    adj = defaultdict(set)
    for (a, b), c in ec.items():
        if c == 1:
            adj[a].add(b); adj[b].add(a)
    seen = set()
    loop = None
    for s in list(adj):
        if s in seen:
            continue
        lp = [s]; seen.add(s); prev = None; cur = s
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            lp.append(cur); seen.add(cur)
        P = V_base[lp]
        if len(lp) >= 30 and P[:, 2].mean() > 4.5 and -5.0 < P[:, 1].mean() < -3.5:
            loop = lp
            break
    if loop is None:
        return
    n = len(loop)
    cands = [i for i in loop if abs(V_base[i, 0]) < 0.12]
    top = max(cands, key=lambda i: V_base[i, 1])
    t0 = loop.index(top)
    loop = loop[t0:] + loop[:t0]
    upper = set(); lower = set()
    for p in range(n):
        if p == 0 or 1 <= p <= 9 or 31 <= p <= 39:
            upper.add(loop[p])
        elif 11 <= p <= 29:
            lower.add(loop[p])
    corners = {loop[10 % n], loop[30 % n]}
    adjm = [[] for _ in range(len(V_base))]
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        adjm[a] += [b, c]; adjm[b] += [a, c]; adjm[c] += [a, b]

    def bfs(src):
        d = np.full(len(V_base), -1, np.int32)
        dq = deque()
        for s in src:
            d[s] = 0; dq.append(s)
        while dq:
            u = dq.popleft()
            for w in adjm[u]:
                if d[w] < 0:
                    d[w] = d[u] + 1
                    dq.append(w)
        return d

    du = bfs(upper); dl = bfs(lower)
    w_arc = du.astype(np.float64) / np.maximum(1.0, (du + dl).astype(np.float64))
    w0 = w_jaw.copy()
    a = np.exp(-np.minimum(du, dl) / 2.5)
    w = (1 - a) * w0 + a * w_arc
    for u in upper:
        w[u] = 0.0
    for u in lower:
        w[u] = 1.0
    for c in corners:
        w[c] = 0.5
    W_JAW_FIXED = w.copy()
    jp = R["jaw_pivot"].astype(np.float64)
    th = np.radians(10.5)
    cc, ss = np.cos(th), np.sin(th)
    rel = V_base - jp
    delta = np.zeros_like(V_base)
    delta[:, 1] = rel[:, 1] * cc - rel[:, 2] * ss - rel[:, 1]
    delta[:, 2] = rel[:, 1] * ss + rel[:, 2] * cc - rel[:, 2]
    deltas[names.index("jawOpen")] = w[:, None] * delta


_fix_jaw_delta()

def apply_morphs(Vbase, weights, mlist):
    V = Vbase.copy()
    for j, v in enumerate(weights):
        if v > 0.001 and j < len(mlist):
            V = V + mlist[j] * v
    return V

def yaw_pitch_from_matrix(M):
    Rm = M[:3, :3]
    yaw = np.degrees(np.arctan2(Rm[2, 0], np.hypot(Rm[2, 1], Rm[2, 2])))
    pitch = np.degrees(np.arctan2(-Rm[2, 1], Rm[2, 2]))
    return yaw, pitch

_EYE_LOOPS = None


def _get_eye_loops():
    global _EYE_LOOPS
    if _EYE_LOOPS is None:
        ec = Counter()
        for t in tris:
            a, b, c = int(t[0]), int(t[1]), int(t[2])
            for u, w in ((a, b), (b, c), (c, a)):
                ec[(min(u, w), max(u, w))] += 1
        adj = defaultdict(set)
        for (a, b), cnt in ec.items():
            if cnt == 1:
                adj[a].add(b); adj[b].add(a)
        seen = set(); loops = []
        for s in list(adj):
            if s in seen:
                continue
            lp = [s]; seen.add(s); prev = None; cur = s
            while True:
                nxt = [n for n in adj[cur] if n != prev and n not in seen]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                lp.append(cur); seen.add(cur)
            loops.append(lp)
        l32 = [l for l in loops if len(l) == 32]
        ln = [l for l in l32 if V_base[l][:, 0].mean() > 0][0]
        rn = [l for l in l32 if V_base[l][:, 0].mean() < 0][0]
        _EYE_LOOPS = (ln, rn)
    return _EYE_LOOPS


def _fix_brow_eye_delta():
    """Брови и мимика рта не должны тянуть контур глазной щели: иначе поднятая бровь даёт
    скос глаз, а усиленная улыбка (вес ×3-4) схлопывает веки в щели."""
    loops = _get_eye_loops()
    lp = sorted(set(loops[0]) | set(loops[1]))
    for nm in ("browDownLeft", "browDownRight", "browInnerUp",
               "browOuterUpLeft", "browOuterUpRight",
               "mouthSmileLeft", "mouthSmileRight",
               "mouthFrownLeft", "mouthFrownRight",
               "cheekSquintLeft", "cheekSquintRight"):
        j = names.index(nm)
        deltas[j][lp] = 0.0
    # Улыбка (с усилением ×3-4) поднимает и кожу вокруг глаза: на весе 1.7 это +0.25*1.7 см,
    # кожа заезжает поверх глазного яблока (zbuf скина ближе яблока) — глаз превращается в щель.
    # Гасим дельты улыбки/щщёк вокруг глазных петель с плавным затуханием к периферии.
    allv = np.unique(np.concatenate(loops))
    dist = np.full(len(V_base), 1e9)
    for v in allv:
        dist = np.minimum(dist, np.linalg.norm(V_base - V_base[v], axis=1))
    f = np.clip((dist - 0.40) / 0.40, 0.0, 1.0)
    f = f * f * (3.0 - 2.0 * f)
    for nm in ("mouthSmileLeft", "mouthSmileRight",
               "cheekSquintLeft", "cheekSquintRight"):
        deltas[names.index(nm)] *= f[:, None]


_fix_brow_eye_delta()


def _fix_smile_delta():
    """Улыбка должна поднимать уголки рта сильнее середины губы: без правки центр губ
    (обе половины морфа складываются) задирается выше уголков и рот выгибается дугой ∩."""
    V = V_base
    ax = np.abs(V[:, 0])
    f = np.clip(0.05 + 0.95 * (ax - 0.5) / 1.8, 0.05, 1.0)
    boost = 1.0 + 0.55 * np.clip((ax - 1.4) / 1.0, 0.0, 1.0)
    lip = (V[:, 1] > -5.7) & (V[:, 1] < -2.9) & (ax < 2.6)
    for nm in ("mouthSmileLeft", "mouthSmileRight"):
        j = names.index(nm)
        d = deltas[j]
        m = lip & (d[:, 1] > 0)
        d[m, 1] *= (f * boost)[m]
    # база слегка асимметрична: уголок 61 (x=-2.46) ниже 291 (x=2.58) на 0.07 —
    # выравниваем подъём уголков, чтобы улыбка не была перекошена
    dy0 = V_base[61, 1] - V_base[291, 1]   # -0.07
    corr = abs(dy0) / 1.8 / 2.0            # на типичном весе улыбки 1.8
    deltas[names.index("mouthSmileRight")][61, 1] += corr
    deltas[names.index("mouthSmileLeft")][291, 1] -= corr


_fix_smile_delta()


# ---------- параметры складок (обучаются train_wrin.py) ----------
WRIN_DEFAULTS = {
    # сила от улыбки: st = clip((smile - sm0) / (sm1 - sm0), 0, 1)
    "sm0": 0.12, "sm1": 0.95,
    # носогубная дуга (доли span = |уголок - крыло носа|), x — наружу (умножается на side)
    "k0x": 0.04, "k0y": -0.05,    # старт от крыла носа
    "k1x": 0.03, "k1y": 0.35,     # контрольная 1
    "k2x": 0.26, "k2y": -0.04,    # контрольная 2 (у уголка рта)
    "k3x": 0.03, "k3y": 0.22,     # конец (ниже уголка)
    # широкая мягкая тень и тонкая линия складки
    "b_thick": 4.0, "b_dark": 0.26, "b_blur": 2.4,
    "c_thick": 2.0, "c_dark": 0.26, "c_blur": 1.0,
    "c_t0": 0.08, "c_t1": 0.92,
}


def wrin_params_path():
    for d in (DATA_DIR, ROOT):
        p = os.path.join(d, "wrin_params.json")
        if os.path.exists(p):
            return p
    return os.path.join(ROOT, "wrin_params.json")


def load_wrin_params():
    par = dict(WRIN_DEFAULTS)
    p = wrin_params_path()
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for k, v in saved.items():
                if k in par and isinstance(v, (int, float)):
                    par[k] = float(v)
        except Exception as e:
            print("[wrin] params load failed:", e)
    return par


def save_wrin_params(par, dirs=None):
    import json as _json
    out = []
    for d in (dirs or (ROOT,)):
        if not d or not os.path.isdir(d):
            continue
        p = os.path.join(d, "wrin_params.json")
        with open(p, "w", encoding="utf-8") as f:
            _json.dump({k: float(v) for k, v in par.items()}, f, ensure_ascii=False, indent=1)
        out.append(p)
    return out


WRIN_PARAMS = load_wrin_params()


def draw_wrin(img, xy, W0, H0, wrin, params=None):
    """Рисует складки/морщины поверх img (float BGR 0..1, изменяется на месте).
    Параметры — WRIN_PARAMS или словарь params."""
    P = WRIN_PARAMS if params is None else params

    def _bez(p0, p1, p2, n=24):
        t = np.linspace(0, 1, n)[:, None]
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2

    def _bez3(p0, p1, p2, p3, n=32):
        t = np.linspace(0, 1, n)[:, None]
        return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 +
                3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)

    def _crease(pts, strength, thick=1, dark=0.16, blur=1.4, t0=0.0, t1=1.0):
        """Мягкая складка: тень от кожи вдоль кривой с затуханием на концах."""
        nonlocal img
        if strength <= 0.04 or dark <= 0.002:
            return
        n = len(pts)
        mm = np.zeros((H0, W0), np.float32)
        for i in range(n - 1):
            t = (i + 0.5) / max(1, n - 1)
            if t < t0 or t > t1:
                continue
            u = (t - t0) / max(1e-6, t1 - t0)
            wseg = float(np.sin(np.pi * u) ** 0.7)
            seg = np.zeros((H0, W0), np.float32)
            p0 = tuple(int(v) for v in np.round(pts[i]))
            p1 = tuple(int(v) for v in np.round(pts[i + 1]))
            cv2.line(seg, p0, p1, 1.0, max(1, int(round(thick))), cv2.LINE_AA)
            mm = np.maximum(mm, seg * wseg)
        if float(blur) > 0.05:
            mm = cv2.GaussianBlur(mm, (0, 0), float(blur))
        img *= (1.0 - float(dark) * float(min(1.0, strength)) * mm[..., None])

    smL = float(wrin.get('smileL', 0.0)); smR = float(wrin.get('smileR', 0.0))
    wdL = float(wrin.get('wideL', 0.0)); wdR = float(wrin.get('wideR', 0.0))
    sqL = float(wrin.get('squintL', 0.0)); sqR = float(wrin.get('squintR', 0.0))
    sm0 = float(P.get("sm0", 0.12)); sm1 = max(sm0 + 1e-3, float(P.get("sm1", 0.95)))
    # --- носогубные складки: кубическая дуга от крыла носа (129/358) вниз вдоль носа
    #     вокруг уголка рта (61/291) снаружи и чуть ниже него
    for side, p_nose, p_mouth, sm in (
            (-1, 129, 61, smL), (1, 358, 291, smR)):
        st = min(1.0, max(0.0, (sm - sm0) / (sm1 - sm0)))
        if st > 0.05:
            a = xy[p_nose].astype(np.float64); b = xy[p_mouth].astype(np.float64)
            span = max(1e-6, float(np.hypot(*(b - a))))
            p0 = a + np.array([side * P["k0x"] * span, P["k0y"] * span])
            c1 = a + np.array([side * P["k1x"] * span, P["k1y"] * span])
            c2 = b + np.array([side * P["k2x"] * span, P["k2y"] * span])
            p3 = b + np.array([side * P["k3x"] * span, P["k3y"] * span])
            pts = _bez3(p0, c1, c2, p3)
            # широкая мягкая тень — объём щеки над складкой
            _crease(pts, st, thick=P["b_thick"], dark=P["b_dark"], blur=P["b_blur"])
            # сама складка — тоньше, концы растворяются
            _crease(pts, st, thick=P["c_thick"], dark=P["c_dark"], blur=P["c_blur"],
                    t0=P["c_t0"], t1=P["c_t1"])
    # --- подглазные складки при прищуре (улыбка глазами)
    for side, inner, outer, low, wd, sq in (
            (-1, 133, 33, 145, wdL, sqL), (1, 362, 263, 374, wdR, sqR)):
        st = min(1.0, max(wd * 2.5, sq * 1.15))
        if st > 0.18:
            a = xy[inner].astype(np.float64); b = xy[outer].astype(np.float64)
            lo = xy[low].astype(np.float64)
            ctr = lo + np.array([0.0, 0.03 * abs(b[0] - a[0])])
            pts = _bez(a + (b - a) * 0.12, ctr, b - (b - a) * 0.10)
            _crease(pts, st, thick=2, dark=0.16, blur=1.5)
    # --- «гусиные лапки» у внешних уголков глаз при сильном прищуре
    for side, outer, inner, sq in (
            (-1, 33, 133, sqL), (1, 263, 362, sqR)):
        st = min(1.0, max(0.0, (sq - 0.30) * 1.6))
        if st > 0.05:
            o = xy[outer].astype(np.float64); i_ = xy[inner].astype(np.float64)
            dx = o[0] - i_[0]; dy = o[1] - i_[1]
            ln = max(1e-6, (dx * dx + dy * dy) ** 0.5)
            ux, uy = dx / ln, dy / ln
            for ang, sl in ((-0.40, 0.8), (0.05, 1.0), (0.50, 0.8)):
                ca, sa = np.cos(ang), np.sin(ang)
                vx = ux * ca - uy * sa; vy = ux * sa + uy * ca
                p0 = o + np.array([vx, vy]) * 0.02 * ln
                p1 = p0 + np.array([vx, vy]) * 0.14 * ln
                _crease(np.array([p0, p1]), st * sl, thick=1, dark=0.14, blur=0.9)
    return img


def render_face(V, tris_, uv, tex, yaw=0.0, pitch=0.0, W=480, H=360,
                eyeV=None, eyeF=None, eyeUv=None, internal=None, anchor=None, eye_m=None,
                mouth_open=0.0, wrin=None):
    W0, H0 = int(W * (internal or 1.0)), int(H * (internal or 1.0))
    if anchor is not None:
        center, scale = anchor
    else:
        center = (V.min(0) + V.max(0)) / 2
        ext = (V.max(0) - V.min(0))
        scale = 0.86 * min(W0, H0) / ext.max()
    Rm = look_rotation(yaw, pitch)
    Vc = (V - center) @ Rm.T
    xy = np.stack([W0 / 2 + scale * Vc[:, 0], H0 / 2 - scale * Vc[:, 1]], 1)
    depth = -Vc[:, 2]
    vn = vertex_normals(V, tris_)
    abuf, zbuf, mask = rasterize(xy, depth, vn, tris_, W0, H0)
    L = np.array([0.3, 0.35, 0.9], float); L /= np.linalg.norm(L)
    shade = 0.55 + 0.45 * np.clip(np.clip(abuf @ L, -1, 1) * 0.5 + 0.5, 0, 1)
    th, tw = tex.shape[:2]
    uvpix = uv * np.array([tw, th], np.float32)
    uvbuf, _, _ = rasterize(xy, depth, uvpix, tris_, W0, H0)
    mapx = np.clip(uvbuf[..., 0] - 0.5, 0, tw - 1).astype(np.float32)
    mapy = np.clip(uvbuf[..., 1] - 0.5, 0, th - 1).astype(np.float32)
    col = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR).astype(np.float32) / 255.0
    img = np.clip(col * shade[..., None], 0, 1)
    if eyeV is not None:
        loops = _get_eye_loops()
        for k, (ve, vf, vu) in enumerate(zip(eyeV, eyeF, eyeUv)):
            side = 'L' if k == 0 else 'R'
            blink = squint = wide = 0.0
            if eye_m is not None:
                blink = float(eye_m.get('blink' + side, 0.0))
                squint = float(eye_m.get('squint' + side, 0.0))
                wide = float(eye_m.get('wide' + side, 0.0))
            Vc2 = (ve - center) @ Rm.T
            xy2 = np.stack([W0 / 2 + scale * Vc2[:, 0], H0 / 2 - scale * Vc2[:, 1]], 1)
            d2 = -Vc2[:, 2]
            n2 = vertex_normals(ve, vf)
            ab2, zb2, m2 = rasterize(xy2, d2, n2, vf, W0, H0)
            sh2 = 0.55 + 0.45 * np.clip(np.clip(ab2 @ L, -1, 1) * 0.5 + 0.5, 0, 1)
            uv2 = vu * np.array([256, 128], np.float32)
            ub2, _, _ = rasterize(xy2, d2, uv2, vf, W0, H0)
            mx2 = np.clip(ub2[..., 0] - 0.5, 0, 255).astype(np.float32)
            my2 = np.clip(ub2[..., 1] - 0.5, 0, 127).astype(np.float32)
            ec = cv2.remap(tex_eye, mx2, my2, cv2.INTER_LINEAR).astype(np.float32) / 255.0
            # проём глазницы = петля-дырка в меше лица (двигается морфами век)
            poly = np.round(xy[loops[k]]).astype(np.int32)
            ap = np.zeros((H0, W0), np.uint8)
            cv2.fillPoly(ap, [poly], 1)
            apb = ap.astype(bool)
            vis = m2 & (zb2 < zbuf) & apb
            img[vis] = np.clip(ec[vis] * sh2[vis, None], 0, 1)
            zbuf[vis] = zb2[vis]
            lid_frac = min(1.0, blink * 1.05)
            sq_frac = min(0.45, squint * 0.35)
            if lid_frac > 0.01 or sq_frac > 0.01:
                ys_, xs_ = np.where(apb)
                if xs_.size:
                    xc0 = (int(xs_.min()) + int(xs_.max())) / 2.0
                    half = max(1.0, (int(xs_.max()) - int(xs_.min())) / 2.0)
                    top_all = int(ys_.min())
                    band = img[max(0, top_all - 6):max(1, top_all - 1),
                               int(xs_.min()):int(xs_.max()) + 1]
                    if band.size:
                        lid_col = band.reshape(-1, 3).mean(0).astype(np.float32)
                    else:
                        lid_col = np.array([0.78, 0.68, 0.55], np.float32)
                    lid_col = np.clip(lid_col * 0.95, 0, 1)
                    for x in np.unique(xs_):
                        col = np.where(apb[:, x])[0]
                        if col.size < 2:
                            continue
                        top, bot = int(col.min()), int(col.max())
                        span = bot - top
                        nx = (x - xc0) / half
                        arc = max(0.0, 1.0 - nx * nx)
                        if lid_frac > 0.0:
                            dep = int(round(lid_frac * span * (0.55 + 0.45 * arc)))
                            lb = min(bot, top + dep)
                            if lb > top:
                                img[top:lb + 1, x] = lid_col
                                img[lb, x] = np.clip(lid_col * 0.68, 0, 1)
                        if sq_frac > 0.0:
                            dep2 = int(round(sq_frac * span * 0.6))
                            ub_ = max(top, bot - dep2)
                            if ub_ < bot:
                                img[ub_:bot + 1, x] = lid_col
    if mouth_open is not None and mouth_open > 0.03:
        # тёмная полость рта — появляется, когда челюсть опущена
        mo = float(mouth_open)
        cx, cy = 145.0, 163.0
        mw = 0.5 * (W0 * 0.30)
        mh = mo * (H0 * 0.16) + 2.0
        mouth_mask = np.zeros((H0, W0), np.uint8)
        cv2.ellipse(mouth_mask, (int(cx), int(cy)), (int(mw), int(mh)), 0, 0, 360, 1, -1)
        interior = np.array([0.035, 0.055, 0.075], np.float32)  # BGR: тёмно-бордово
        rim = np.array([0.55, 0.28, 0.18], np.float32)
        # тёмная полость
        img[mouth_mask.astype(bool)] = interior
        # красноватая кайма по нижнему краю (нижняя губа)
        rim_mask = np.zeros((H0, W0), np.uint8)
        cv2.ellipse(rim_mask, (int(cx), int(cy)), (int(mw * 0.86), int(mh * 0.55)), 0, 0, 360, 1, -1)
        rim_inner = np.zeros((H0, W0), np.uint8)
        cv2.ellipse(rim_inner, (int(cx), int(cy) - int(mh * 0.45)), (int(mw * 0.70), int(mh * 0.38)), 0, 0, 360, 1, -1)
        rim_ring = (rim_mask.astype(bool) & ~rim_inner.astype(bool))
        img[rim_ring] = interior * 0.6 + rim * 0.4
    if wrin:
        draw_wrin(img, xy, W0, H0, wrin)
    out = (img[..., ::-1] * 255).astype(np.uint8)
    if (internal or 1.0) < 1.0 and (W0, H0) != (W, H):
        out = cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
    return out, mask

# ---------- якорь ----------
_ext0 = (V_base.max(0) - V_base.min(0)).max()
_center0 = (V_base.min(0) + V_base.max(0)) / 2
_W0, _H0 = int(480 * 0.6), int(360 * 0.6)
_anchor = (_center0, 0.86 * min(_W0, _H0) / _ext0)

# ---------- загрузка референсов ----------
REFS = [
    ("frames_video2_2fps", "landmarks_video2_2fps.npz"),
    ("frames_video_ref", "landmarks_video_ref.npz"),
]
refs = []
for frames_dir, npz_name in REFS:
    p = os.path.join(DATA_DIR, npz_name)
    if not os.path.exists(p) and DATA_DIR != ROOT:
        p = os.path.join(ROOT, npz_name)
    if not os.path.exists(p):
        continue
    d = np.load(p, allow_pickle=False)
    ok = d["ok"].astype(bool)
    files = d["files"]
    mat = d["mat"][ok]
    bs = d["bs"][ok]
    names_ref = [str(x) for x in d["bs_names"]]
    idx_map = {n: names_ref.index(n) for n in names if n in names_ref}
    fd = os.path.join(DATA_DIR, frames_dir)
    if not os.path.isdir(fd):
        fd = os.path.join(ROOT, frames_dir)
    frames_full = [os.path.join(fd, f) for f in files[ok]]
    refs.append({
        "name": frames_dir,
        "frames": frames_full,
        "mat": mat,
        "bs": bs,
        "names_ref": names_ref,
        "idx_map": idx_map,
    })

def render_frame(ref, i):
    mat = ref["mat"][i]
    bs = ref["bs"][i]
    yaw, pitch = yaw_pitch_from_matrix(mat)
    weights = np.zeros(44, np.float32)
    for n, idx in ref["idx_map"].items():
        weights[names.index(n)] = bs[idx]
    Vlive = apply_morphs(V_base, weights, deltas)
    eye_m = {
        "blinkL": float(weights[8]), "blinkR": float(weights[9]),
        "squintL": float(weights[10]), "squintR": float(weights[11]),
        "wideL": float(weights[12]), "wideR": float(weights[13]),
    }
    ren, _ = render_face(
        Vlive, tris, uv_face, tex_face, yaw=yaw, pitch=pitch,
        eyeV=(_eyeL_v, _eyeR_v), eyeF=(_eyeL_f, _eyeR_f), eyeUv=(_eyeL_uv, _eyeR_uv),
        internal=0.6, anchor=_anchor, eye_m=eye_m,
        wrin={
            "smileL": float(weights[names.index("mouthSmileLeft")]),
            "smileR": float(weights[names.index("mouthSmileRight")]),
            "wideL": float(weights[12]), "wideR": float(weights[13]),
            "squintL": float(weights[10]), "squintR": float(weights[11]),
        },
    )
    return ren, weights, bs, yaw, pitch


def main():
    print("[train] model: 1790 verts + 44 morphs + eyes")
    print("[train] refs:", [r["name"] for r in refs])
    total = sum(len(r["frames"]) for r in refs)
    done = 0
    win = "Face Rig Training"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 920, 480)
    out_dir = os.path.join(ROOT, "train_out")
    os.makedirs(out_dir, exist_ok=True)
    print("[train] watch window stays open - press q in it to quit")
    pass_n = 1
    while True:
        for ref_i, ref in enumerate(refs):
            print("\n[pass %d] ref %d/2: %s" % (pass_n, ref_i + 1, ref["name"]))
            for i, fp in enumerate(ref["frames"]):
                ren, weights, bs, yaw, pitch = render_frame(ref, i)
                done += 1
                active = [names[j] for j in range(44) if weights[j] > 0.05]
                try:
                    arr = np.fromfile(fp, dtype=np.uint8)
                    src = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                except Exception:
                    src = None
                if src is not None and src.size:
                    src_th = cv2.resize(src, (430, 250))
                else:
                    src_th = np.full((250, 430, 3), 40, np.uint8)
                panel = np.zeros((420, 480 + 430, 3), np.uint8)
                ren_resized = cv2.resize(ren, (480, 360))
                panel[30:390, 0:480] = ren_resized
                panel[30:280, 480:910] = src_th
                cv2.putText(panel, "pass %d | %s  frame %d/%d" % (pass_n, ref["name"], i + 1, len(ref["frames"])),
                            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
                active_str = ", ".join(active) if active else "(neutral)"
                cv2.putText(panel, "active: %s" % active_str[:78], (10, 398), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (180, 230, 180), 1)
                cv2.putText(panel, "yaw=%+.1f pitch=%+.1f" % (yaw, pitch), (10, 414), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 220, 255), 1)
                prog = (done % total) / total
                bar_w = int(880 * prog)
                cv2.rectangle(panel, (10, 419), (890, 430), (40, 40, 40), -1)
                cv2.rectangle(panel, (10, 419), (10 + bar_w, 430), (0, 200, 100), -1)
                cv2.imshow(win, panel)
                k = cv2.waitKey(1) & 0xFF
                time.sleep(0.15)
                if i % 20 == 0 or i == len(ref["frames"]) - 1:
                    out_path = os.path.join(out_dir, "%s_pass%d_%03d.png" % (ref["name"], pass_n, i))
                    cv2.imencode(".png", ren)[1].tofile(out_path)
                if k == ord("q"):
                    print("[train] quit by q — %d frames rendered" % done)
                    cv2.destroyAllWindows()
                    return
        pass_n += 1
        print("[train] pass %d done — looping. q to quit" % (pass_n - 1))
        time.sleep(0.4)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

