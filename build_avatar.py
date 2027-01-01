# -*- coding: utf-8 -*-
"""Сборка аватара (GLB v3): неизменённое сканированное лицо с морфами,
глаза, полость рта, зубы, язык, low-poly волосы, затылок, шея и процедурное тело.
Лицо и тело используют общий CharacterSkeleton; экспортируются rigged/animated GLB."""
import os, sys, json, re, struct
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or os.path.join(ROOT, "profiles", "Толик (основное)")
os.environ["FACE_DATA_DIR"] = DATA_DIR
sys.path.insert(0, ROOT)
import avatar_geo as ag
import body_rig as br
import body_mesh as bm
import hand_geo as hg

SCALE = 0.01  # см -> м
HEAD_ONLY = os.environ.get("AVATAR_HEAD_ONLY", "").strip().lower() in ("1", "true", "yes", "on")

S = np.load(os.path.join(DATA_DIR, "shape_sub.npz"))
V = S["V"].astype(np.float64)
tris = S["tris"].astype(np.int64)
UVd = np.load(os.path.join(DATA_DIR, "uv_data.npz"))
uv = UVd["uv"].astype(np.float32)
R = np.load(os.path.join(DATA_DIR, "rig_data.npz"), allow_pickle=False)
names = [str(x) for x in R["names"]]
M = len(names)
w_jaw_raw = R["w_jaw"].astype(np.float64)
eyeL_v = R["eyeL_v"].astype(np.float64); eyeL_uv = R["eyeL_uv"].astype(np.float32); eyeL_f = R["eyeL_f"].astype(np.int64)
eyeR_v = R["eyeR_v"].astype(np.float64); eyeR_uv = R["eyeR_uv"].astype(np.float32); eyeR_f = R["eyeR_f"].astype(np.int64)
eye_cL = R["eye_centerL"].astype(np.float64); eye_cR = R["eye_centerR"].astype(np.float64)
eye_r = float(R["eye_r"])
head_pivot = R["head_pivot"].astype(np.float64)
jaw_pivot = R["jaw_pivot"].astype(np.float64)

# ---------- исправленные морфы из train_refs (jawOpen по дугам рта, брови-глаза, улыбка) ----------
import train_refs as tr
deltas = np.array(tr.deltas, dtype=np.float64)  # cm
wfix = np.array(tr.W_JAW_FIXED, dtype=np.float64)


def rotx_delta(P, pivot, deg):
    a = np.radians(deg)
    y = P[:, 1] - pivot[1]; z = P[:, 2] - pivot[2]
    out = np.zeros_like(P)
    out[:, 1] = y * (np.cos(a) - 1.0) - z * np.sin(a)
    out[:, 2] = y * np.sin(a) + z * (np.cos(a) - 1.0)
    return out


def jaw_deltas(P, wj, pivot):
    """(M, n, 3) — вклад челюстных морфов (как у лица, умноженный на вес wj)."""
    D = np.zeros((M, len(P), 3), np.float64)
    for nm, vec in (("jawLeft", [0.4, 0.0, 0.0]), ("jawRight", [-0.4, 0.0, 0.0]), ("jawForward", [0.0, 0.0, 0.45])):
        if nm in names:
            D[names.index(nm)] = wj[:, None] * np.array(vec)[None, :]
    if "jawOpen" in names:
        D[names.index("jawOpen")] = wj[:, None] * rotx_delta(P, pivot, 10.5)
    return D


# у лица переопределяем jawLeft/Right/Forward на исправленные веса (для согласованности с костью)
for nm, vec in (("jawLeft", [0.4, 0.0, 0.0]), ("jawRight", [-0.4, 0.0, 0.0]), ("jawForward", [0.0, 0.0, 0.45])):
    if nm in names:
        deltas[names.index(nm)] = wfix[:, None] * np.array(vec)[None, :]
deltas[names.index("jawOpen")] = np.array(tr.deltas[names.index("jawOpen")], dtype=np.float64)

# ---------- параметры «Создания персонажа» (AVATAR_PARAMS -> JSON) ----------
import character_params as cp
PARAMS = {}
pj = os.environ.get("AVATAR_PARAMS")
if pj and os.path.exists(pj):
    with open(pj, "r", encoding="utf-8") as f:
        PARAMS = json.load(f)
if PARAMS:
    V0 = V.copy(); D0 = deltas.copy()
    V = cp.deform(V0, PARAMS, w=wfix)
    deltas = np.zeros_like(D0)
    for _m in range(M):
        deltas[_m] = cp.deform(V0 + D0[_m], PARAMS, w=wfix) - V
    print("character params applied:", {k: round(float(v), 2) for k, v in PARAMS.items() if k != "name"})

# Параметры тела и единый порядок дополнительных humanoid-костей.
BODY_PARAMS = cp.body_kwargs(PARAMS) if PARAMS else None
BODY_BONES = br.bone_specs(BODY_PARAMS)
neck_pivot = np.array([0.0, -10.0, -1.0], dtype=np.float64)  # см

# ---------- GLB blob ----------
CT = {5120: ("i1", 1), 5121: ("u1", 1), 5122: ("i2", 2), 5123: ("u2", 2), 5125: ("u4", 4), 5126: ("f4", 4)}
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


class Blob:
    def __init__(self):
        self.data = bytearray(); self.views = []; self.accessors = []

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        off = len(self.data); self.data += raw
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        self.views.append(bv)
        return len(self.views) - 1

    def acc(self, arr, ctype, atype, count, minmax=False, target=None):
        buf = arr.tobytes(); bv = self.view(buf, target)
        a = {"bufferView": bv, "componentType": ctype, "count": int(count), "type": atype}
        if minmax:
            if arr.ndim == 1:
                a["min"] = [float(arr.min())]; a["max"] = [float(arr.max())]
            else:
                a["min"] = [float(x) for x in arr.min(0)]; a["max"] = [float(x) for x in arr.max(0)]
        self.accessors.append(a); return len(self.accessors) - 1


B = Blob()


def normals_of(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn


def prim(P_cm, idx, uv_, normals, joints, weights, material, morph_deltas, vertex_colors=None):
    """P_cm: (n,3) в см; morph_deltas: (M,n,3) в см; vertex_colors are linear."""
    P = (np.asarray(P_cm, np.float64) * SCALE).astype(np.float32)
    dm_all = np.asarray(morph_deltas, np.float64) * SCALE if morph_deltas is not None else np.zeros((M, len(P), 3))
    attributes = {
        "POSITION": B.acc(np.ascontiguousarray(P), 5126, "VEC3", len(P), minmax=True, target=ARRAY_BUFFER),
        "NORMAL": B.acc(np.ascontiguousarray(normals.astype(np.float32)), 5126, "VEC3", len(P), target=ARRAY_BUFFER),
        "TEXCOORD_0": B.acc(np.ascontiguousarray(uv_.astype(np.float32)), 5126, "VEC2", len(P), target=ARRAY_BUFFER),
        "JOINTS_0": B.acc(np.ascontiguousarray(joints), 5121, "VEC4", len(P), target=ARRAY_BUFFER),
        "WEIGHTS_0": B.acc(np.ascontiguousarray(weights), 5126, "VEC4", len(P), target=ARRAY_BUFFER),
    }
    if vertex_colors is not None:
        colors = np.asarray(vertex_colors, dtype=np.float32)
        if colors.shape == (len(P), 3):
            colors = np.column_stack([colors, np.ones(len(P), dtype=np.float32)])
        if colors.shape != (len(P), 4):
            raise ValueError("vertex_colors must have shape (N,3) or (N,4)")
        attributes["COLOR_0"] = B.acc(
            np.ascontiguousarray(colors), 5126, "VEC4", len(P), target=ARRAY_BUFFER
        )
    primj = {
        "attributes": attributes,
        "indices": B.acc(np.ascontiguousarray(idx.astype(np.uint32).reshape(-1)), 5125, "SCALAR", len(idx) * 3, target=ELEMENT_ARRAY_BUFFER),
        "material": material,
        "targets": [],
    }
    for m in range(M):
        dm = np.ascontiguousarray(dm_all[m].astype(np.float32))
        primj["targets"].append({"POSITION": B.acc(dm, 5126, "VEC3", len(P), minmax=True, target=ARRAY_BUFFER)})
    return primj


def jw(j_indices, w_array):
    """joints (n,4) uint8 и weights (n,4) float32 по списку (joint_idx, weight)."""
    n = len(w_array)
    J = np.zeros((n, 4), np.uint8); W = np.zeros((n, 4), np.float32)
    for k, (ji, wk) in enumerate(z_indices):
        pass
    return J, W


def skin_head_jaw(wj):
    J = np.zeros((len(wj), 4), np.uint8); J[:, 0] = 1; J[:, 1] = 2   # head=1, jaw=2
    W = np.zeros((len(wj), 4), np.float32); W[:, 0] = (1.0 - wj).astype(np.float32); W[:, 1] = wj.astype(np.float32)
    return J, W


# ---------- петли границ лица ----------
rim, hole, eyes = ag.get_loops(tris)
print("loops: rim", len(rim), "hole", len(hole), "eyes", [len(e) for e in eyes])

# Match non-photographic head surfaces to the median cheek/temple skin colour
# from this exact FaceSkin scan (not the often-shadowed outer boundary rim).
face_tex_file = "face_albedo_v2.png" if os.path.exists(os.path.join(DATA_DIR, "face_albedo_v2.png")) else "face_albedo.png"
face_tex = open(os.path.join(DATA_DIR, face_tex_file), "rb").read()
face_tex_pixels = cv2.imdecode(np.frombuffer(face_tex, dtype=np.uint8), cv2.IMREAD_COLOR)
if face_tex_pixels is None:
    raise RuntimeError("Could not decode the FaceSkin albedo texture")
face_tex_rgb = face_tex_pixels[:, :, ::-1].copy()
HEAD_SKIN_COLOR_SRGB = ag.sample_cheek_skin_color(V, uv, face_tex_rgb)
HEAD_SKIN_COLOR_LINEAR = ag.srgb_to_linear(HEAD_SKIN_COLOR_SRGB)
CONCHA_COLOR_LINEAR = ag.srgb_to_linear(np.array([0.48, 0.30, 0.30], dtype=np.float64))
print("head shell cheek tone sRGB:", np.round(HEAD_SKIN_COLOR_SRGB, 3).tolist(),
      "linear:", np.round(HEAD_SKIN_COLOR_LINEAR, 3).tolist())
w0_hole = wfix[hole]

# ---------- части ----------
parts = []  # (name, prim, extra info)

# 1. лицо
face_n = normals_of(V, tris)
Jf, Wf = skin_head_jaw(wfix)
parts.append(("FaceSkin", prim(V, tris, uv, face_n, Jf, Wf, 0, deltas)))

# 2. глаза
def eye_prim(P, Puv, F, cen, joint_idx):
    n = (P - cen); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    J = np.zeros((len(P), 4), np.uint8); J[:, 0] = joint_idx
    Wt = np.zeros((len(P), 4), np.float32); Wt[:, 0] = 1.0
    return prim(P, F, Puv, n.astype(np.float32), J, Wt, 1, np.zeros((M, len(P), 3)))


parts.append(("EyeL", eye_prim(eyeL_v, eyeL_uv, eyeL_f, eye_cL, 3)))
parts.append(("EyeR", eye_prim(eyeR_v, eyeR_uv, eyeR_f, eye_cR, 4)))

# 3. полость рта
Vm, Fm, wm, colm = ag.build_mouth_cavity(V, hole, w0_hole, n_rings=4)
cc = np.array([0.0, Vm[:, 1].mean(), Vm[:, 2].mean() - 1.2])
nm_norm = cc[None, :] - Vm
nm_norm /= np.maximum(np.linalg.norm(nm_norm, axis=1, keepdims=True), 1e-12)
uvm = np.full((len(Vm), 2), 0.5, np.float32)
Jm, Wm = skin_head_jaw(wm)
Dm = jaw_deltas(Vm, wm, jaw_pivot)
parts.append(("MouthInner", prim(Vm, Fm, uvm, nm_norm, Jm, Wm, 2, Dm)))

# 4. зубы верх/низ
Vtu, Ftu = ag.build_arch(-4.02, -4.60, x_half=2.02, z_front=5.50, thick=0.22, n=30, teeth=8, groove=0.05, scallop="bottom")
ntu = normals_of(Vtu, Ftu)
w_tu = np.zeros(len(Vtu))
Jtu, Wtu = skin_head_jaw(w_tu)
parts.append(("TeethUpper", prim(Vtu, Ftu, np.full((len(Vtu), 2), 0.5, np.float32), ntu, Jtu, Wtu, 4, jaw_deltas(Vtu, w_tu, jaw_pivot))))

Vtl, Ftl = ag.build_arch(-4.64, -5.22, x_half=1.94, z_front=5.38, thick=0.20, n=30, teeth=8, groove=0.05, scallop="top")
ntl = normals_of(Vtl, Ftl)
w_tl = np.ones(len(Vtl))
Jtl, Wtl = skin_head_jaw(w_tl)
parts.append(("TeethLower", prim(Vtl, Ftl, np.full((len(Vtl), 2), 0.5, np.float32), ntl, Jtl, Wtl, 4, jaw_deltas(Vtl, w_tl, jaw_pivot))))

# 5. язык
Vtg, Ftg = ag.build_tongue()
ntg = normals_of(Vtg, Ftg)
w_tg = np.ones(len(Vtg))
Jtg, Wtg = skin_head_jaw(w_tg)
Dtg = jaw_deltas(Vtg, w_tg, jaw_pivot)
if "tongueOut" in names:
    Dtg[names.index("tongueOut")] += np.array([0.0, -0.35, 1.8])[None, :]
parts.append(("Tongue", prim(Vtg, Ftg, np.full((len(Vtg), 2), 0.5, np.float32), ntg, Jtg, Wtg, 5, Dtg)))

# 7. затылок — строим до волос, чтобы волосы можно было проецировать на реальную поверхность.
Vsk, Fsk, tsk, colsk, ncol = ag.build_skull_back(V, rim, center=(0.0, -0.6, 0.6), radii=(7.8, 10.2, 10.0), n_rings=8)
# Keep broad planar facets on the rear skull instead of smooth ellipsoid shading.
skull_tri_indices = np.asarray(Fsk, dtype=np.int64).reshape(-1)
Vsk = np.asarray(Vsk, dtype=np.float64)[skull_tri_indices].copy()
tsk = np.asarray(tsk, dtype=np.float64)[skull_tri_indices].copy()
colsk = np.asarray(colsk, dtype=np.int64)[skull_tri_indices].copy()
Fsk = np.arange(len(Vsk), dtype=np.uint32).reshape(-1, 3)
nsk = normals_of(Vsk, Fsk)
uvsk = np.full((len(Vsk), 2), 0.5, dtype=np.float32)
w_sk = np.zeros(len(Vsk))
Jsk, Wsk = skin_head_jaw(w_sk)
parts.append(("SkullBack", prim(Vsk, Fsk, uvsk, nsk, Jsk, Wsk, 11, np.zeros((M, len(Vsk), 3)))))

# 7. Уши: объёмные low-poly раковины привязаны к реальной ширине лицевого скана.
Ve, Fe, Fme = ag.build_ears(V, rim, sides=10)
for ear_material, ear_name, output_material in ((3, "Ears", 11), (10, "EarConcha", 10)):
    selected = Fe[Fme == ear_material]
    if not len(selected):
        continue
    ear_source = selected.reshape(-1)
    Ve_flat = np.asarray(Ve, dtype=np.float64)[ear_source].copy()
    Fe_flat = np.arange(len(Ve_flat), dtype=np.uint32).reshape(-1, 3)
    Ne_flat = normals_of(Ve_flat, Fe_flat)
    Je, We = skin_head_jaw(np.zeros(len(Ve_flat), dtype=np.float64))
    parts.append((ear_name, prim(
        Ve_flat, Fe_flat, np.full((len(Ve_flat), 2), 0.5, np.float32),
        Ne_flat, Je, We, output_material, np.zeros((M, len(Ve_flat), 3))
    )))

# 6. Волосы: оболочка проецируется на FaceSkin + SkullBack и смещается наружу.
Vh, Fh = ag.build_hair(head_front=(V, tris), head_back=(Vsk, Fsk))
# Split vertices per triangle to retain the scalp's intentionally broad PS2 facets.
Vh = np.asarray(Vh, dtype=np.float64)[np.asarray(Fh, dtype=np.int64).reshape(-1)].copy()
Fh = np.arange(len(Vh), dtype=np.uint32).reshape(-1, 3)
nh = normals_of(Vh, Fh)
w_h = np.zeros(len(Vh))
Jh, Wh = skin_head_jaw(w_h)
parts.append(("Hair", prim(Vh, Fh, np.full((len(Vh), 2), 0.5, np.float32), nh, Jh, Wh, 6, np.zeros((M, len(Vh), 3)))))

# 8. шея
NECK_RINGS = [
    (-3.0, -1.3, 5.00, 4.70),
    (-6.2, -1.15, 4.92, 4.58),
    (-9.8, -0.85, 4.86, 4.52),
    (-13.0, -0.4, 4.82, 4.48),
]
Vnk, Fnk, ynk = ag.build_neck(NECK_RINGS, sides=16, cap_bottom=True)
nnk = normals_of(Vnk, Fnk)
w_head_nk = ag.smoothstep(-11.0, -3.0, ynk)
Jnk = np.zeros((len(Vnk), 4), np.uint8); Jnk[:, 0] = 0; Jnk[:, 1] = 1   # neck=0, head=1
Wnk = np.zeros((len(Vnk), 4), np.float32); Wnk[:, 0] = (1.0 - w_head_nk).astype(np.float32); Wnk[:, 1] = w_head_nk.astype(np.float32)
uvnk = np.full((len(Vnk), 2), 0.5, dtype=np.float32)
neck_colors = ag.neck_ao_colors(Vnk, NECK_RINGS, strength=0.16, center_y=-4.25, sigma=1.05)
parts.append(("Neck", prim(
    Vnk, Fnk, uvnk, nnk, Jnk, Wnk, 11, np.zeros((M, len(Vnk), 3)),
    vertex_colors=neck_colors
)))

body_prims = []
body_triangle_count = 0
if not HEAD_ONLY:
    # 9. Тело: параметрические лофты + отдельные low-poly кисти.
    body = bm.build_body(params=BODY_PARAMS)
    hands = hg.build_hands(BODY_PARAMS)
    Vb = np.vstack([body["V"], hands["V"]]).astype(np.float64)
    hand_offset = len(body["V"])
    Fb = np.vstack([body["F"], hands["F"] + hand_offset]).astype(np.int64)
    Fmb = np.concatenate([body["Fmat"], hands["Fmat"]]).astype(np.int64)
    Vb, Fb, Fmb = bm.connected_cleanup(Vb, Fb, Fmb, min_area=0.15)
    print("body loft cleanup:", len(Vb), "verts,", len(Fb), "triangles")
    body_triangle_count = int(len(Fb))
    
    # Весы рассчитываются на общей индексированной геометрии до triangle-soup
    # экспорта. Это сохраняет сглаживание по рёбрам, а нормали ниже делаются
    # плоскими для намеренно гранёного PS2-вида.
    Jb_all, Wb_all = br.skin_weights(
        Vb, body["params"], joint_offset=5, faces=Fb, smoothing_iterations=12
    )
    body_prims = []
    MAT_MAP = {bm.MAT_SKIN: 3, bm.MAT_SHIRT: 7, bm.MAT_PANTS: 8, bm.MAT_SHOES: 9}
    for mi, matidx in MAT_MAP.items():
        selected_faces = Fb[Fmb == mi]
        if not len(selected_faces):
            continue
        source_indices = selected_faces.reshape(-1)
        Pb = Vb[source_indices]
        Jb, Wb = Jb_all[source_indices], Wb_all[source_indices]
        F2 = np.arange(len(Pb), dtype=np.uint32).reshape(-1, 3)
    
        tri = Pb[F2]
        face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-12)
        Nb = np.repeat(face_normals, 3, axis=0)
    
        P = (Pb * SCALE).astype(np.float32)
        body_prims.append({
            "attributes": {
                "POSITION": B.acc(np.ascontiguousarray(P), 5126, "VEC3", len(P), minmax=True, target=ARRAY_BUFFER),
                "NORMAL": B.acc(np.ascontiguousarray(Nb.astype(np.float32)), 5126, "VEC3", len(P), target=ARRAY_BUFFER),
                "JOINTS_0": B.acc(np.ascontiguousarray(Jb), 5121, "VEC4", len(P), target=ARRAY_BUFFER),
                "WEIGHTS_0": B.acc(np.ascontiguousarray(Wb), 5126, "VEC4", len(P), target=ARRAY_BUFFER),
            },
            "indices": B.acc(np.ascontiguousarray(F2.reshape(-1)), 5125, "SCALAR", len(F2) * 3, target=ELEMENT_ARRAY_BUFFER),
            "material": matidx,
        })
    
else:
    print("AVATAR_HEAD_ONLY=1: body mesh is omitted; face, ears, hair, skull and neck remain visible.")

# ---------- скелет ----------
joints_world = [neck_pivot, head_pivot, jaw_pivot, eye_cL, eye_cR] + [
    np.asarray(pos, dtype=np.float64) for _, _, pos in BODY_BONES
]
ibm = np.zeros((len(joints_world), 16), np.float32)
for i, p in enumerate(joints_world):
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = -p[0] * SCALE; m[1, 3] = -p[1] * SCALE; m[2, 3] = -p[2] * SCALE
    ibm[i] = m.T.reshape(-1)
ibm_acc = B.acc(np.ascontiguousarray(ibm), 5126, "MAT4", len(joints_world))


def rel_m(p, parent):
    return [float(x) for x in ((p - parent) * SCALE)]


eye_tex = open(os.path.join(DATA_DIR, "eye_albedo.png"), "rb").read()
fv_face = B.view(face_tex); fv_eye = B.view(eye_tex)

# ---------- анимация ----------
def quat_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def build_clip(name, npz, jaw_node, eyeL_node, eyeR_node, weights_node=0):
    D = np.load(os.path.join(DATA_DIR, npz), allow_pickle=False)
    files = [str(x) for x in D["files"]]
    bs = D["bs"].astype(np.float64); bs_names = [str(x) for x in D["bs_names"]]
    ok = D["ok"].astype(bool); sel = np.where(ok)[0]
    ts = np.array([float(re.search(r"_t([0-9.]+)s", f).group(1)) for f in files])
    t_keys = np.maximum.accumulate(ts[sel].astype(np.float32)); K = len(sel)
    W = np.zeros((K, M), np.float32)
    for j, n in enumerate(names):
        if n in ("jawOpen", "jawLeft", "jawRight", "jawForward"):
            continue
        idx = bs_names.index(n) if n in bs_names else None
        if idx is not None:
            W[:, j] = np.clip(bs[sel, idx], 0.0, 1.0).astype(np.float32)
    jawOpen = np.clip(bs[sel, bs_names.index("jawOpen")], 0.0, 1.0)
    jawLeft = np.clip(bs[sel, bs_names.index("jawLeft")], 0.0, 1.0)
    jawRight = np.clip(bs[sel, bs_names.index("jawRight")], 0.0, 1.0)
    jawForward = np.clip(bs[sel, bs_names.index("jawForward")], 0.0, 1.0)
    qj = np.zeros((K, 4), np.float64)
    for i in range(K):
        open_a = np.radians(10.5) * jawOpen[i]
        roll_a = np.radians(4.5) * (jawLeft[i] - jawRight[i])
        qx = np.array([np.sin(open_a / 2), 0, 0, np.cos(open_a / 2)])
        qz = np.array([0, 0, np.sin(roll_a / 2), np.cos(roll_a / 2)])
        qj[i] = quat_mul(qz, qx)
    qj /= np.linalg.norm(qj, axis=1, keepdims=True)
    tx = ((jawLeft - jawRight) * 0.004).astype(np.float32)
    tz = (jawForward * 0.0045).astype(np.float32)
    base_jaw = (jaw_pivot - head_pivot) * SCALE
    Tj = np.column_stack([tx + float(base_jaw[0]), np.full(K, float(base_jaw[1]), np.float32), tz + float(base_jaw[2])]).astype(np.float32)
    qL = np.zeros((K, 4), np.float32); qR = np.zeros((K, 4), np.float32)
    for i in range(K):
        def g(n):
            return float(bs[sel[i], bs_names.index(n)])
        mx = np.radians(22.0)
        yawL = (g("eyeLookOutLeft") - g("eyeLookInLeft")) * mx
        pitchL = (g("eyeLookDownLeft") - g("eyeLookUpLeft")) * mx
        qL[i] = quat_mul(np.array([0, np.sin(yawL / 2), 0, np.cos(yawL / 2)]),
                         np.array([np.sin(pitchL / 2), 0, 0, np.cos(pitchL / 2)])).astype(np.float32)
        yawR = (g("eyeLookInRight") - g("eyeLookOutRight")) * mx
        pitchR = (g("eyeLookDownRight") - g("eyeLookUpRight")) * mx
        qR[i] = quat_mul(np.array([0, np.sin(yawR / 2), 0, np.cos(yawR / 2)]),
                         np.array([np.sin(pitchR / 2), 0, 0, np.cos(pitchR / 2)])).astype(np.float32)
    qL /= np.linalg.norm(qL, axis=1, keepdims=True)
    qR /= np.linalg.norm(qR, axis=1, keepdims=True)
    t_acc = B.acc(np.ascontiguousarray(t_keys), 5126, "SCALAR", K, minmax=True)
    w_acc = B.acc(np.ascontiguousarray(W.reshape(-1)), 5126, "SCALAR", K * M)
    qj_acc = B.acc(np.ascontiguousarray(qj.astype(np.float32)), 5126, "VEC4", K)
    tj_acc = B.acc(np.ascontiguousarray(Tj), 5126, "VEC3", K)
    ql_acc = B.acc(np.ascontiguousarray(qL), 5126, "VEC4", K)
    qr_acc = B.acc(np.ascontiguousarray(qR), 5126, "VEC4", K)
    return {
        "name": name,
        "samplers": [
            {"input": t_acc, "output": w_acc, "interpolation": "LINEAR"},
            {"input": t_acc, "output": qj_acc, "interpolation": "LINEAR"},
            {"input": t_acc, "output": tj_acc, "interpolation": "LINEAR"},
            {"input": t_acc, "output": ql_acc, "interpolation": "LINEAR"},
            {"input": t_acc, "output": qr_acc, "interpolation": "LINEAR"},
        ],
        "channels": [
            {"sampler": 0, "target": {"node": weights_node, "path": "weights"}},
            {"sampler": 1, "target": {"node": jaw_node, "path": "rotation"}},
            {"sampler": 2, "target": {"node": jaw_node, "path": "translation"}},
            {"sampler": 3, "target": {"node": eyeL_node, "path": "rotation"}},
            {"sampler": 4, "target": {"node": eyeR_node, "path": "rotation"}},
        ],
        "extras": {"jawOpenMaxDeg": 10.5, "jawRollMaxDeg": 4.5, "jawShiftXCM": 0.4, "jawShiftZCM": 0.45},
    }


clips = [build_clip("FaceClip_v1", "landmarks_2fps.npz", 3, 4, 5)]
clip_names = ["FaceClip_v1"]
if os.path.exists(os.path.join(DATA_DIR, "landmarks_vid2.npz")):
    clips.append(build_clip("FaceClip_v2", "landmarks_vid2.npz", 3, 4, 5))
    clip_names.append("FaceClip_v2")

# ---------- glTF ----------
ht = float(PARAMS.get("hair_tone", 0.35))
nodes = [
    {"name": "FaceMesh", "mesh": 0, "skin": 0},
    {"name": "Neck", "translation": [0.0, 0.0, 0.0], "children": [2]},
    {"name": "Head", "translation": rel_m(head_pivot, neck_pivot), "children": [3, 4, 5]},
    {"name": "Jaw", "translation": rel_m(jaw_pivot, head_pivot)},
    {"name": "LeftEye", "translation": rel_m(eye_cL, head_pivot)},
    {"name": "RightEye", "translation": rel_m(eye_cR, head_pivot)},
]
if not HEAD_ONLY:
    nodes.append({"name": "Body", "mesh": 1, "skin": 0})
# Hips — корень humanoid-скелета. Шея и голова остаются теми же узлами,
# но теперь являются потомками Chest, а не корнем всего скелета.
body_joint_nodes, _ = br.append_nodes(
    nodes, BODY_PARAMS, root_node_index=None,
    root_position_cm=(0.0, 0.0, 0.0), scale=SCALE
)
chest_node = body_joint_nodes[2]  # Hips -> Spine -> Chest
nodes[chest_node].setdefault("children", []).append(1)
nodes[1]["translation"] = rel_m(neck_pivot, BODY_BONES[2][2])
skin_joint_nodes = [1, 2, 3, 4, 5] + body_joint_nodes

gltf = {
    "asset": {"version": "2.0", "generator": ("Multitool face-scan avatar v3 (head-only: face scan + ears + faceted skull + neck)" if HEAD_ONLY else "Multitool face-scan avatar v3 (face scan + morphs + faceted low-poly loft body + articulated hands)")},
    "scene": 0,
    "scenes": [{"name": "Scene", "nodes": [0] + ([] if HEAD_ONLY else [6]) + [body_joint_nodes[0]]}],
    "nodes": nodes,
    "skins": [{"name": "CharacterSkeleton", "joints": skin_joint_nodes, "inverseBindMatrices": ibm_acc, "skeleton": body_joint_nodes[0]}],
    "meshes": ([{
        "name": "FaceHead",
        "primitives": [p for _, p in parts],
        "weights": [0.0] * M,
        "extras": {"targetNames": names, "morphCount": M, "clips": clip_names, "headOnly": bool(HEAD_ONLY)},
    }] + ([] if HEAD_ONLY else [{
        "name": "BodyMesh",
        "primitives": body_prims,
        "extras": {"description": "Faceted low-poly loft body, separate cuffs/sleeves, pants, shoes and articulated hand meshes", "triangleCount": body_triangle_count, "generator": "body_mesh.py + hand_geo.py"},
    }])) ,
    "materials": [
        {"name": "FaceSkin", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.62}, "doubleSided": True},
        {"name": "Eye", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "baseColorFactor": [0.92, 0.92, 0.92, 1], "metallicFactor": 0.0, "roughnessFactor": 0.38}},
        {"name": "MouthInner", "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.045, 0.045, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}, "doubleSided": True},
        {"name": "BodySkin", "pbrMetallicRoughness": {"baseColorFactor": [0.76, 0.57, 0.55, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.62}},
        {"name": "Teeth", "pbrMetallicRoughness": {"baseColorFactor": [0.93, 0.92, 0.88, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.35}},
        {"name": "Tongue", "pbrMetallicRoughness": {"baseColorFactor": [0.52, 0.14, 0.16, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.5}, "doubleSided": True},
        {"name": "Hair", "pbrMetallicRoughness": {"baseColorFactor": [0.05 + 0.40 * ht, 0.035 + 0.285 * ht, 0.025 + 0.175 * ht, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.8}, "doubleSided": True},
        {"name": "Shirt", "pbrMetallicRoughness": {"baseColorFactor": [0.43, 0.44, 0.46, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85}},
        {"name": "Pants", "pbrMetallicRoughness": {"baseColorFactor": [0.10, 0.105, 0.13, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.88}},
        {"name": "Shoes", "pbrMetallicRoughness": {"baseColorFactor": [0.18, 0.18, 0.19, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.7}},
        {"name": "EarConcha", "pbrMetallicRoughness": {"baseColorFactor": [float(CONCHA_COLOR_LINEAR[0]), float(CONCHA_COLOR_LINEAR[1]), float(CONCHA_COLOR_LINEAR[2]), 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.82}},
        {"name": "HeadSkin", "pbrMetallicRoughness": {"baseColorFactor": [float(HEAD_SKIN_COLOR_LINEAR[0]), float(HEAD_SKIN_COLOR_LINEAR[1]), float(HEAD_SKIN_COLOR_LINEAR[2]), 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.68}},
    ],
    "textures": [{"sampler": 0, "source": 0}, {"sampler": 0, "source": 1}],
    "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
    "images": [{"bufferView": fv_face, "mimeType": "image/png", "name": "face_albedo"},
               {"bufferView": fv_eye, "mimeType": "image/png", "name": "eye_albedo"}],
    "accessors": B.accessors,
    "bufferViews": B.views,
    "buffers": [{"byteLength": 0}],
}


def write_glb(path, gltf_obj, bin_bytes):
    while len(bin_bytes) % 4:
        bin_bytes += b"\x00"
    gltf_obj = json.loads(json.dumps(gltf_obj))
    gltf_obj["buffers"][0]["byteLength"] = len(bin_bytes)
    js = json.dumps(gltf_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    while len(js) % 4:
        js += b" "
    total = 12 + 8 + len(js) + 8 + len(bin_bytes)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(bin_bytes), 0x004E4942)); f.write(bytes(bin_bytes))
    print("wrote", path, "%.2f MB" % (total / 1e6))


data_now = bytes(B.data)
print("prims:", [nm for nm, _ in parts], "| body prims:", len(body_prims), "| clips:", clip_names)
OUT_DIR = os.environ.get("AVATAR_OUT_DIR") or DATA_DIR
os.makedirs(OUT_DIR, exist_ok=True)
if HEAD_ONLY:
    animated_name, rigged_name = "avatar_head_animated.glb", "avatar_head_rigged.glb"
else:
    animated_name, rigged_name = "avatar_animated.glb", "avatar_rigged.glb"
write_glb(os.path.join(OUT_DIR, animated_name), dict(gltf, animations=clips), data_now)
write_glb(os.path.join(OUT_DIR, rigged_name), gltf, data_now)
print("head-only mode:" if HEAD_ONLY else "full avatar mode:", "outputs", animated_name, "and", rigged_name)
print("done")
