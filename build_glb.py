# -*- coding: utf-8 -*-
"""Сборка GLB v2: лицо (3416 трейг, 43 морфа), глаза (2 сферы), полость рта.
Два клипа анимации: FaceClip_v1 (первый ролик 0-46.9с) и FaceClip_v2 (второй ролик 0-39.3с).
У всех примитивов меша одинаковое число morph targets (43) — требование spec glTF 2.0.
В клипе челюсть анимируется КОСТЬЮ jaw (rotation по jawOpen, roll по jawLeft/Right,
сдвиг z по jawForward); морф jaw* в клипе отключён (0). Глаза — кости eyeLeft/eyeRight.
"""
import os, json, re, struct
import numpy as np
import cv2
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softrender import vertex_normals

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
S = np.load(os.path.join(DATA_DIR, "shape_sub.npz"))
V = S["V"].astype(np.float64) * 0.01
tris = S["tris"].astype(np.int64)
UVd = np.load(os.path.join(DATA_DIR, "uv_data.npz"))
uv = UVd["uv"].astype(np.float32)
R = np.load(os.path.join(DATA_DIR, "rig_data.npz"), allow_pickle=False)
names = [str(x) for x in R["names"]]
deltas = (R["deltas"].astype(np.float64) * 0.01) if "deltas" in R.files else None
w_jaw = R["w_jaw"].astype(np.float64)
eyeL_v = R["eyeL_v"].astype(np.float64) * 0.01
eyeL_uv = R["eyeL_uv"].astype(np.float32); eyeL_f = R["eyeL_f"].astype(np.int64)
eyeR_v = R["eyeR_v"].astype(np.float64) * 0.01
eyeR_uv = R["eyeR_uv"].astype(np.float32); eyeR_f = R["eyeR_f"].astype(np.int64)
eye_cL = R["eye_centerL"].astype(np.float64) * 0.01
eye_cR = R["eye_centerR"].astype(np.float64) * 0.01
eye_r = float(R["eye_r"]) * 0.01
head_pivot = R["head_pivot"].astype(np.float64) * 0.01
jaw_pivot = R["jaw_pivot"].astype(np.float64) * 0.01
N = len(V); M = len(names); F = len(tris)

face_tex_file = "face_albedo_v2.png" if os.path.exists(os.path.join(DATA_DIR, "face_albedo_v2.png")) else "face_albedo.png"
face_tex = open(os.path.join(DATA_DIR, face_tex_file), "rb").read()
eye_tex = open(os.path.join(DATA_DIR, "eye_albedo.png"), "rb").read()
print("face tex %d bytes, eye tex %d bytes [%s]" % (len(face_tex), len(eye_tex), face_tex_file))

ZERO_TARGET = np.zeros((N, 3), np.float32)
ZERO_TARGET_EYE = np.zeros((len(eyeL_v), 3), np.float32)

class Blob:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []
    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        off = len(self.data)
        self.data += raw
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        self.views.append(bv)
        return len(self.views) - 1
    def acc(self, arr, ctype, atype, count, normalized=False, minmax=False, target=None):
        buf = arr.tobytes()
        bv = self.view(buf, target)
        a = {"bufferView": bv, "componentType": ctype, "count": int(count), "type": atype}
        if normalized:
            a["normalized"] = True
        if minmax:
            if arr.ndim == 1:
                a["min"] = [float(arr.min())]; a["max"] = [float(arr.max())]
            else:
                a["min"] = [float(x) for x in arr.min(0)]; a["max"] = [float(x) for x in arr.max(0)]
        self.accessors.append(a)
        return len(self.accessors) - 1

B = Blob()
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963

def normals_of(P, tris):
    fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn

def prim(P, idx, uv, normals, joints, weights, material, morph_deltas):
    """morph_deltas: (M, n, 3)."""
    primj = {
        "attributes": {
            "POSITION": B.acc(np.ascontiguousarray(P.astype(np.float32)), 5126, "VEC3", len(P), minmax=True, target=ARRAY_BUFFER),
            "NORMAL": B.acc(np.ascontiguousarray(normals.astype(np.float32)), 5126, "VEC3", len(P), target=ARRAY_BUFFER),
            "TEXCOORD_0": B.acc(np.ascontiguousarray(uv), 5126, "VEC2", len(P), target=ARRAY_BUFFER),
            "JOINTS_0": B.acc(np.ascontiguousarray(joints), 5121, "VEC4", len(P), target=ARRAY_BUFFER),
            "WEIGHTS_0": B.acc(np.ascontiguousarray(weights), 5126, "VEC4", len(P), target=ARRAY_BUFFER),
        },
        "indices": B.acc(np.ascontiguousarray(idx.astype(np.uint32).reshape(-1)), 5125, "SCALAR", len(idx) * 3, target=ELEMENT_ARRAY_BUFFER),
        "material": material,
        "targets": [],
    }
    for m in range(M):
        dm = np.ascontiguousarray(morph_deltas[m].astype(np.float32))
        primj["targets"].append({"POSITION": B.acc(dm, 5126, "VEC3", len(P), minmax=True, target=ARRAY_BUFFER)})
    return primj

Vf = V.astype(np.float32)
vn = normals_of(V, tris)
joints_face = np.zeros((N, 4), np.uint8); joints_face[:, 1] = 1
weights_face = np.zeros((N, 4), np.float32); weights_face[:, 0] = (1 - w_jaw).astype(np.float32); weights_face[:, 1] = w_jaw.astype(np.float32)
face_morphs = [deltas[m] for m in range(M)]
prim_face = prim(Vf, tris, uv, vn, joints_face, weights_face, 0, face_morphs)

def eye_prim(P, Puv, faces, cen, joint_idx):
    n = (P - cen)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    jn = np.zeros((len(P), 4), np.uint8); jn[:, 0] = joint_idx
    wt = np.zeros((len(P), 4), np.float32); wt[:, 0] = 1.0
    eye_morphs = [ZERO_TARGET_EYE for _ in range(M)]
    return prim(P, faces, Puv, n.astype(np.float32), jn, wt, 1, eye_morphs)

# полость рта
lip_inner = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
ring1 = V[np.array(lip_inner)]
c_lip = np.array([0.0, 0.5 * (V[13, 1] + V[14, 1]), ring1[:, 2].mean()])
def ring_xy(P, scale_xy, dz):
    R = P.copy()
    R[:, 0] = c_lip[0] + (P[:, 0] - c_lip[0]) * scale_xy
    R[:, 1] = c_lip[1] + (P[:, 1] - c_lip[1]) * scale_xy
    R[:, 2] = P[:, 2] - dz
    return R
ring2 = ring_xy(ring1, 0.72, 0.010); ring3 = ring_xy(ring1, 0.35, 0.026)
apex = (c_lip + np.array([0.0, -0.004, -0.030]))[None, :]
Vm = np.vstack([ring1, ring2, ring3, apex])
nm = 20; fm = []
for i in range(nm):
    j = (i + 1) % nm
    fm += [[i, j, nm + j], [i, nm + j, nm + i]]
    fm += [[nm + i, nm + j, 2 * nm + j], [nm + i, 2 * nm + j, 2 * nm + i]]
    fm += [[2 * nm + i, 2 * nm + j, 3 * nm]]
fm = np.array(fm, np.int64)
cc = np.array([0.0, c_lip[1], c_lip[2] - 0.012])
nm_norm = cc[None, :] - Vm
nm_norm /= np.maximum(np.linalg.norm(nm_norm, axis=1, keepdims=True), 1e-12)
uvm = np.full((len(Vm), 2), 0.5, np.float32)
t_ = np.clip((Vm[:, 1] - (c_lip[1] + 0.009)) / ((c_lip[1] - 0.012) - (c_lip[1] + 0.009)), 0, 1)
wj_m = (t_ * t_ * (3 - 2 * t_)).astype(np.float32)
jm = np.zeros((len(Vm), 4), np.uint8); jm[:, 0] = 0; jm[:, 1] = 1
wm = np.zeros((len(Vm), 4), np.float32); wm[:, 0] = 1 - wj_m; wm[:, 1] = wj_m
mouth_morphs = [np.zeros((len(Vm), 3), np.float32) for _ in range(M)]
prim_mouth = prim(Vm.astype(np.float32), fm, uvm, nm_norm.astype(np.float32), jm, wm, 2, mouth_morphs)

# ---------- зубы и язык (внутри воронки полости рта) ----------
def ellipsoid(cx, cy, cz, rx, ry, rz, n_az=24, n_lat=10):
    """Замкнутый эллипсоид (см. gen_body.py)."""
    V = [np.array([cx, cy + ry, cz], np.float64)]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        s, c = np.sin(phi), np.cos(phi)
        for j in range(n_az):
            theta = 2.0 * np.pi * j / n_az
            V.append(np.array([cx + rx * s * np.sin(theta), cy + ry * c, cz + rz * s * np.cos(theta)], np.float64))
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

# зубы (белая полоска над верхней губой): тонкий плоский эллипсоид
teethV, teethF = ellipsoid(0.0, c_lip[1] + 0.0015, c_lip[2] - 0.0015, 0.017, 0.0022, 0.0045)
teethN = normals_of(teethV, teethF)
teethU = np.full((len(teethV), 2), 0.5, np.float32)
teethJm = np.zeros((len(teethV), 4), np.uint8); teethJm[:, 0] = 0
teethW = np.zeros((len(teethV), 4), np.float32); teethW[:, 0] = 1.0
teethMorphs = [np.zeros((len(teethV), 3), np.float32) for _ in range(M)]
prim_teeth = prim(teethV.astype(np.float32), teethF, teethU, teethN.astype(np.float32), teethJm, teethW, 4, teethMorphs)

# язык: сплюснутый эллипсоид в нижней части воронки
tV, tF = ellipsoid(0.0, c_lip[1] - 0.0030, c_lip[2] - 0.0180, 0.014, 0.0065, 0.0115, n_az=20, n_lat=8)
tN = normals_of(tV, tF)
tU = np.full((len(tV), 2), 0.5, np.float32)
_t = np.clip((tV[:, 1] - (c_lip[1] + 0.009)) / ((c_lip[1] - 0.012) - (c_lip[1] + 0.009)), 0, 1)
_wj = (_t * _t * (3 - 2 * _t)).astype(np.float32)
tJm = np.zeros((len(tV), 4), np.uint8); tJm[:, 0] = 0; tJm[:, 1] = 1
tW = np.zeros((len(tV), 4), np.float32); tW[:, 0] = 1 - _wj; tW[:, 1] = _wj
tMorphs = [np.zeros((len(tV), 3), np.float32) for _ in range(M)]
prim_tongue = prim(tV.astype(np.float32), tF, tU, tN.astype(np.float32), tJm, tW, 5, tMorphs)

# ---------- волосы: капюшон челюстной кости (эллипсоидный купол) ----------
def dome(cx, cy, cz, rx, ry, rz, phi_max, n_az=36, n_phi=14):
    verts = [np.array([cx, cy + ry, cz], np.float64)]
    for i in range(1, n_phi + 1):
        phi = phi_max * i / n_phi
        s, c = np.sin(phi), np.cos(phi)
        for j in range(n_az):
            theta = 2.0 * np.pi * j / n_az
            verts.append([cx + rx * s * np.sin(theta), cy + ry * c, cz + rz * s * np.cos(theta)])
    verts = np.array(verts, np.float64)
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
    return verts, np.array(F, np.int64)

hairCy, hairRy, hairRz = 0.012, 0.078, 0.068
hairPhi = np.arccos(np.clip((0.040 - hairCy) / hairRy, -1.0, 1.0))
hairV, hairF = dome(0.0, hairCy, -0.020, 0.088, hairRy, hairRz, hairPhi, n_az=36, n_phi=14)
hairN = normals_of(hairV, hairF)
hairU = np.full((len(hairV), 2), 0.5, np.float32)
hairJm = np.zeros((len(hairV), 4), np.uint8); hairJm[:, 0] = 0
hairW = np.zeros((len(hairV), 4), np.float32); hairW[:, 0] = 1.0
hairMorphs = [np.zeros((len(hairV), 3), np.float32) for _ in range(M)]
prim_hair = prim(hairV.astype(np.float32), hairF, hairU, hairN.astype(np.float32), hairJm, hairW, 6, hairMorphs)

prim_eyeL = eye_prim(eyeL_v, eyeL_uv, eyeL_f, eye_cL, 2)
prim_eyeR = eye_prim(eyeR_v, eyeR_uv, eyeR_f, eye_cR, 3)

# скелет
joints_world = [head_pivot, jaw_pivot, eye_cL, eye_cR]
ibm = np.zeros((4, 16), np.float32)
for i, p in enumerate(joints_world):
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = -p[0]; m[1, 3] = -p[1]; m[2, 3] = -p[2]
    ibm[i] = m.T.reshape(-1)
ibm_acc = B.acc(np.ascontiguousarray(ibm), 5126, "MAT4", 4)

def rel(p):
    return [float(x) for x in (p - head_pivot)]

fv_face = B.view(face_tex); fv_eye = B.view(eye_tex)

# ---------- анимация: два клипа
def quat_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])

def build_clip(name, npz, bs_index_map, jaw_joint, eyeL_joint, eyeR_joint):
    """jaw_joint: имя сустава для каналов. Возвращает (glTF animation dict).
    bs_index_map: map name->индекс в bs массиве npz (из bs_names)."""
    D = np.load(os.path.join(DATA_DIR, npz), allow_pickle=False)
    files = [str(x) for x in D["files"]]
    bs = D["bs"].astype(np.float64)
    bs_names = [str(x) for x in D["bs_names"]]
    ok = D["ok"].astype(bool)
    sel = np.where(ok)[0]
    ts = np.array([float(re.search(r"_t([0-9.]+)s", f).group(1)) for f in files])
    t_keys = ts[sel].astype(np.float32)
    t_keys = np.maximum.accumulate(t_keys)
    K = len(sel)

    def c(n):
        return float(bs[sel[0], bs_names.index(n)])

    # веса 43: jaw-морфы выключаем (0), остальные из MediaPipe
    W = np.zeros((K, M), np.float32)
    for j, n in enumerate(names):
        if n in ("jawOpen", "jawLeft", "jawRight", "jawForward"):
            continue
        idx = bs_names.index(n) if n in bs_names else None
        if idx is None:
            continue
        W[:, j] = np.clip(bs[sel, idx], 0.0, 1.0).astype(np.float32)
    # сила челюстного вращения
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
    # Канал translation в glTF заменяет базовую трансляцию: пишем абсолютную (= база + дельта)
    base_jaw = jaw_pivot - head_pivot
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
            {"sampler": 0, "target": {"node": 0, "path": "weights"}},
            {"sampler": 1, "target": {"node": 2, "path": "rotation"}},
            {"sampler": 2, "target": {"node": 2, "path": "translation"}},
            {"sampler": 3, "target": {"node": 3, "path": "rotation"}},
            {"sampler": 4, "target": {"node": 4, "path": "rotation"}},
        ],
        "extras": {"jawOpenMaxDeg": 10.5, "jawRollMaxDeg": 4.5, "jawShiftXCM": 0.4, "jawShiftZCM": 0.45},
    }

clip1 = build_clip("FaceClip_v1", "landmarks_2fps.npz", None, "jaw", "eyeLeft", "eyeRight")
clips = [clip1]
clip_names = ["FaceClip_v1"]
if os.path.exists(os.path.join(DATA_DIR, "landmarks_vid2.npz")):
    clip2 = build_clip("FaceClip_v2", "landmarks_vid2.npz", None, "jaw", "eyeLeft", "eyeRight")
    clips.append(clip2)
    clip_names.append("FaceClip_v2")
else:
    clip2 = None

# ---------- тело: обычное стройное тело 172 см ----------
body_path = os.path.join(DATA_DIR, "body_geo.npz")
if not os.path.exists(body_path):
    body_path = os.path.join(ROOT, "body_geo.npz")
body_data = np.load(body_path)
body_V = body_data["V"].astype(np.float32)
body_F = body_data["F"].astype(np.int64)
body_N = body_data["N"].astype(np.float32)
body_pos = B.acc(np.ascontiguousarray(body_V), 5126, "VEC3", len(body_V), minmax=True, target=ARRAY_BUFFER)
body_norm = B.acc(np.ascontiguousarray(body_N), 5126, "VEC3", len(body_V), target=ARRAY_BUFFER)
body_idx = B.acc(np.ascontiguousarray(body_F.astype(np.uint32).reshape(-1)), 5125, "SCALAR", len(body_F) * 3, target=ELEMENT_ARRAY_BUFFER)
body_prim = {
    "attributes": {
        "POSITION": body_pos,
        "NORMAL": body_norm,
    },
    "indices": body_idx,
    "material": 3,
}
print("body: verts", len(body_V), "tris", len(body_F))

gltf = {
    "asset": {"version": "2.0",
              "generator": "Multitool face-scan v2 (MediaPipe Face Landmarker + custom rig, 2 clips)"},
    "scene": 0,
    "scenes": [{"name": "Scene", "nodes": [0, 1, 5]}],
    "nodes": [
        {"name": "FaceMesh", "mesh": 0, "skin": 0},
        {"name": "head", "translation": [float(x) for x in head_pivot], "children": [2, 3, 4]},
        {"name": "jaw", "translation": rel(jaw_pivot)},
        {"name": "eyeLeft", "translation": rel(eye_cL)},
        {"name": "eyeRight", "translation": rel(eye_cR)},
        {"name": "Body", "mesh": 1},
    ],
    "skins": [{"name": "FaceSkeleton", "joints": [1, 2, 3, 4], "inverseBindMatrices": ibm_acc, "skeleton": 1}],
    "meshes": [{
        "name": "FaceHead",
        "primitives": [prim_face, prim_eyeL, prim_eyeR, prim_mouth, prim_teeth, prim_tongue, prim_hair],
        "weights": [0.0] * M,
        "extras": {"targetNames": names, "morphCount": M, "clips": clip_names},
    }, {
        "name": "BodyMesh",
        "primitives": [body_prim],
        "extras": {"description": "Обычное стройное тело, рост 172 см (процедурно: грудь/талия/бедра/плечи/руки/ноги)"},
    }],
    "materials": [
        {"name": "FaceSkin", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "baseColorFactor": [1, 1, 1, 1],
                                                      "metallicFactor": 0.0, "roughnessFactor": 0.62}, "doubleSided": True},
        {"name": "Eye", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "baseColorFactor": [0.92, 0.92, 0.92, 1],
                                                  "metallicFactor": 0.0, "roughnessFactor": 0.38}},
        {"name": "MouthInner", "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.045, 0.045, 1.0],
                                                          "metallicFactor": 0.0, "roughnessFactor": 0.9}, "doubleSided": True},
        {"name": "BodySkin", "pbrMetallicRoughness": {"baseColorFactor": [0.82, 0.64, 0.53, 1.0],
                                                      "metallicFactor": 0.0, "roughnessFactor": 0.62}},
        {"name": "Teeth", "pbrMetallicRoughness": {"baseColorFactor": [0.93, 0.92, 0.88, 1.0],
                                                   "metallicFactor": 0.0, "roughnessFactor": 0.35}},
        {"name": "Tongue", "pbrMetallicRoughness": {"baseColorFactor": [0.52, 0.14, 0.16, 1.0],
                                                    "metallicFactor": 0.0, "roughnessFactor": 0.5}, "doubleSided": True},
        {"name": "Hair", "pbrMetallicRoughness": {"baseColorFactor": [0.20, 0.13, 0.09, 1.0],
                                                  "metallicFactor": 0.0, "roughnessFactor": 0.8}, "doubleSided": True},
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
print("clips:", clip_names)
write_glb(os.path.join(DATA_DIR, "face_head_animated.glb"), dict(gltf, animations=clips), data_now)
write_glb(os.path.join(DATA_DIR, "face_head_rigged.glb"), gltf, data_now)
print("face verts:", N, "tris:", F, "morphs:", M, "primitives:", 4, "bin bytes:", len(data_now))