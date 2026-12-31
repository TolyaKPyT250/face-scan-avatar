# -*- coding: utf-8 -*-
"""Риг лица: 43 blendshape-цели (ARKit-набор без eyeLook*, которые управляются костями глаз),
скелет (head, jaw, eyeLeft, eyeRight), веса, глазные яблоки с процедурной текстурой радужки."""
import os, json
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
S = np.load(os.path.join(DATA_DIR, "shape_sub.npz"))
V = S["V"].astype(np.float64)          # (1790,3) см
tris = S["tris"].astype(np.int64)
N = len(V)
TOPO = json.load(open(os.path.join(ROOT, "topology.json"), encoding="utf-8"))
D = np.load(os.path.join(DATA_DIR, "landmarks_2fps.npz"), allow_pickle=False)
bs_names = [str(x) for x in D["bs_names"]]

# канонические вершины для зеркальной карты
V0 = np.load(os.path.join(DATA_DIR, "shape.npz"))["V0"].astype(np.float64)
mir = np.zeros(468, np.int64)
mir_ref = V0 * np.array([-1.0, 1.0, 1.0])
for i in range(468):
    mir[i] = np.argmin(((V0 - mir_ref[i]) ** 2).sum(1))
print("mirror max err: %.4f cm" % np.sqrt(((V0[mir] - mir_ref) ** 2).sum(1)).max())

M_MIR = np.zeros(N, np.int64)
M_MIR[:468] = mir
M_MIR[468:] = np.arange(468, N)

def gauss_w(idxs, sigma):
    P = V[idxs]
    d2 = ((V[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2)).max(1)

def field(specs):
    """specs: список (idxs, disp (3,) или (m,3), sigma). Возвращает delta (N,3) c нормировкой."""
    G = np.zeros(N)
    A = np.zeros((N, 3))
    for idxs, disp, sigma in specs:
        idxs = np.asarray(idxs, np.int64)
        disp = np.asarray(disp, np.float64)
        if disp.ndim == 1:
            disp = np.broadcast_to(disp, (len(idxs), 3))
        P = V[idxs]
        d2 = ((V[:, None, :] - P[None, :, :]) ** 2).sum(-1)   # (N,m)
        g = np.exp(-d2 / (2 * sigma ** 2))                    # (N,m)
        G += g.max(1) if len(idxs) == 1 else g.sum(1)
        A += g @ disp
    return A / np.maximum(1.0, G)[:, None]

def mirror_specs(specs):
    out = []
    for idxs, disp, sigma in specs:
        idxs = np.asarray(idxs, np.int64)
        disp = np.asarray(disp, np.float64)
        if disp.ndim == 1:
            d2 = np.array([-disp[0], disp[1], disp[2]])
        else:
            d2 = disp * np.array([-1.0, 1.0, 1.0])
        out.append((M_MIR[idxs], d2, sigma))
    return out

def side(idxs, left=True):
    """оставить точки с x>0 (left) или x<0 (right)."""
    idxs = np.asarray(idxs, np.int64)
    return idxs[(V[idxs, 0] > 0.15) if left else (V[idxs, 0] < -0.15)]

# ---------- группы ландмарков
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 88, 178, 95]
UP_ALL = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LO_ALL = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
BROW_L = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
eyeL = TOPO["eyeL"]; eyeR = TOPO["eyeR"]
cL = V[eyeL].mean(0); cR = V[eyeR].mean(0)
eyL_top_all = [i for i in eyeL if V[i, 1] > cL[1]]; eyL_bot_all = [i for i in eyeL if V[i, 1] <= cL[1]]
eyR_top_all = [i for i in eyeR if V[i, 1] > cR[1]]; eyR_bot_all = [i for i in eyeR if V[i, 1] <= cR[1]]
eyL_top = eyL_top_all; eyL_bot = eyL_bot_all
eyR_top = eyR_top_all; eyR_bot = eyR_bot_all
print("eye contour z: L top %.2f..%.2f bot %.2f..%.2f | R top %.2f..%.2f bot %.2f..%.2f" % (
    V[eyL_top, 2].min(), V[eyL_top, 2].max(), V[eyL_bot, 2].min(), V[eyL_bot, 2].max(),
    V[eyR_top, 2].min(), V[eyR_top, 2].max(), V[eyR_bot, 2].min(), V[eyR_bot, 2].max()))
print("eyeL top/bot:", len(eyL_top), len(eyL_bot), "eyeR:", len(eyR_top), len(eyR_bot))
dyL = V[eyL_top, 1].max() - V[eyL_bot, 1].min()
dyR = V[eyR_top, 1].max() - V[eyR_bot, 1].min()
print("eye opening height L/R (cm): %.2f %.2f" % (dyL, dyR))

y_line = 0.5 * (V[13, 1] + V[14, 1])
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
w_jaw = smoothstep(y_line + 0.9, y_line - 1.2, V[:, 1])   # 0 выше рта, 1 ниже
w_jaw[int(0)] = w_jaw[int(0)]

# ---------- вращение нижней челюсти (jawOpen)
jaw_pivot = np.array([0.0, y_line + 2.4, -1.2])
def rot_x(points, pivot, deg):
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    rel = points - pivot
    out = rel.copy()
    out[:, 1] = rel[:, 1] * c - rel[:, 2] * s
    out[:, 2] = rel[:, 1] * s + rel[:, 2] * c
    return out - rel

MORPHS = {}
def add(name, specs, delta=None):
    if delta is None:
        delta = field(specs)
    MORPHS[name] = delta

add("jawOpen", None, delta=w_jaw[:, None] * rot_x(V, jaw_pivot, 10.5))
add("jawLeft", [(np.arange(N), w_jaw[:, None] * np.array([0.4, 0, 0]), 1.0)], delta=w_jaw[:, None] * np.array([0.4, 0, 0]))
add("jawRight", None, delta=w_jaw[:, None] * np.array([-0.4, 0, 0]))
add("jawForward", None, delta=w_jaw[:, None] * np.array([0, 0, 0.45]))
add("mouthClose", [([13, 14, 17, 18, 0], (0, 0.32, 0), 1.0)])

# рот: улыбка/грусть/растяжение/ямочки
smile_L = [([291, 409, 270, 375, 321], (0.5, 0.5, -0.25), 1.0),
           ([425, 347, 349], (0.15, 0.25, -0.1), 1.6),
           ([318, 402, 310, 308], (0.1, 0.15, 0), 0.9)]
add("mouthSmileLeft", smile_L); add("mouthSmileRight", mirror_specs(smile_L))
add("mouthFrownLeft", [([291, 409, 270, 375, 321], (0.2, -0.55, -0.1), 0.9),
                       ([425, 347], (0.05, -0.15, 0), 1.5)])
add("mouthFrownRight", mirror_specs([([291, 409, 270, 375, 321], (0.2, -0.55, -0.1), 0.9),
                                     ([425, 347], (0.05, -0.15, 0), 1.5)]))
add("mouthStretchLeft", [([291, 409, 270, 375, 321], (0.55, 0, -0.1), 1.0)])
add("mouthStretchRight", mirror_specs([([291, 409, 270, 375, 321], (0.55, 0, -0.1), 1.0)]))
add("mouthDimpleLeft", [([291, 409], (0.25, 0, -0.4), 0.8)])
add("mouthDimpleRight", mirror_specs([([291, 409], (0.25, 0, -0.4), 0.8)]))

# mouthPucker / mouthFunnel
C_lip = V[[0, 13, 14, 17, 61, 291, 78, 308, 82, 312, 84, 314, 87, 317]].mean(0)
lip_puck = [61, 291, 0, 13, 14, 17, 78, 308, 82, 312, 84, 314, 87, 317, 80, 310, 81, 311, 88, 318]
d_puck = (C_lip[None, :] - V[lip_puck]) * 0.35
d_puck[:, 2] = 0.45
add("mouthPucker", [(lip_puck, d_puck, 1.0)])
funnel_idx = [0, 13, 82, 312, 81, 311, 80, 310, 14, 17, 84, 314, 87, 317, 88, 318, 61, 291, 78, 308]
d_fun = np.zeros((len(funnel_idx), 3))
for k, i in enumerate(funnel_idx):
    up = V[i, 1] > y_line
    d_fun[k] = [-0.12 * np.sign(V[i, 0]), 0.15 if up else -0.15, 0.45]
add("mouthFunnel", [(funnel_idx, d_fun, 1.0)])

add("mouthLeft", [(LIPS, (0.55, 0, 0.05), 1.6)])
add("mouthRight", [(LIPS, (-0.55, 0, 0.05), 1.6)])

upL = side(UP_ALL, True); loL = side(LO_ALL, True)
add("mouthPressLeft", [(upL, (0, -0.18, 0), 0.9), (loL, (0, 0.18, 0), 0.9)])
add("mouthPressRight", mirror_specs([(upL, (0, -0.18, 0), 0.9), (loL, (0, 0.18, 0), 0.9)]))
add("mouthTightenerLeft", [(upL, (0, -0.14, -0.05), 0.9), (loL, (0, 0.14, -0.05), 0.9),
                           ([291, 409], (-0.08, 0, -0.05), 0.7)])
add("mouthTightenerRight", mirror_specs([(upL, (0, -0.14, -0.05), 0.9), (loL, (0, 0.14, -0.05), 0.9),
                                          ([291, 409], (-0.08, 0, -0.05), 0.7)]))
add("mouthRollLower", [([14, 17, 84, 314, 87, 317, 88, 318, 178, 402, 324], (0, 0.12, -0.3), 0.9)])
add("mouthRollUpper", [([13, 0, 82, 312, 81, 311, 80, 310], (0, -0.1, -0.3), 0.9)])
add("mouthShrugLower", [([14, 17, 84, 314, 87, 317], (0, 0.3, 0.1), 1.0)])
add("mouthShrugUpper", [([13, 0, 82, 312, 81, 311], (0, 0.3, 0.05), 1.0)])

up_up_L = [267, 269, 270, 409, 291, 312, 311, 310, 415, 308]
lo_dn_L = [314, 317, 318, 402, 324, 321, 405, 375, 291]
add("mouthUpperUpLeft", [(up_up_L, (0.05, 0.35, 0), 0.9)])
add("mouthUpperUpRight", mirror_specs([(up_up_L, (0.05, 0.35, 0), 0.9)]))
add("mouthLowerDownLeft", [(lo_dn_L, (0.05, -0.35, 0), 0.9)])
add("mouthLowerDownRight", mirror_specs([(lo_dn_L, (0.05, -0.35, 0), 0.9)]))

# брови
add("browDownLeft", [(BROW_L, (0, -0.35, 0), 0.9)])
add("browDownRight", mirror_specs([(BROW_L, (0, -0.35, 0), 0.9)]))
add("browInnerUp", [([107, 336], (0, 0.4, 0.05), 0.9), ([9, 8, 168], (0, 0.15, 0.02), 0.9)])
add("browOuterUpLeft", [([276, 283, 282, 300], (0.05, 0.4, 0), 0.9)])
add("browOuterUpRight", mirror_specs([([276, 283, 282, 300], (0.05, 0.4, 0), 0.9)]))

# глаза
add("eyeBlinkLeft", [(eyL_top, (0, -0.9 * dyL, 0.08), 0.75), (eyL_bot, (0, 0.1 * dyL, 0), 0.6)])
add("eyeBlinkRight", [(eyR_top, (0, -0.9 * dyR, 0.08), 0.75), (eyR_bot, (0, 0.1 * dyR, 0), 0.6)])
add("eyeWideLeft", [(eyL_top, (0, 0.45, 0.03), 0.75), (eyL_bot, (0, -0.22, 0), 0.75)])
add("eyeWideRight", [(eyR_top, (0, 0.45, 0.03), 0.75), (eyR_bot, (0, -0.22, 0), 0.75)])
add("eyeSquintLeft", [(eyL_bot, (0, 0.28, 0), 0.75), (eyL_top, (0, -0.10, 0), 0.75), ([373, 374, 380, 381], (0, 0.12, 0), 0.9)])
add("eyeSquintRight", [(eyR_bot, (0, 0.28, 0), 0.75), (eyR_top, (0, -0.10, 0), 0.75), ([144, 145, 153, 154], (0, 0.12, 0), 0.9)])

# щёки / нос
cheek_idx = [50, 280, 118, 347, 205, 425, 100, 329, 36, 266, 142, 371]
d_ch = np.array([[0.45 * np.sign(V[i, 0]), 0.1, 0.15] for i in cheek_idx])
add("cheekPuff", [(cheek_idx, d_ch, 1.6)])
add("cheekSquintLeft", [([373, 374, 380, 381, 382, 390, 249], (0, 0.22, 0.05), 0.9)])
add("cheekSquintRight", [(mir, None, 1.0)] if False else mirror_specs([([373, 374, 380, 381, 382, 390, 249], (0, 0.22, 0.05), 0.9)]))
add("noseSneerLeft", [([327, 278, 279], (0.08, 0.2, 0.05), 0.7)])
add("noseSneerRight", [([98, 48, 49], (-0.08, 0.2, 0.05), 0.7)])
# язык: на лице — лёгкое вытягивание нижней губы/рта (язык как отдельный меш обрабатывается в build_extras.py)
add("tongueOut", [([14, 87, 317, 88, 178, 95, 318, 402, 324], (0, -0.3, 0.35), 0.8)])

# ---------- порядок: как в MediaPipe, без _neutral и eyeLook*; + tongueOut (44-я цель)
target_names = [n for n in bs_names if n != "_neutral" and not n.startswith("eyeLook")]
if "tongueOut" not in target_names:
    target_names.append("tongueOut")
missing = [n for n in target_names if n not in MORPHS]
print("targets:", len(target_names), "missing:", missing, "extra:", [k for k in MORPHS if k not in target_names])
deltas = np.stack([MORPHS[n] for n in target_names]).astype(np.float32)  # (M,N,3) см
for n in target_names:
    d = MORPHS[n]
    print("%-22s max|d| = %.2f cm  (mean %.3f)" % (n, np.linalg.norm(d, axis=1).max(), np.linalg.norm(d, axis=1).mean()))

# ---------- скелет
# Глазное яблоко: r=1.2 см; передняя точка сферы на уровне центра контура века (чуть позади верхнего века)
eye_r = 1.2
eye_c = np.array([cL[0], cL[1], cL[2] - 1.0 * eye_r]), np.array([cR[0], cR[1], cR[2] - 1.0 * eye_r])
head_pivot = np.array([0.0, V[:, 1].mean() * 0.2, -0.5])
jaw_pivot = np.array([0.0, y_line + 2.4, -1.2])
# веса: face -> head + jaw
w_f = np.stack([1 - w_jaw, w_jaw], 1).astype(np.float32)  # (N,2)

print("pivots (cm): head", head_pivot, "jaw", jaw_pivot, "eyeL", eye_c[0], "eyeR", eye_c[1])

# ---------- глазные яблоки: UV-сфера (полюс +Z = центр радужки)
def make_eye(center_cm, r_cm, nu=28, nv=18):
    th = np.linspace(0, np.pi, nv + 1)
    ph = np.linspace(0, 2 * np.pi, nu + 1)
    TH, PH = np.meshgrid(th, ph, indexing="ij")       # (nv+1, nu+1)
    x = r_cm * np.sin(TH) * np.cos(PH)
    y = r_cm * np.sin(TH) * np.sin(PH)
    z = r_cm * np.cos(TH)
    P = np.stack([x, y, z], -1).reshape(-1, 3) + center_cm
    UVe = np.stack([PH / (2 * np.pi), TH / np.pi], -1).reshape(-1, 2)
    idx = np.arange((nv + 1) * (nu + 1)).reshape(nv + 1, nu + 1)
    f = []
    for i in range(nv):
        for j in range(nu):
            a = idx[i, j]; b = idx[i + 1, j]; c = idx[i + 1, j + 1]; d = idx[i, j + 1]
            if i > 0:
                f.append([a, b, d])
            f.append([b, c, d])
    return P.astype(np.float32), UVe.astype(np.float32), np.array(f, np.int32)

eL, uvL, fL = make_eye(eye_c[0], eye_r)
eR, uvR, fR = make_eye(eye_c[1], eye_r)
print("eye meshes:", eL.shape, fL.shape)

# цвет радужки из лучшего фронтального кадра (по iris-ландмаркам 468..477)
_ok_idx = np.where(D["ok"].astype(bool))[0]
_k0 = int(_ok_idx[0]) if len(_ok_idx) else 0
lm = D["lm"][_k0]
W, H = D["wh"][_k0].astype(float)
iris_rgb = None
try:
    fp = os.path.join(DATA_DIR, "frames_2fps", str(D["files"][_k0]))
    img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
    cols = []
    for grp in (range(468, 473), range(473, 478)):
        pts = np.array([[lm[i, 0] * W, lm[i, 1] * H] for i in grp])
        c = pts.mean(0)
        rr = max(2, int(0.5 * np.ptp(pts[:, 0])))
        pix = img[int(c[1]) - rr:int(c[1]) + rr + 1, int(c[0]) - rr:int(c[0]) + rr + 1].reshape(-1, 3)
        if len(pix):
            cols.append(np.median(pix, axis=0))
    iris_rgb = np.mean(cols, axis=0)[::-1] / 255.0  # BGR -> RGB
    print("iris RGB:", np.round(iris_rgb, 3))
except Exception as e:
    print("iris color fallback:", e)
    iris_rgb = np.array([0.32, 0.22, 0.14])
iris_rgb = np.clip(iris_rgb, 0.08, 0.9)
# если вышло слишком светло/темно — приглушаем
base = iris_rgb * 0.75 + np.array([0.25, 0.18, 0.12]) * 0.25

# текстура глаза: u — угол, v — полярный угол от полюса (0..1)
# Приглушённый белок с затенением у лимба и кзади, детальная радужка, зрачок, блик.
TW, THh = 512, 256
u = (np.arange(TW) + 0.5) / TW
v = (np.arange(THh) + 0.5) / THh
UU, VV = np.meshgrid(u, v)
rng = np.random.default_rng(7)
tex = np.zeros((THh, TW, 3), np.float32)
v_pupil = 0.032
v_limb_in, v_limb_out = 0.125, 0.155

# белок: тёплый, приглушённый; тень от века у лимба и к заднему полюсу
sclera = np.array([0.68, 0.64, 0.60])
tex[:] = sclera
t_edge = np.clip((VV - v_limb_out) / 0.06, 0, 1)
shade = 0.60 + 0.40 * (t_edge ** 0.7)
back = np.clip((VV - 0.40) / 0.40, 0, 1)
shade *= (1.0 - 0.45 * back)
tex *= shade[..., None]
tex[..., 0] += 0.025 * back          # лёгкая розоватость к краю
# слабые прожилки-сосуды (только вне радужки)
veins = np.clip(np.sin(UU * 2 * np.pi * 9 + VV * 30.0) * np.sin(UU * 2 * np.pi * 5 + 1.7), 0, 1)
tex[..., 0] -= 0.05 * veins * (VV > v_limb_out + 0.03)

# радужка: радиальные волокна, кольца, тёмный лимб
fib = 0.80 + 0.20 * (0.5 + 0.5 * np.sin(UU * 2 * np.pi * 41 + 1.2 * np.sin(UU * 2 * np.pi * 7))) * \
      (0.5 + 0.5 * np.sin(UU * 2 * np.pi * 17 + 0.7)) + 0.04 * rng.normal(size=VV.shape)
rad = np.clip(VV / v_limb_in, 0, 1)
iris_col = base[None, None, :] * (fib * (0.70 + 0.55 * rad))[..., None]
# тёмное кольцо у зрачка
iris_col *= (0.62 + 0.38 * np.clip((VV - v_pupil) / 0.05, 0, 1))[..., None]
iris_col = np.clip(iris_col, 0, 1)
m_iris = VV < v_limb_out
tex[m_iris] = iris_col[m_iris]
limb = (VV >= v_limb_in) & (VV < v_limb_out)
tex[limb] = tex[limb] * 0.42
tex[VV < v_pupil] = 0.015
# блики (два)
du = (UU - 0.63 + 0.5) % 1.0 - 0.5
g1 = np.exp(-(du ** 2 / (2 * 0.013 ** 2) + (VV - 0.088) ** 2 / (2 * 0.010 ** 2)))
g2 = np.exp(-(((UU - 0.57 + 0.5) % 1.0 - 0.5) ** 2 / (2 * 0.005 ** 2) + (VV - 0.108) ** 2 / (2 * 0.004 ** 2)))
tex += g1[..., None] * 0.45 + g2[..., None] * 0.16
tex = np.clip(tex, 0, 1)
tex8 = np.clip(tex * 255, 0, 255).astype(np.uint8)[..., ::-1]  # RGB->BGR для cv2
cv2.imencode(".png", tex8, [cv2.IMWRITE_PNG_COMPRESSION, 6])[1].tofile(os.path.join(DATA_DIR, "eye_albedo.png"))

np.savez_compressed(os.path.join(DATA_DIR, "rig_data.npz"),
                    names=np.array(target_names),
                    deltas=deltas,                       # (43,N,3) см
                    w_jaw=w_jaw.astype(np.float32),
                    eyeL_v=eL, eyeL_uv=uvL, eyeL_f=fL,
                    eyeR_v=eR, eyeR_uv=uvR, eyeR_f=fR,
                    eye_centerL=eye_c[0], eye_centerR=eye_c[1], eye_r=eye_r,
                    head_pivot=head_pivot, jaw_pivot=jaw_pivot)
print("saved rig_data.npz, eye_albedo.png")
