# -*- coding: utf-8 -*-
"""Персонализация формы: подгонка канонической сетки MediaPipe (468 вершин) под лицо с видео.
Используем 2D-наблюдения ландмарков в кадрах с разными ракурсами (фактически SfM по известным позам
из матриц MediaPipe Face Landmarker). Камера: fov 63° по вертикали (f = (h/2)/tan(31.5°))."""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
D = np.load(os.path.join(DATA_DIR, "landmarks_2fps.npz"), allow_pickle=False)
TOPO = json.load(open(os.path.join(ROOT, "topology.json"), encoding="utf-8"))

# каноническая сетка
vs = []
for line in open(os.path.join(ROOT, "models", "canonical_face_model.obj"), encoding="utf-8"):
    if line.startswith("v "):
        vs.append([float(x) for x in line.split()[1:4]])
V0 = np.array(vs, np.float64)  # (468,3) в см, X вправо, Y вверх, Z к зрителю
N = len(V0)
tris = np.array(TOPO["tris"], np.int32)

# рёбра для сглаживания
E = set()
for t in tris:
    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
        E.add((min(a, b), max(a, b)))
E = np.array(sorted(E), np.int32)

lm = D["lm"][:, :468].astype(np.float64)  # (F,468,3) normalized
mat = D["mat"].astype(np.float64)
ok = D["ok"]
wh = D["wh"]
bs = D["bs"].astype(np.float64)
bs_names = list(D["bs_names"])
jaw_i = bs_names.index("jawOpen")

# ---- отбор кадров
def yaw_of(R):
    return np.degrees(np.arctan2(R[2, 0], np.hypot(R[2, 1], R[2, 2])))

def _collect(min_frac, jaw_max):
    out = []
    for k in range(len(ok)):
        if not ok[k]:
            continue
        M = mat[k]
        R, t = M[:3, :3], M[:3, 3]
        yaw = yaw_of(R)
        xs = lm[k, :, 0] * wh[k, 0]
        face_frac = (xs.max() - xs.min()) / wh[k, 0]
        pitch = np.degrees(np.arctan2(-R[2, 1], R[2, 2]))
        if face_frac < min_frac or bs[k, jaw_i] > jaw_max:
            continue
        if abs(yaw) > 72:
            continue
        w = 1.0
        if abs(yaw) > 40:
            w = 0.5
        if abs(yaw) > 55:
            w = 0.3
        if abs(pitch) > 35:
            w *= 0.5
        out.append(dict(k=k, R=R, t=t, w=w, yaw=yaw, pitch=pitch))
    return out

sel = _collect(0.40, 0.04)
if len(sel) < 8:
    sel = _collect(0.25, 0.08)
if len(sel) < 8:
    sel = _collect(0.10, 0.15)
if not sel:
    # последний шанс: любые кадры с найденным лицом
    for k in range(len(ok)):
        if ok[k]:
            M = mat[k]
            sel.append(dict(k=k, R=M[:3, :3], t=M[:3, 3], w=0.3, yaw=0.0, pitch=0.0))
print("selected frames:", len(sel), "of", int(ok.sum()))
if not sel:
    raise SystemExit("no frames with face for shape fitting")

# камера: вертикальный FOV 63° (f = (H/2)/tan(31.5°)); размеры кадра берём из данных
H = float(np.median(wh[ok][:, 1])) if int(ok.sum()) else 1280.0
W = float(np.median(wh[ok][:, 0])) if int(ok.sum()) else 720.0
f = (H / 2.0) / np.tan(np.radians(31.5))
cx, cy = W / 2.0, H / 2.0
print("frame WxH: %.0f x %.0f, f=%.1f px" % (W, H, f))

def project(V, R, t):
    P = V @ R.T + t  # (N,3) camera (cm), z<0 перед камерой
    Z = -P[:, 2]
    u = cx + f * P[:, 0] / Z
    v = cy - f * P[:, 1] / Z
    return u, v, P, Z

def jac(V, R, t):
    """du,dv по delta для всех вершин: (N,3,2)"""
    P = V @ R.T + t
    Z = -P[:, 2]
    X = P[:, 0] / Z
    Y = P[:, 1] / Z
    Ju = (f / Z)[:, None] * (R[0][None, :] + X[:, None] * R[2][None, :])
    Jv = -(f / Z)[:, None] * (R[1][None, :] + Y[:, None] * R[2][None, :])
    return Ju, Jv, P, Z

def solve(V, lam_z_rel=0.12, lam_xy_rel=0.01):
    N = len(V)
    A = np.zeros((N, 3, 3))
    b = np.zeros((N, 3))
    rms0, rms1 = [], []
    for s in sel:
        k, R, t, w = s["k"], s["R"], s["t"], s["w"]
        u_obs = lm[k, :, 0] * W
        v_obs = lm[k, :, 1] * H
        u, v, P, Z = project(V, R, t)
        Ju, Jv, _, _ = jac(V, R, t)
        ru = u_obs - u
        rv = v_obs - v
        A += w * (Ju[:, :, None] * Ju[:, None, :] + Jv[:, :, None] * Jv[:, None, :])
        b += w * (Ju * ru[:, None] + Jv * rv[:, None])
    # регуляризация: масштабируем относительно характерного элемента
    scale = np.trace(A, axis1=1, axis2=2).mean() / 3.0
    reg = np.zeros((3, 3))
    reg[0, 0] = reg[1, 1] = lam_xy_rel * scale
    reg[2, 2] = lam_z_rel * scale
    A += reg[None, :, :]
    d = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    return d

def smooth(d, alpha=0.25, iters=2):
    d = d.copy()
    for _ in range(iters):
        acc = np.zeros_like(d)
        cnt = np.zeros(len(d))
        for a, b in E:
            acc[a] += d[b]; acc[b] += d[a]
            cnt[a] += 1; cnt[b] += 1
        mean = acc / np.maximum(cnt, 1)[:, None]
        d = (1 - alpha) * d + alpha * mean
    return d

def rms_report(V, label):
    errs = []
    for s in sel:
        u_obs = lm[s["k"], :, 0] * W
        v_obs = lm[s["k"], :, 1] * H
        u, v, _, _ = project(V, s["R"], s["t"])
        errs.append(np.sqrt(((u - u_obs) ** 2 + (v - v_obs) ** 2).mean()))
    print("%s: mean RMS = %.2f px (min %.2f, max %.2f)" % (label, np.mean(errs), np.min(errs), np.max(errs)))
    return float(np.mean(errs))

V = V0.copy()
rms_report(V, "canonical")
for it in range(4):
    d = solve(V)
    d = np.clip(d, -2.5, 2.5)
    d = smooth(d, alpha=0.3, iters=2)
    V = V + d
    print("iter %d: |delta| mean=%.3f p95=%.3f max=%.3f cm" % (it, np.linalg.norm(d, axis=1).mean(),
          np.percentile(np.linalg.norm(d, axis=1), 95), np.linalg.norm(d, axis=1).max()), end=" | ")
    rms_report(V, "fit")

# стат: форма
print("nose tip canonical:", np.round(V0[1], 2), "-> fit:", np.round(V[1], 2))
print("chin (152) canonical:", np.round(V0[152], 2), "-> fit:", np.round(V[152], 2))
print("bbox canonical:", np.round(V0.min(0), 2), np.round(V0.max(0), 2))
print("bbox fit      :", np.round(V.min(0), 2), np.round(V.max(0), 2))

np.savez(os.path.join(DATA_DIR, "shape.npz"), V=V.astype(np.float32), V0=V0.astype(np.float32),
         sel_k=np.array([s["k"] for s in sel]), sel_w=np.array([s["w"] for s in sel]),
         f=f)
print("saved shape.npz in", DATA_DIR)
