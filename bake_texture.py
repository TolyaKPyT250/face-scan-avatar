# -*- coding: utf-8 -*-
"""Запекание фототекстуры лица в UV-атлас (фронтальная ортопроекция) из кадров видео.
Для каждого треугольника выбираются до 3 лучших кадров (по косинусу ракурса и площади проекции)."""
import os, json
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
S = np.load(os.path.join(ROOT, "shape_sub.npz"))
V = S["V"].astype(np.float64)
tris = S["tris"].astype(np.int64)
N = len(V)
F = len(tris)

D = np.load(os.path.join(ROOT, "landmarks_2fps.npz"), allow_pickle=False)
mat = D["mat"].astype(np.float64)
ok = D["ok"]
files = [str(x) for x in D["files"]]
W, H = 720.0, 1280.0
f = 1044.3
cx, cy = W / 2.0, H / 2.0
T = 2048

# ---------- UV: фронтальная ортопроекция в системе головы
xmin, xmax = V[:, 0].min(), V[:, 0].max()
ymin, ymax = V[:, 1].min(), V[:, 1].max()
xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
size = max(xmax - xmin, ymax - ymin) * 1.04
uv = np.stack([0.5 + (V[:, 0] - xc) / size, 0.5 - (V[:, 1] - yc) / size], 1)
print("UV range:", uv.min(0), uv.max(0))

# ---------- треугольники
tri_v = V[tris]                            # (F,3,3)
cen = tri_v.mean(1)
fn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
fn_n = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)

ks = np.where(ok)[0]
R = mat[ks, :3, :3]                        # (K,3,3)
t = mat[ks, :3, 3]                         # (K,3)
K = len(ks)
C_head = -np.einsum("kji,kj->ki", R, t)    # камера в системе головы (K,3)
d = C_head[:, None, :] - cen[None, :, :]   # (K,F,3)
dist = np.linalg.norm(d, axis=2)
cos = np.einsum("fj,kfj->kf", fn_n, d) / np.maximum(dist, 1e-9)
cos[cos < 0.12] = -1

# проекции вершин: (K,F,3)
P = np.einsum("fvj,kij->kfvi", tri_v, R) + t[:, None, None, :]
Z = -P[..., 2]
U = cx + f * P[..., 0] / Z
Vp = cy - f * P[..., 1] / Z
inb = (U > 0) & (U < W - 1) & (Vp > 0) & (Vp < H - 1) & (Z > 1)
inb = inb.all(2)                           # (K,F)
# площадь проекции в пикселях
area2 = (U[..., 1] - U[..., 0]) * (Vp[..., 2] - Vp[..., 0]) - (U[..., 2] - U[..., 0]) * (Vp[..., 1] - Vp[..., 0])
area = 0.5 * np.abs(area2)
score = (cos ** 3) * area
score[~inb] = -1
score[score < 1.0] = -1                    # совсем мелкие — не берем

# top-3 кадра на треугольник
order = np.argsort(-score, axis=0)         # (K,F)
topk = order[:3]                           # (3,F)
top_scores = np.take_along_axis(score, topk, axis=0)

acc = np.zeros((T, T, 3), np.float32)
wacc = np.zeros((T, T), np.float32)
uvpix = uv * T
frames_cache = {}

def get_frame(ki):
    if ki not in frames_cache:
        fp = os.path.join(ROOT, "frames_2fps", files[ks[ki]])
        img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_COLOR)
        frames_cache[ki] = img.astype(np.float32)
    return frames_cache[ki]

def bilinear(img, x, y):
    x0 = np.clip(np.floor(x).astype(np.int32), 0, img.shape[1] - 2)
    y0 = np.clip(np.floor(y).astype(np.int32), 0, img.shape[0] - 2)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    c00 = img[y0, x0]; c01 = img[y0, x0 + 1]; c10 = img[y0 + 1, x0]; c11 = img[y0 + 1, x0 + 1]
    return c00 * (1 - fx) * (1 - fy) + c01 * fx * (1 - fy) + c10 * (1 - fx) * fy + c11 * fx * fy

n_done = 0
for fi in range(F):
    tv = tris[fi]
    au, av = uvpix[tv, 0], uvpix[tv, 1]
    x0 = max(int(np.floor(au.min())) - 1, 0); x1 = min(int(np.ceil(au.max())) + 1, T - 1)
    y0 = max(int(np.floor(av.min())) - 1, 0); y1 = min(int(np.ceil(av.max())) + 1, T - 1)
    if x1 < x0 or y1 < y0:
        continue
    den = (av[1] - av[2]) * (au[0] - au[2]) + (au[2] - au[1]) * (av[0] - av[2])
    if abs(den) < 1e-12:
        continue
    xs = np.arange(x0, x1 + 1) + 0.5
    ys = np.arange(y0, y1 + 1) + 0.5
    X, Y = np.meshgrid(xs, ys)
    w0 = ((av[1] - av[2]) * (X - au[2]) + (au[2] - au[1]) * (Y - av[2])) / den
    w1 = ((av[2] - av[0]) * (X - au[2]) + (au[0] - au[2]) * (Y - av[2])) / den
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not inside.any():
        continue
    w0i, w1i, w2i = w0[inside], w1[inside], w2[inside]
    ws = w0i + w1i + w2i  # нормировка (на случай eps за границей)
    w0i, w1i, w2i = w0i / ws, w1i / ws, w2i / ws
    sub = (slice(y0, y1 + 1), slice(x0, x1 + 1))
    ok_score = top_scores[:, fi]
    valid = ok_score > 0
    if not valid.any():
        continue
    sw = ok_score[valid].sum()
    for j, ki in enumerate(topk[:, fi]):
        if not valid[j]:
            continue
        wt = float(ok_score[j] / sw)
        img = get_frame(ki)
        su = w0i * U[ki, fi, 0] + w1i * U[ki, fi, 1] + w2i * U[ki, fi, 2]
        sv = w0i * Vp[ki, fi, 0] + w1i * Vp[ki, fi, 1] + w2i * Vp[ki, fi, 2]
        col = bilinear(img, su, sv)  # BGR
        tmp = np.zeros((y1 - y0 + 1, x1 - x0 + 1, 3), np.float32)
        tw = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.float32)
        tmp[inside] = col * wt
        tw[inside] = wt
        acc[sub] += tmp
        wacc[sub] += tw
    n_done += 1

print("triangles baked:", n_done, "coverage:", float((wacc > 0).mean()))
mask = wacc > 0
img = np.zeros((T, T, 3), np.float32)
img[mask] = acc[mask] / wacc[mask, None]

# ---------- заполнение дыр: многократное распространение цвета от краёв
for it in range(24):
    m = (wacc <= 0).astype(np.float32)
    blur = cv2.blur(img * (wacc > 0)[..., None], (3, 3))
    cnt = cv2.blur((wacc > 0).astype(np.float32), (3, 3))
    fill = (m > 0) & (cnt > 1e-6)
    img[fill] = blur[fill] / cnt[fill, None]
    wacc[fill] = 1.0
    if it % 6 == 0:
        pass
# лёгкое сглаживание на границах швов
img_blur = cv2.GaussianBlur(img, (0, 0), 0.8)
img = np.where((wacc > 0)[..., None], img, img)
out = np.clip(img, 0, 255).astype(np.uint8)
cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tofile(os.path.join(ROOT, "face_albedo.png"))
np.savez(os.path.join(ROOT, "uv_data.npz"), uv=uv.astype(np.float32), size=size, xc=xc, yc=yc)
print("saved face_albedo.png", out.shape, "and uv_data.npz")
