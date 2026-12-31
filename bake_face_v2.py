# -*- coding: utf-8 -*-
"""Улучшенное запекание фототекстуры лица (без швов):
- цветовая нормализация кадров (gain по среднему цвету лица),
- до 6 лучших кадров на треугольник + сглаживание весов по соседним треугольникам,
- частотное разделение: пятна от разных кадров убираются, детали сохраняются."""
import os
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
S = np.load(os.path.join(DATA_DIR, "shape_sub.npz"))
V = S["V"].astype(np.float64)
tris = S["tris"].astype(np.int64)
N = len(V); F = len(tris)

D = np.load(os.path.join(DATA_DIR, "landmarks_2fps.npz"), allow_pickle=False)
mat = D["mat"].astype(np.float64)
ok = D["ok"].astype(bool)
lm_all = D["lm"][:, :468].astype(np.float64)
files = [str(x) for x in D["files"]]
wh_all = D["wh"]
if int(ok.sum()) > 0:
    H = float(np.median(wh_all[ok][:, 1]))
    W = float(np.median(wh_all[ok][:, 0]))
else:
    H, W = 1280.0, 720.0
f = (H / 2.0) / np.tan(np.radians(31.5))
cx, cy = W / 2.0, H / 2.0
T = 2048
print("frame WxH: %.0f x %.0f, f=%.1f px" % (W, H, f))

# ---------- UV (фронтальная ортопроекция) — та же формула, что и раньше
xmin, xmax = V[:, 0].min(), V[:, 0].max()
ymin, ymax = V[:, 1].min(), V[:, 1].max()
xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
size = max(xmax - xmin, ymax - ymin) * 1.04
uv = np.stack([0.5 + (V[:, 0] - xc) / size, 0.5 - (V[:, 1] - yc) / size], 1)
uvpix = uv * T
np.savez(os.path.join(DATA_DIR, "uv_data.npz"), uv=uv.astype(np.float32), size=size, xc=xc, yc=yc)

ks = np.where(ok)[0]
R = mat[ks, :3, :3]; t = mat[ks, :3, 3]
K = len(ks)
C_head = -np.einsum("kji,kj->ki", R, t)

# ---------- цветовая нормализация кадров
def frame_path(ki):
    return os.path.join(DATA_DIR, "frames_2fps", files[ks[ki]])

means = []
for ki in range(K):
    img = cv2.imdecode(np.fromfile(frame_path(ki), dtype=np.uint8), cv2.IMREAD_COLOR)
    pts = lm_all[ks[ki], :, :2] * np.array([W, H])
    hull = cv2.convexHull(pts.astype(np.int32))
    mask = np.zeros((int(H), int(W)), np.uint8)
    cv2.fillPoly(mask, [hull], 1)
    px = img[mask > 0].astype(np.float32)
    means.append(np.median(px, axis=0))  # BGR
means = np.array(means)
ref = np.median(means, axis=0)
gains = np.clip(ref[None, :] / np.maximum(means, 1.0), 0.82, 1.25)
print("frame color gains (min/med/max):", gains.min(0).round(2), np.median(gains, 0).round(2), gains.max(0).round(2))

# ---------- геометрия: нормали и видимость
tri_v = V[tris]
cen = tri_v.mean(1)
fn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
fn_n = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
d = C_head[:, None, :] - cen[None, :, :]
dist = np.linalg.norm(d, axis=2)
cos = np.einsum("fj,kfj->kf", fn_n, d) / np.maximum(dist, 1e-9)
cos[cos < 0.12] = -1

P = np.einsum("fvj,kij->kfvi", tri_v, R) + t[:, None, None, :]
Z = -P[..., 2]
U = cx + f * P[..., 0] / Z
Vp = cy - f * P[..., 1] / Z
inb = ((U > 0) & (U < W - 1) & (Vp > 0) & (Vp < H - 1) & (Z > 1)).all(2)
area2 = (U[..., 1] - U[..., 0]) * (Vp[..., 2] - Vp[..., 0]) - (U[..., 2] - U[..., 0]) * (Vp[..., 1] - Vp[..., 0])
area = 0.5 * np.abs(area2)
score = (cos ** 4) * area
score[~inb] = -1
score[score < 0.5] = -1

TOP = 6
order = np.argsort(-score, axis=0)       # (K,F)
topk = order[:TOP]                       # (TOP,F)
top_score = np.take_along_axis(score, topk, axis=0)

# ---------- сглаживание весов по соседним треугольникам (убирает швы)
Wt = np.zeros((K, F), np.float64)
for j in range(TOP):
    s = top_score[j]
    Wt[topk[j], np.arange(F)] = np.where(s > 0, s, 0.0)
ssum = Wt.sum(0)
Wt = Wt / np.maximum(ssum, 1e-12)[None, :]

# соседство по рёбрам
from collections import defaultdict
em = defaultdict(list)
for ti, tr in enumerate(tris):
    for k in range(3):
        a, b = tr[k], tr[(k + 1) % 3]
        em[(min(a, b), max(a, b))].append(ti)
nbrs = [[] for _ in range(F)]
for lst in em.values():
    if len(lst) == 2:
        nbrs[lst[0]].append(lst[1]); nbrs[lst[1]].append(lst[0])
for it in range(3):
    Wn = np.zeros_like(Wt)
    for ti in range(F):
        ns = nbrs[ti]
        if ns:
            Wn[:, ti] = 0.5 * Wt[:, ti] + 0.5 * Wt[:, ns].mean(1)
        else:
            Wn[:, ti] = Wt[:, ti]
    Wt = Wn / np.maximum(Wn.sum(0), 1e-12)[None, :]
print("weights smoothed; active pairs:", int((Wt > 0.02).sum()))

# ---------- запекание
acc = np.zeros((T, T, 3), np.float32)
wacc = np.zeros((T, T), np.float32)
cache = {}

def get_frame(ki):
    if ki not in cache:
        img = cv2.imdecode(np.fromfile(frame_path(ki), dtype=np.uint8), cv2.IMREAD_COLOR)
        cache[ki] = np.clip(img.astype(np.float32) * gains[ki][None, None, :], 0, 255)
    return cache[ki]

def bilinear(img, x, y):
    x0 = np.clip(np.floor(x).astype(np.int32), 0, img.shape[1] - 2)
    y0 = np.clip(np.floor(y).astype(np.int32), 0, img.shape[0] - 2)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    c00 = img[y0, x0]; c01 = img[y0, x0 + 1]; c10 = img[y0 + 1, x0]; c11 = img[y0 + 1, x0 + 1]
    return c00 * (1 - fx) * (1 - fy) + c01 * fx * (1 - fy) + c10 * (1 - fx) * fy + c11 * fx * fy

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
    xs = np.arange(x0, x1 + 1) + 0.5; ys = np.arange(y0, y1 + 1) + 0.5
    X, Y = np.meshgrid(xs, ys)
    w0 = ((av[1] - av[2]) * (X - au[2]) + (au[2] - au[1]) * (Y - av[2])) / den
    w1 = ((av[2] - av[0]) * (X - au[2]) + (au[0] - au[2]) * (Y - av[2])) / den
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not inside.any():
        continue
    w0i, w1i, w2i = w0[inside], w1[inside], w2[inside]
    ws = w0i + w1i + w2i
    w0i, w1i, w2i = w0i / ws, w1i / ws, w2i / ws
    sub = (slice(y0, y1 + 1), slice(x0, x1 + 1))
    ws_col = Wt[:, fi]
    act = np.where(ws_col > 0.02)[0]
    if len(act) == 0:
        continue
    for ki in act:
        wt = float(ws_col[ki])
        img = get_frame(ki)
        su = w0i * U[ki, fi, 0] + w1i * U[ki, fi, 1] + w2i * U[ki, fi, 2]
        sv = w0i * Vp[ki, fi, 0] + w1i * Vp[ki, fi, 1] + w2i * Vp[ki, fi, 2]
        col = bilinear(img, su, sv)
        tmp = np.zeros((y1 - y0 + 1, x1 - x0 + 1, 3), np.float32)
        tw = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.float32)
        tmp[inside] = col * wt
        tw[inside] = wt
        acc[sub] += tmp
        wacc[sub] += tw

print("coverage:", float((wacc > 0).mean()))
mask = wacc > 0
img = np.zeros((T, T, 3), np.float32)
img[mask] = acc[mask] / wacc[mask, None]

# ---------- заливка дыр
for it in range(40):
    m = (wacc <= 0)
    if not m.any():
        break
    blur = cv2.blur(img * (wacc > 0)[..., None], (3, 3))
    cnt = cv2.blur((wacc > 0).astype(np.float32), (3, 3))
    fill = m & (cnt > 1e-6)
    img[fill] = blur[fill] / cnt[fill, None]
    wacc[fill] = 1.0

# ---------- варианты постобработки (сравнить визуально и выбрать)
raw8 = np.clip(img, 0, 255).astype(np.uint8)
med8 = cv2.medianBlur(raw8, 9)
low = cv2.GaussianBlur(img, (0, 0), 5)
high = img - low
low2 = cv2.GaussianBlur(low, (0, 0), 14)
fs8 = np.clip(low2 + high, 0, 255).astype(np.uint8)

cv2.imencode(".png", raw8, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tofile(os.path.join(DATA_DIR, "face_albedo_v2_raw.png"))
cv2.imencode(".png", med8, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tofile(os.path.join(DATA_DIR, "face_albedo_v2_med.png"))
cv2.imencode(".png", fs8, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tofile(os.path.join(DATA_DIR, "face_albedo_v2_fs.png"))
# итоговая текстура: FS soft (частотное разделение убирает пятна от разных кадров, сохраняя детали)
cv2.imencode(".png", fs8, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tofile(os.path.join(DATA_DIR, "face_albedo_v2.png"))
cv2.imencode(".png", fs8, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tofile(os.path.join(DATA_DIR, "face_albedo.png"))
print("saved variants: raw / med / fs (+ face_albedo_v2.png)")

def thumb(x, label):
    s = cv2.resize(x, (512, 512), interpolation=cv2.INTER_AREA)
    cv2.putText(s, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return s
sheet = np.hstack([thumb(raw8, "raw"), thumb(med8, "median 9"), thumb(fs8, "FS soft")])
cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(DATA_DIR, "preview_atlas_v2.jpg"))
print("wrote preview_atlas_v2.jpg")
