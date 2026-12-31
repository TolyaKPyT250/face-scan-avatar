# -*- coding: utf-8 -*-
"""Мини-софт-рендерер (z-buffer, текстура, ламберт) на numpy + OpenCV для превью и проверок."""
import numpy as np
import cv2

try:
    from fast_rasterize import rasterize_fast_attrs as _rasterize_fast
    _HAVE_FAST_RASTER = True
except Exception:
    _HAVE_FAST_RASTER = False


def look_rotation(yaw_deg, pitch_deg):
    """Поворот модели перед камерой: сначала yaw вокруг Y, затем pitch вокруг X.
    Камера смотрит в -Z (модель смотрит в +Z)."""
    y = np.radians(yaw_deg)
    p = np.radians(pitch_deg)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Rx @ Ry


def rasterize(xy, depth, attrs, tris, W, H, fill=0.0, eps=1e-4):
    """xy: (N,2) пиксели; depth: (N,) меньше — ближе; attrs: (N,K) или None.
    Возвращает (attr_buf (H,W,K), zbuf (H,W), mask (H,W))."""
    if _HAVE_FAST_RASTER and attrs is not None:
        return _rasterize_fast(xy, depth, attrs, tris, W, H, fill, eps)
    K = attrs.shape[1] if attrs is not None else 0
    attrbuf = np.full((H, W, K), fill, np.float32) if K else None
    zbuf = np.full((H, W), np.inf, np.float32)
    for t in tris:
        x = xy[t, 0]
        y = xy[t, 1]
        z = depth[t]
        x0 = max(int(np.floor(x.min())), 0)
        x1 = min(int(np.ceil(x.max())), W - 1)
        y0 = max(int(np.floor(y.min())), 0)
        y1 = min(int(np.ceil(y.max())), H - 1)
        if x1 < x0 or y1 < y0:
            continue
        den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(den) < 1e-12:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5
        ys = np.arange(y0, y1 + 1) + 0.5
        X, Y = np.meshgrid(xs, ys)
        w0 = ((y[1] - y[2]) * (X - x[2]) + (x[2] - x[1]) * (Y - y[2])) / den
        w1 = ((y[2] - y[0]) * (X - x[2]) + (x[0] - x[2]) * (Y - y[2])) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
        if not inside.any():
            continue
        zi = w0 * z[0] + w1 * z[1] + w2 * z[2]
        zr = zbuf[y0:y1 + 1, x0:x1 + 1]
        sel = inside & (zi < zr)
        if not sel.any():
            continue
        zr[sel] = zi[sel]
        if K:
            ab = attrbuf[y0:y1 + 1, x0:x1 + 1]
            vals = (w0[sel, None] * attrs[t[0]][None, :] + w1[sel, None] * attrs[t[1]][None, :]
                    + w2[sel, None] * attrs[t[2]][None, :])
            ab[sel] = vals
    return attrbuf, zbuf, np.isfinite(zbuf)


def vertex_normals(V, tris):
    fn = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-12)


def render(V, tris, W=720, H=720, yaw=0.0, pitch=0.0, scale=None, center=None,
           tex=None, uv=None, base_color=(0.78, 0.68, 0.62), light=(0.3, 0.35, 0.9),
           bg=(0.12, 0.12, 0.13), ambient=0.38, normals_fn=vertex_normals):
    """Рендер в float RGB [0,1]. V (N,3) в см. Возвращает изображение uint8 BGR для cv2."""
    V = np.asarray(V, np.float64)
    if center is None:
        center = (V.min(0) + V.max(0)) / 2
    if scale is None:
        ext = (V.max(0) - V.min(0))
        scale = 0.86 * min(W, H) / ext.max()
    R = look_rotation(yaw, pitch)
    Vc = (V - center) @ R.T
    xy = np.stack([W / 2 + scale * Vc[:, 0], H / 2 - scale * Vc[:, 1]], 1)
    depth = -Vc[:, 2]
    vn = normals_fn(V, tris) @ R.T
    nattr = vn
    abuf, zbuf, mask = rasterize(xy, depth, nattr, tris, W, H, fill=0.0)
    L = np.array(light, float)
    L /= np.linalg.norm(L)
    shade = ambient + (1 - ambient) * np.clip((abuf @ L) * 0.5 + 0.5, 0, 1) * 0.9
    if tex is not None and uv is not None:
        th, tw = tex.shape[:2]
        uvpix = uv * np.array([tw, th], np.float32)
        uvbuf, _, _ = rasterize(xy, depth, uvpix, tris, W, H)
        mapx = np.clip(uvbuf[..., 0] - 0.5, 0, tw - 1).astype(np.float32)
        mapy = np.clip(uvbuf[..., 1] - 0.5, 0, th - 1).astype(np.float32)
        col = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR)
        col = col[..., ::-1].astype(np.float32) / 255.0  # BGR->RGB
    else:
        col = np.broadcast_to(np.array(base_color, np.float32), (H, W, 3)).copy()
    img = np.clip(col * shade[..., None], 0, 1)
    img[~mask] = np.array(bg, np.float32)
    return (img[..., ::-1] * 255).astype(np.uint8), mask
