# -*- coding: utf-8 -*-
"""Быстрая растеризация (z-buffer + атрибуты) на numba.
Совместим с softrender.rasterize по сигнатуре и семантике."""
import numpy as np
from numba import njit


@njit(cache=True)
def rasterize_fast(xy, depth, attrs, tris, W, H, fill, eps):
    """xy: (N,2) пиксели; depth: (N,) меньше — ближе; attrs: (N,K) или None-замена;
    tris: (M,3) индексы вершин. Возвращает (attrbuf (H,W,K), zbuf (H,W), mask (H,W)).
    mask = zbuf конечно."""
    K = attrs.shape[1]
    attrbuf = np.full((H, W, K), fill, np.float32)
    zbuf = np.full((H, W), np.inf, np.float32)
    for ti in range(tris.shape[0]):
        t0 = tris[ti, 0]
        t1 = tris[ti, 1]
        t2 = tris[ti, 2]
        x0 = xy[t0, 0]; y0 = xy[t0, 1]
        x1 = xy[t1, 0]; y1 = xy[t1, 1]
        x2 = xy[t2, 0]; y2 = xy[t2, 1]
        z0 = depth[t0]; z1 = depth[t1]; z2 = depth[t2]
        xmin = x0; ymin = y0; xmax = x0; ymax = y0
        if x1 < xmin: xmin = x1
        if x1 > xmax: xmax = x1
        if y1 < ymin: ymin = y1
        if y1 > ymax: ymax = y1
        if x2 < xmin: xmin = x2
        if x2 > xmax: xmax = x2
        if y2 < ymin: ymin = y2
        if y2 > ymax: ymax = y2
        ix0 = int(np.floor(xmin)); iy0 = int(np.floor(ymin))
        ix1 = int(np.ceil(xmax)); iy1 = int(np.ceil(ymax))
        if ix0 < 0: ix0 = 0
        if iy0 < 0: iy0 = 0
        if ix1 > W - 1: ix1 = W - 1
        if iy1 > H - 1: iy1 = H - 1
        if ix1 < ix0 or iy1 < iy0:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        for iy in range(iy0, iy1 + 1):
            Y = iy + 0.5
            for ix in range(ix0, ix1 + 1):
                X = ix + 0.5
                w0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / den
                w1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / den
                w2 = 1.0 - w0 - w1
                if w0 >= -eps and w1 >= -eps and w2 >= -eps:
                    zi = w0 * z0 + w1 * z1 + w2 * z2
                    if zi < zbuf[iy, ix]:
                        zbuf[iy, ix] = zi
                        for k in range(K):
                            attrbuf[iy, ix, k] = (w0 * attrs[t0, k]
                                                    + w1 * attrs[t1, k]
                                                    + w2 * attrs[t2, k])
    mask = np.isfinite(zbuf)
    return attrbuf, zbuf, mask


def rasterize_fast_attrs(xy, depth, attrs, tris, W, H, fill=0.0, eps=1e-4):
    """Обёртка: при attrs=None возвращает (None, zbuf, mask) так же, как softrender."""
    if attrs is None:
        # внутренний вызов без атрибутов
        attrbuf, zbuf, mask = rasterize_fast(xy, depth, np.zeros((xy.shape[0], 1), np.float32), tris, W, H, fill, eps)
        return None, zbuf, mask
    return rasterize_fast(xy, depth, attrs, tris, W, H, fill, eps)
