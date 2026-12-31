# -*- coding: utf-8 -*-
"""Быстрое превью формы (без текстуры) + проверка ориентации нормалей в центральной зоне."""
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softrender import render, vertex_normals

ROOT = os.path.dirname(os.path.abspath(__file__))
S = np.load(os.path.join(ROOT, "shape_sub.npz"))
V = S["V"].astype(np.float64)
tris = S["tris"].astype(np.int64)

# ориентация в центре (нос/щеки)
cen = V[tris].mean(1)
mid = (np.abs(cen[:, 0]) < 4) & (cen[:, 1] > -6) & (cen[:, 1] < 4)
fn = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
nz = fn[mid, 2] / (np.linalg.norm(fn[mid], axis=1) + 1e-12)
print("central face mean nz: %.3f (должно быть > 0 для наружных нормалей)" % nz.mean())
print("bbox:", np.round(V.min(0), 2), np.round(V.max(0), 2))

imgs = []
for yaw in (0, 35, 90, 180):
    img, _ = render(V, tris, W=480, H=640, yaw=yaw, pitch=0, base_color=(0.78, 0.68, 0.62))
    cv2.putText(img, "yaw %d" % yaw, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    imgs.append(img)
out = np.hstack(imgs)
cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(ROOT, "preview_shape.jpg"))
print("wrote preview_shape.jpg", out.shape)
