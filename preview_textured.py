# -*- coding: utf-8 -*-
"""Превью текстурированной модели: фронт, 3/4, профиль + фрагмент атласа."""
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softrender import render

ROOT = os.path.dirname(os.path.abspath(__file__))
S = np.load(os.path.join(ROOT, "shape_sub.npz"))
V = S["V"].astype(np.float64)
tris = S["tris"].astype(np.int64)
UV = np.load(os.path.join(ROOT, "uv_data.npz"))
uv = UV["uv"].astype(np.float32)
tex = cv2.imdecode(np.fromfile(os.path.join(ROOT, "face_albedo.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
tex_small = cv2.resize(tex, (512, 512), interpolation=cv2.INTER_AREA)

imgs = []
for yaw, pitch in ((0, 0), (35, 0), (90, 0), (-30, 15)):
    img, _ = render(V, tris, W=520, H=640, yaw=yaw, pitch=pitch, tex=tex, uv=uv, ambient=0.55)
    cv2.putText(img, "yaw %d pitch %d" % (yaw, pitch), (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    imgs.append(img)
sheet = np.hstack(imgs)
cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(ROOT, "preview_textured.jpg"))
cv2.imencode(".jpg", tex_small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(os.path.join(ROOT, "preview_atlas.jpg"))
print("wrote preview_textured.jpg", sheet.shape, "preview_atlas.jpg")
