# -*- coding: utf-8 -*-
"""Контакт-листы и таблица кадров для оценки пригодности скана."""
import os, json
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(ROOT, "frames_2fps")
rows = json.load(open(os.path.join(ROOT, "analysis.json"), encoding="utf-8"))
ok = [r for r in rows if r.get("ok")]

print("=== detected frames (sorted by time) ===")
print("file | yaw | pitch | roll | face_frac | sharp | jawOpen")
for r in ok:
    print("%-26s %6.1f %6.1f %6.1f  %.3f %7.1f  %.2f" % (
        r["file"], r["yaw"], r["pitch"], r["roll"], r["face_frac"], r["sharp"], r["jawOpen"]))

def load(name):
    return cv2.imdecode(np.fromfile(os.path.join(FR, name), dtype=np.uint8), cv2.IMREAD_COLOR)

def sheet(items, path, cols=4, cell_w=360, cell_h=640):
    """items: list of (name, caption)."""
    rows_n = (len(items) + cols - 1) // cols
    canvas = np.zeros((rows_n * cell_h, cols * cell_w, 3), np.uint8)
    for i, (name, cap) in enumerate(items):
        im = cv2.resize(load(name), (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cv2.putText(im, cap, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
        r, c = divmod(i, cols)
        canvas[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = im
    cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(path)
    print("wrote", os.path.basename(path), canvas.shape)

# 1) Обзор всего видео: 16 равномерно распределённых кадров
all_files = sorted(os.listdir(FR))
idx = np.linspace(0, len(all_files) - 1, 16).astype(int)
overview = [(all_files[i], all_files[i][6:19]) for i in idx]
sheet(overview, os.path.join(ROOT, "contact_all.jpg"))

# 2) Лучшие фронтальные кадры: |yaw|<20, лицо крупное, резкое
front = [r for r in ok if abs(r["yaw"]) < 20 and abs(r["pitch"]) < 25]
front.sort(key=lambda r: (r["face_frac"] * min(r["sharp"], 2000)), reverse=True)
best16 = front[:16]
sheet([(r["file"], "yaw %.0f p %.0f fr %.2f sh %.0f" % (r["yaw"], r["pitch"], r["face_frac"], r["sharp"])) for r in best16],
      os.path.join(ROOT, "contact_front_best.jpg"))
print("front candidates:", len(front), "-> best:", [r["file"] for r in best16[:6]])
root_best = best16[0] if best16 else None
if root_best:
    json.dump(root_best, open(os.path.join(ROOT, "best_frame.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("BEST:", root_best["file"], root_best["yaw"], root_best["pitch"], root_best["face_frac"], root_best["sharp"])
