# -*- coding: utf-8 -*-
"""Извлечение кадров из видео с заданной частотой (по умолчанию 2 кадра/с).

Использование: python extract_frames.py [видео] [fps]
Кадры пишутся в <FACE_DATA_DIR>/frames_2fps (FACE_DATA_DIR по умолчанию — папка скрипта).
cv2.imwrite на Windows не пишет в путь с кириллицей, поэтому используем imencode + tofile.
"""
import os, sys
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
DEFAULT_SRC = r"C:\Users\Анатолий\Downloads\38833FF26BA1D.UnigramPreview_g9c9v27vpyspw!App\5307957069591130222.mp4"

args = sys.argv[1:]
SRC = args[0] if len(args) > 0 else DEFAULT_SRC
TARGET_FPS = float(args[1]) if len(args) > 1 else 2.0
OUT = os.path.join(DATA_DIR, "frames_2fps")

os.makedirs(OUT, exist_ok=True)
for fn in os.listdir(OUT):
    if fn.lower().endswith((".jpg", ".jpeg", ".png")):
        try:
            os.remove(os.path.join(OUT, fn))
        except OSError:
            pass

cap = cv2.VideoCapture(SRC)
if not cap.isOpened():
    print("ERROR: cannot open video:", SRC)
    sys.exit(2)
fps = cap.get(cv2.CAP_PROP_FPS)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if not fps or fps != fps or fps <= 0:
    fps = 25.0
step = max(1, int(round(fps / TARGET_FPS)))
print("fps=%.3f frames=%d dur=%.2fs -> every %d frame(s) = %.2f fps" % (fps, n, n / fps, step, fps / step))
idx = 0
saved = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    if idx % step == 0:
        t = idx / fps
        ok2, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if ok2:
            buf.tofile(os.path.join(OUT, "frame_%03d_t%05.2fs.jpg" % (saved, t)))
            saved += 1
    idx += 1
cap.release()
if saved == 0:
    print("ERROR: no frames extracted (unsupported codec?)")
    sys.exit(3)
print("saved", saved, "frames to", OUT)
print("first file exists:", os.path.exists(os.path.join(OUT, "frame_000_t00.00s.jpg")))
