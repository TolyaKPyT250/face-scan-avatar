# -*- coding: utf-8 -*-
"""Извлечение кадров из видео 5307957069591130411.mp4 с частотой 2 кадра/с (steps 15 → 1.98 к/с)."""
import os
import cv2
import numpy as np

SRC = r"C:\Users\Анатолий\Downloads\38833FF26BA1D.UnigramPreview_g9c9v27vpyspw!App\5307957069591130411.mp4"
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "frames_2fps_vid2")
os.makedirs(OUT, exist_ok=True)
cap = cv2.VideoCapture(SRC)
fps = cap.get(cv2.CAP_PROP_FPS)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = max(1, int(round(fps / 2.0)))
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
            buf.tofile(os.path.join(OUT, "v2_%03d_t%05.2fs.jpg" % (saved, t)))
            saved += 1
    idx += 1
cap.release()
print("saved", saved, "frames to", OUT)

# контакт-лист
import glob
files = sorted(glob.glob(os.path.join(OUT, "*.jpg")))
if files:
    imgs = [cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_COLOR) for f in files[:16]]
    cols = 4
    rows = (len(imgs) + cols - 1) // cols
    cell_w, cell_h = 360, 640
    sheet = np.zeros((rows * cell_h, cols * cell_w, 3), np.uint8)
    for i, im in enumerate(imgs):
        im = cv2.resize(im, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cv2.putText(im, os.path.basename(files[i])[3:16], (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        r, c = divmod(i, cols)
        sheet[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = im
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(ROOT, "contact_vid2.jpg"))
print("wrote contact_vid2.jpg")