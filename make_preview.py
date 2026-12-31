# -*- coding: utf-8 -*-
"""Превью профиля: рендер нейтрального лица (и лёгкой улыбки) в preview.jpg профиля."""
import os, sys
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("FACE_DATA_DIR") or ROOT
if not os.path.isdir(DATA_DIR):
    DATA_DIR = ROOT
os.environ["FACE_DATA_DIR"] = DATA_DIR
sys.path.insert(0, ROOT)
import train_refs as tr

center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))


def render(weights=None):
    w = np.zeros(44, np.float32)
    if weights:
        for k, v in weights.items():
            if k in tr.names:
                w[tr.names.index(k)] = v
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    eye_m = {'blinkL': float(w[8]), 'blinkR': float(w[9]),
             'squintL': float(w[10]), 'squintR': float(w[11]),
             'wideL': float(w[12]), 'wideR': float(w[13])}
    wrin = None
    if weights:
        wrin = {'smileL': float(w[tr.names.index('mouthSmileLeft')]) if 'mouthSmileLeft' in tr.names else 0.0,
                'smileR': float(w[tr.names.index('mouthSmileRight')]) if 'mouthSmileRight' in tr.names else 0.0,
                'wideL': float(w[12]), 'wideR': float(w[13]),
                'squintL': float(w[10]), 'squintR': float(w[11])}
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=1.0, anchor=ANCHOR, eye_m=eye_m, wrin=wrin)
    return ren


def main():
    out = os.path.join(DATA_DIR, "preview.jpg")
    if len(sys.argv) > 1:
        out = sys.argv[1]
    ren = render(None)
    ok, buf = cv2.imencode(".jpg", ren, [cv2.IMWRITE_JPEG_QUALITY, 92])
    buf.tofile(out)
    print("saved", out)


if __name__ == "__main__":
    main()
