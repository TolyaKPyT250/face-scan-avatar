# -*- coding: utf-8 -*-
"""Проверка записи 095131 после фикса петель глаз: кадр улыбки, грусти, бровей, рта."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
VIDEO = os.path.join(ROOT, "recordings", "face_live_20261231_095131.mp4")
D = np.load(os.path.join(OUT, "face_live_20261231_095131_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names

center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))
def proj(V):
    return np.stack([240 + ANCHOR[1] * (V[:, 0] - center0[0]),
                     180 - ANCHOR[1] * (V[:, 1] - center0[1])], 1)
loops = tr._get_eye_loops()
def eye_h(V):
    p = proj(V)
    return [float(p[lp, 1].max() - p[lp, 1].min()) for lp in loops]

def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w

def render(w):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    eye_m = {'blinkL': float(w[8]), 'blinkR': float(w[9]),
             'squintL': float(w[10]), 'squintR': float(w[11]),
             'wideL': float(w[12]), 'wideR': float(w[13])}
    wrin = {'smileL': float(w[names.index('mouthSmileLeft')]),
            'smileR': float(w[names.index('mouthSmileRight')]),
            'wideL': float(w[12]), 'wideR': float(w[13]),
            'squintL': float(w[10]), 'squintR': float(w[11])}
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=1.0, anchor=ANCHOR, eye_m=eye_m, wrin=wrin)
    return ren, V

cap = cv2.VideoCapture(VIDEO)
rows = []
for f, tag in ((218, 'smile'), (604, 'sad'), (288, 'browIn'), (808, 'jaw')):
    k = int(np.argmin(np.abs(idx - f)))
    raw = raw44(k)
    w = fa.live_weights(raw)
    ren, V = render(w)
    h_live = eye_h(V)
    V0 = tr.apply_morphs(tr.V_base, np.zeros(44, np.float32), tr.deltas)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cam = cv2.resize(fr[20:340, 180:480], (300, 320)) if ok else np.zeros((320, 300, 3), np.uint8)
    mod = cv2.resize(fr[20:340, 640 + 110:640 + 370], (300, 320)) if ok else np.zeros((320, 300, 3), np.uint8)
    rn = cv2.resize(ren[20:340, 110:370], (300, 320))
    row = np.hstack([cam, mod, rn])
    cv2.putText(row, "f%d %s eye_h=%.1f/%.1f" % (f, tag, h_live[0], h_live[1]), (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rows.append(row)
    print("f%d %s: smile=%.2f/%.2f cheek=%.2f/%.2f frown=%.2f/%.2f browIn=%.2f jaw=%.2f | eye_h live %.1f/%.1f (base %.1f/%.1f)" % (
        f, tag, w[names.index('mouthSmileLeft')], w[names.index('mouthSmileRight')],
        w[names.index('cheekSquintLeft')], w[names.index('cheekSquintRight')],
        w[names.index('mouthFrownLeft')], w[names.index('mouthFrownRight')],
        w[names.index('browInnerUp')], w[names.index('jawOpen')],
        h_live[0], h_live[1], eye_h(V0)[0], eye_h(V0)[1]))
cap.release()
mont = np.vstack(rows)
ok, buf = cv2.imencode('.jpg', mont)
buf.tofile(os.path.join(OUT, "live7_keyframes.jpg"))
print("saved train_out/live7_keyframes.jpg")
