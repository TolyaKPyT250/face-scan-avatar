# -*- coding: utf-8 -*-
"""Показываю саму разницу ON-OFF (усиленную) и крупный кроп одного уголка рта."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "face_live_20270101_005203_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names


def raw44(k):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[k, bn.index(n)])
    return w


def render(w, on=True):
    V = tr.apply_morphs(tr.V_base, w, tr.deltas)
    em = {'blinkL': float(w[8]), 'blinkR': float(w[9]), 'squintL': float(w[10]), 'squintR': float(w[11]),
          'wideL': float(w[12]), 'wideR': float(w[13])}
    wr = None
    if on:
        wr = {'smileL': float(w[names.index('mouthSmileLeft')]), 'smileR': float(w[names.index('mouthSmileRight')]),
              'wideL': float(w[12]), 'wideR': float(w[13]), 'squintL': float(w[10]), 'squintR': float(w[11])}
    r, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                          eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                          eyeUv=(tr._eyeL_uv, tr._eyeR_uv), internal=0.6, anchor=tr._anchor,
                          eye_m=em, wrin=wr)
    return r


k = int(np.argmin(np.abs(idx - 294)))
w = fa.live_weights(raw44(k))
on = render(w, True).astype(np.float32)
off = render(w, False).astype(np.float32)
diff = np.clip((off - on) * 5.0, 0, 255).astype(np.uint8)  # затемнение*5
crop = (160, 130, 320, 370)  # y0,x0,y1,x1 (в 480x360)
za = cv2.resize(on.astype(np.uint8)[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
zb = cv2.resize(diff[crop[0]:crop[2], crop[1]:crop[3]], (0, 0), fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
row = np.hstack([za, zb])
ok, buf = cv2.imencode(".png", row)
buf.tofile(os.path.join(OUT, "wrin_diff_view.png"))
print("saved train_out/wrin_diff_view.png", row.shape)
