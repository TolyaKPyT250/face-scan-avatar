# -*- coding: utf-8 -*-
"""Проверка: поднятие ОДНОЙ брови не должно поднимать обе (после снятия симметризации бровей)."""
import os
import numpy as np
import cv2
import train_refs as tr
import facelive_app as fa

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "train_out")
D = np.load(os.path.join(OUT, "face_live_20261231_140903_bs.npz"))
idx = D["idx"]; bs = D["bs"]; bn = [str(x) for x in D["bs_names"]]
names = tr.names
center0, scale0 = tr._anchor
ANCHOR = (center0, scale0 * (1.0 / 0.6))

iL = bn.index("browOuterUpLeft"); iR = bn.index("browOuterUpRight")
iBL = bn.index("browDownLeft"); iBR = bn.index("browDownRight")

# ищем кадр с максимальной асимметрией внешних бровей
asym = bs[:, iL] - bs[:, iR]
k = int(np.argmax(np.abs(asym)))
f = int(idx[k])
print("frame f%d: raw browOuterUpL=%.3f R=%.3f | browDownL=%.3f R=%.3f | browInnerUp=%.3f" % (
    f, bs[k, iL], bs[k, iR], bs[k, iBL], bs[k, iBR], bs[k, bn.index('browInnerUp')]))


def raw44(kk):
    w = np.zeros(44, np.float32)
    for n in names:
        if n in bn:
            w[names.index(n)] = float(bs[kk, bn.index(n)])
    return w


w = fa.live_weights(raw44(k))
print("live weights: browOuterUpL=%.3f R=%.3f | browDownL=%.3f R=%.3f | browInnerUp=%.3f" % (
    w[names.index('browOuterUpLeft')], w[names.index('browOuterUpRight')],
    w[names.index('browDownLeft')], w[names.index('browDownRight')],
    w[names.index('browInnerUp')]))


def render(wt):
    V = tr.apply_morphs(tr.V_base, wt, tr.deltas)
    ren, _ = tr.render_face(V, tr.tris, tr.uv_face, tr.tex_face, yaw=0.0, pitch=0.0,
                            eyeV=(tr._eyeL_v, tr._eyeR_v), eyeF=(tr._eyeL_f, tr._eyeR_f),
                            eyeUv=(tr._eyeL_uv, tr._eyeR_uv),
                            internal=1.0, anchor=ANCHOR, eye_m=None, wrin=None)
    return ren


# старый вариант (с симметризацией бровей) для сравнения
w_old = w.copy()
for a, b in (('browOuterUpLeft', 'browOuterUpRight'), ('browDownLeft', 'browDownRight')):
    ia, ib = names.index(a), names.index(b)
    m = 0.5 * (w[ia] + w[ib]); w_old[ia] = m; w_old[ib] = m

# измерим подъём бровей по вершинам
browL = [336, 296, 334, 293, 300, 276, 283, 282]
browR = [251, 389, 356, 454, 323, 361, 288, 397]
V0 = tr.apply_morphs(tr.V_base, np.zeros(44, np.float32), tr.deltas)
ren_new = render(w)
ren_old = render(w_old)
for tag, wt in (("new", w), ("old(symm)", w_old)):
    V = tr.apply_morphs(tr.V_base, wt, tr.deltas)
    dL = float((V[browL, 1] - V0[browL, 1]).mean())
    dR = float((V[browR, 1] - V0[browR, 1]).mean())
    print("%s: left brow dy=%.3f cm, right brow dy=%.3f cm" % (tag, dL, dR))

sheet = np.hstack([ren_old[40:320, 90:390], ren_new[40:320, 90:390]])
cv2.putText(sheet, "old (symm) | new", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
ok, buf = cv2.imencode(".jpg", sheet)
buf.tofile(os.path.join(OUT, "brow_one_check.jpg"))
print("saved train_out/brow_one_check.jpg")
