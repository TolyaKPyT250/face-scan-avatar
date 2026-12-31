# -*- coding: utf-8 -*-
import numpy as np

ROOT = r"D:\face-scan"
d = np.load(ROOT + r"\landmarks_2fps.npz", allow_pickle=False)
vs = []
for line in open(ROOT + r"\models\canonical_face_model.obj", encoding="utf-8"):
    if line.startswith("v "):
        vs.append([float(x) for x in line.split()[1:4]])
V = np.array(vs, np.float32)
print("V shape", V.shape)
i = 0
lm = d["lm"][i]
M = d["mat"][i]
w, h = d["wh"][i]
R = M[:3, :3]
t = M[:3, 3]
P = (R @ V.T).T + t  # canonical -> camera (cm)
lm = lm[:468]
u_true = lm[:, 0] * w
v_true = lm[:, 1] * h
Z = -P[:, 2]
for s in (1, -1):
    num = s * P[:, 0] / Z
    num2 = s * (-P[:, 1]) / Z
    f1 = np.sum(num * (u_true - w / 2)) / np.sum(num * num)
    f2 = np.sum(num2 * (v_true - h / 2)) / np.sum(num2 * num2)
    e1 = np.sqrt(np.mean((w / 2 + f1 * num - u_true) ** 2))
    e2 = np.sqrt(np.mean((h / 2 + f2 * num2 - v_true) ** 2))
    print("sign", s, "f_u=%.1f f_v=%.1f rms_u=%.2f rms_v=%.2f" % (f1, f2, e1, e2))
print("Z range (cm):", Z.min(), Z.max())
print("landmark z range:", lm[:, 2].min(), lm[:, 2].max())
print("canonical V ranges:", V.min(0), V.max(0))
