# -*- coding: utf-8 -*-
"""Параметры «Создания персонажа»: деформации лица/головы и параметры тела.
Используется и в face_creator.py (живое превью), и в build_avatar.py (экспорт GLB)."""
import numpy as np

# (ключ, подпись, группа, по умолчанию -1..1)
FACE_PARAMS = [
    ("face_w", "Ширина лица", "Лицо"),
    ("face_h", "Высота лица", "Лицо"),
    ("jaw_w", "Ширина челюсти", "Лицо"),
    ("jaw_len", "Длина челюсти", "Лицо"),
    ("chin_fwd", "Подбородок вперёд", "Лицо"),
    ("cheek_w", "Скулы / щёки", "Лицо"),
    ("brow_h", "Положение бровей", "Лицо"),
    ("nose_w", "Ширина носа", "Лицо"),
    ("nose_len", "Длина носа", "Лицо"),
    ("mouth_w", "Ширина рта", "Лицо"),
    ("lip_thick", "Толщина губ", "Лицо"),
]
BODY_PARAMS = [
    ("shoulder", "Ширина плеч", "Тело"),
    ("chest", "Грудь", "Тело"),
    ("waist", "Талия", "Тело"),
    ("hips", "Бёдра", "Тело"),
    ("arm_r", "Толщина рук", "Тело"),
    ("leg_r", "Толщина ног", "Тело"),
    ("muscle", "Мускулатура", "Тело"),
    ("fat", "Полнота", "Тело"),
]
ALL_PARAMS = FACE_PARAMS + BODY_PARAMS

DEFAULTS = {k: 0.0 for k, _, _ in ALL_PARAMS}
DEFAULTS["hair_tone"] = 0.35

# тело -> параметры gen_body2.build_body
def body_kwargs(params):
    g = lambda k: float(params.get(k, 0.0))
    return dict(
        shoulder=16.2 + 2.4 * g("shoulder"),
        chest_w=16.0 + 2.6 * g("chest"), chest_d=9.4 + 1.6 * g("chest"),
        waist_w=12.0 + 2.6 * g("waist"), waist_d=8.0 + 1.6 * g("waist"),
        hip_w=14.8 + 2.2 * g("hips"), hip_d=9.4 + 1.6 * g("hips"),
        arm_r=1.0 + 0.30 * g("arm_r"), leg_r=1.0 + 0.30 * g("leg_r"),
        muscle=max(-0.5, 1.0 * g("muscle")), fat=max(0.0, 1.8 * g("fat")),
    )


def deform(P, params, w=None):
    """Нежёсткая деформация вершин лица (см) по параметрам. P: (n,3) cm."""
    P = np.asarray(P, np.float64)
    g = lambda k: float(params.get(k, 0.0))
    Q = P.copy()
    x, y, z = P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy()
    # общие пропорции лица (относительно центра лица)
    cx, cy, cz = 0.0, -1.0, 1.0
    sx = 1.0 + 0.10 * g("face_w")
    sy = 1.0 + 0.06 * g("face_h")
    out = np.stack([cx + (x - cx) * sx, cy + (y - cy) * sy, cz + (z - cz) * 1.0], 1)
    x, y, z = out[:, 0], out[:, 1], out[:, 2]
    if w is not None:
        w = np.asarray(w, np.float64)
        x = x + x * 0.16 * g("jaw_w") * w
        y = y - 0.9 * g("jaw_len") * w
    def gauss(c, r):
        return np.exp(-(((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2))
    G = gauss((0.0, -8.0, 4.5), (3.5, 2.5, 3.0))
    z = z + 0.9 * g("chin_fwd") * G
    y = y - 0.4 * g("jaw_len") * G
    G = gauss((4.8, -2.8, 4.0), (2.4, 2.0, 2.6)) + gauss((-4.8, -2.8, 4.0), (2.4, 2.0, 2.6))
    x = x + np.sign(x) * 0.8 * g("cheek_w") * G
    G = gauss((3.0, 3.4, 5.2), (2.8, 1.3, 2.5)) + gauss((-3.0, 3.4, 5.2), (2.8, 1.3, 2.5))
    y = y + 0.8 * g("brow_h") * G
    G = gauss((0.0, -3.6, 6.5), (2.2, 1.5, 2.5))
    x = x + x * 0.28 * g("nose_w") * G
    G2 = gauss((0.0, -3.9, 6.6), (1.8, 1.4, 2.2))
    y = y - 0.6 * g("nose_len") * G2
    z = z + 0.45 * g("nose_len") * G2
    G = gauss((2.2, -4.3, 5.0), (1.3, 1.3, 1.5)) + gauss((-2.2, -4.3, 5.0), (1.3, 1.3, 1.5))
    x = x + np.sign(x) * 0.8 * g("mouth_w") * G
    G = gauss((0.0, -4.35, 5.7), (1.8, 0.9, 1.5))
    y = y + 0.35 * g("lip_thick") * G * np.sign(y + 4.3)
    return np.stack([x, y, z], 1)


def face_previews(values):
    return float(values.get("face_w", 0)), float(values.get("face_h", 0))
