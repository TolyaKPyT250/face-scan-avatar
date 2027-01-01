# -*- coding: utf-8 -*-
"""Единая спецификация позиций тела и кистей.

Все координаты заданы в сантиметрах в системе gen_body2.py: +Y вверх,
+Z вперёд. Этот модуль общий для SDF-геометрии и humanoid-скелета.
"""
import numpy as np


# Порядок от большого пальца к мизинцу по стороне указательного пальца.
# Положительный offset всегда находится на латеральной стороне кисти,
# рядом с которой начинается большой палец.
FINGER_LAYOUT = (
    ("Index", 1.65, 7.6),
    ("Middle", 0.55, 8.4),
    ("Ring", -0.55, 7.8),
    ("Pinky", -1.65, 6.8),
)

THUMB_LAYOUT = {
    "base_x": 1.6,
    "base_y": -1.8,
    "base_z": 0.35,
    "middle_x": 1.8,
    "middle_y": -4.0,
    "middle_z": 1.45,
    "tip_x": 0.9,
    "tip_y": -6.0,
    "tip_z": 2.35,
}


def core_joints(params=None):
    """Канонические суставы левой стороны (+X) и корпуса."""
    p = dict(params or {})
    shoulder = float(p.get("shoulder", 16.2))
    arm_r = float(p.get("arm_r", 1.0))
    hip_w = float(p.get("hip_w", 14.8))
    return {
        "clavicle": np.array([3.5, -12.5, -0.5], dtype=np.float64),
        "shoulder": np.array([shoulder, -19.0, 0.0], dtype=np.float64),
        # Mild A-pose: upper arm is held about 9 degrees away from the torso.
        "elbow": np.array([shoulder + 4.4 * arm_r, -45.5, 1.0], dtype=np.float64),
        "wrist": np.array([shoulder + 7.0 * arm_r, -67.0, 2.6], dtype=np.float64),
        "hip": np.array([hip_w * 0.56, float(p.get("hip_y", -67.0)), 0.0], dtype=np.float64),
        "knee": np.array([hip_w * 0.60, float(p.get("knee_y", -96.0)), 0.6], dtype=np.float64),
        "ankle": np.array([hip_w * 0.62, float(p.get("ankle_y", -131.0)), 0.0], dtype=np.float64),
    }


def hand_layout(wrist, side):
    """Общие точки ладони, четырёх пальцев и противопоставленного большого пальца.

    side=+1 для левой руки (положительный X), side=-1 для правой.
    Возвращает мировые точки; геометрия и bone_specs используют именно их.
    """
    side = 1.0 if float(side) >= 0.0 else -1.0
    wrist = np.asarray(wrist, dtype=np.float64)
    palm = np.array([wrist[0] * 1.03, wrist[1] - 6.5, wrist[2] + 0.3], dtype=np.float64)

    fingers = []
    for name, offset, length in FINGER_LAYOUT:
        spread = side * offset
        start = np.array([
            palm[0] + spread * 1.10,
            palm[1] - 3.0,
            palm[2] + 0.15,
        ], dtype=np.float64)
        end = np.array([
            palm[0] + spread * 1.30,
            start[1] - length,
            palm[2] + 0.30,
        ], dtype=np.float64)
        middle = start + (end - start) * 0.52
        fingers.append({
            "name": name,
            "base": start,
            "middle": middle,
            "tip": end,
            "length": float(length),
        })

    thumb = {
        "base": palm + side * np.array([THUMB_LAYOUT["base_x"], 0.0, 0.0])
                + np.array([0.0, THUMB_LAYOUT["base_y"], THUMB_LAYOUT["base_z"]]),
        "middle": palm + side * np.array([THUMB_LAYOUT["middle_x"], 0.0, 0.0])
                  + np.array([0.0, THUMB_LAYOUT["middle_y"], THUMB_LAYOUT["middle_z"]]),
        "tip": palm + side * np.array([THUMB_LAYOUT["tip_x"], 0.0, 0.0])
               + np.array([0.0, THUMB_LAYOUT["tip_y"], THUMB_LAYOUT["tip_z"]]),
    }
    return {"palm": palm, "fingers": fingers, "thumb": thumb}


def limb_joints(params=None, side=1.0):
    """Возвращает отражённые точки суставов для одной стороны тела."""
    side = 1.0 if float(side) >= 0.0 else -1.0
    p = core_joints(params)
    return {
        key: (value * np.array([side, 1.0, 1.0], dtype=np.float64))
        for key, value in p.items()
    }
