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
    ("Index", 1.45, 6.7),
    ("Middle", 0.48, 7.2),
    ("Ring", -0.48, 6.9),
    ("Pinky", -1.45, 6.2),
)

# Thumb length and opposition are encoded in local hand axes below.
THUMB_LAYOUT = {
    "base_forward": 4.4,
    "base_lateral": 1.55,
    "base_depth": 0.25,
    "middle_forward": 2.5,
    "middle_lateral": -0.45,
    "middle_depth": 0.95,
    "tip_forward": 5.1,
    "tip_lateral": -1.15,
    "tip_depth": 1.8,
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


def hand_layout(wrist, side, elbow=None):
    """Return world-space hand landmarks in the limb's local anatomical frame.

    The wrist ring starts exactly at the forearm endpoint. The optional elbow
    argument keeps older callers working; production geometry and rig code pass
    it so the palm follows the forearm axis rather than an unrelated vertical
    object. The lateral axis controls finger spread, +Z is the palm depth axis.
    """
    side = 1.0 if float(side) >= 0.0 else -1.0
    wrist = np.asarray(wrist, dtype=np.float64)
    if elbow is None:
        axis = np.array([side * 0.16, -0.985, 0.06], dtype=np.float64)
    else:
        axis = wrist - np.asarray(elbow, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)

    lateral = np.array([side, 0.0, 0.0], dtype=np.float64)
    lateral -= float(np.dot(lateral, axis)) * axis
    lateral /= max(float(np.linalg.norm(lateral)), 1e-12)
    front = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    front -= float(np.dot(front, axis)) * axis
    front -= float(np.dot(front, lateral)) * lateral
    front /= max(float(np.linalg.norm(front)), 1e-12)

    palm = wrist + axis * 5.0 + front * 0.20
    fingers = []
    for name, offset, length in FINGER_LAYOUT:
        spread = float(offset)
        base = (
            wrist + axis * 8.0
            + lateral * (spread * 1.10)
            + front * 0.18
        )
        tip = (
            base + axis * float(length)
            + lateral * (spread * 0.08)
            + front * 0.25
        )
        middle = base + (tip - base) * 0.52
        fingers.append({
            "name": name,
            "base": base,
            "middle": middle,
            "tip": tip,
            "length": float(length),
        })

    thumb_base = (
        wrist + axis * THUMB_LAYOUT["base_forward"]
        + lateral * THUMB_LAYOUT["base_lateral"]
        + front * THUMB_LAYOUT["base_depth"]
    )
    thumb = {
        "base": thumb_base,
        "middle": (
            thumb_base + axis * THUMB_LAYOUT["middle_forward"]
            + lateral * THUMB_LAYOUT["middle_lateral"]
            + front * THUMB_LAYOUT["middle_depth"]
        ),
        "tip": (
            thumb_base + axis * THUMB_LAYOUT["tip_forward"]
            + lateral * THUMB_LAYOUT["tip_lateral"]
            + front * THUMB_LAYOUT["tip_depth"]
        ),
    }
    return {
        "wrist": wrist.copy(),
        "axis": axis,
        "lateral": lateral,
        "front": front,
        "palm": palm,
        "fingers": fingers,
        "thumb": thumb,
    }

def limb_joints(params=None, side=1.0):
    """Возвращает отражённые точки суставов для одной стороны тела."""
    side = 1.0 if float(side) >= 0.0 else -1.0
    p = core_joints(params)
    return {
        key: (value * np.array([side, 1.0, 1.0], dtype=np.float64))
        for key, value in p.items()
    }
