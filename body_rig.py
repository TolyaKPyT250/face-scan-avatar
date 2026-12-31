# -*- coding: utf-8 -*-
"""Небольшой humanoid-скелет и веса для процедурного тела.

Координаты совпадают с gen_body2.py: сантиметры, +Y вверх.
Первые пять joint slots в общем glTF skin зарезервированы под neck/head/jaw/eyes.
"""
import numpy as np


def bone_specs(params=None):
    """Возвращает (имя, родитель, мировая позиция в см) в порядке parent-before-child."""
    p = dict(params or {})
    shoulder = float(p.get("shoulder", 16.2))
    arm_r = float(p.get("arm_r", 1.0))
    hip_w = float(p.get("hip_w", 14.8))
    floor = float(p.get("floor", -138.0))

    bones = [
        ("hips", None, (0.0, -67.0, 0.0)),
        ("spine", "hips", (0.0, -48.0, 0.0)),
        ("chest", "spine", (0.0, -29.0, 0.0)),
        ("bodyNeck", "chest", (0.0, -12.0, -0.5)),
    ]

    for side, suffix in ((1.0, "L"), (-1.0, "R")):
        sh = side * shoulder
        upper = side * (shoulder + 1.5 * arm_r)
        elbow = side * (shoulder + 3.0 * arm_r)
        wrist = side * (shoulder + 4.8 * arm_r)
        bones.extend([
            (f"shoulder.{suffix}", "chest", (sh, -19.0, 0.0)),
            (f"upperArm.{suffix}", f"shoulder.{suffix}", (upper, -32.25, 0.5)),
            (f"elbow.{suffix}", f"upperArm.{suffix}", (elbow, -45.5, 1.0)),
            (f"wrist.{suffix}", f"elbow.{suffix}", (wrist, -67.0, 2.6)),
            (f"hand.{suffix}", f"wrist.{suffix}", (wrist * 1.03, -79.0, 2.9)),
        ])

    for side, suffix in ((1.0, "L"), (-1.0, "R")):
        hip = side * hip_w * 0.56
        knee = side * hip_w * 0.60
        ankle = side * hip_w * 0.62
        bones.extend([
            (f"thigh.{suffix}", "hips", (hip, -67.0, 0.0)),
            (f"knee.{suffix}", f"thigh.{suffix}", (knee, -96.0, 0.6)),
            (f"ankle.{suffix}", f"knee.{suffix}", (ankle, -131.0, 0.0)),
            (f"foot.{suffix}", f"ankle.{suffix}", (ankle, floor + 3.3, 5.2)),
        ])
    return bones


def append_nodes(nodes, params=None, root_node_index=1, root_position_cm=(0.0, -10.0, -1.0), scale=0.01):
    """Добавляет body bones в glTF nodes и возвращает node indices + мировые позиции."""
    specs = bone_specs(params)
    by_name = {}
    indices = {}
    root_position = np.asarray(root_position_cm, dtype=np.float64)
    positions = []
    for name, parent, pos in specs:
        world = np.asarray(pos, dtype=np.float64)
        parent_index = root_node_index if parent is None else indices[parent]
        parent_world = root_position if parent is None else by_name[parent]
        idx = len(nodes)
        local = ((world - parent_world) * float(scale)).tolist()
        nodes.append({"name": name, "translation": [float(x) for x in local]})
        nodes[parent_index].setdefault("children", []).append(idx)
        by_name[name] = world
        indices[name] = idx
        positions.append(world)
    return [indices[name] for name, _, _ in specs], np.asarray(positions, dtype=np.float64)


_SEGMENT_RADII = {
    ("hips", "spine"): 12.0,
    ("spine", "chest"): 11.0,
    ("chest", "bodyNeck"): 7.0,
    ("chest", "shoulder.L"): 7.0,
    ("shoulder.L", "upperArm.L"): 5.5,
    ("upperArm.L", "elbow.L"): 4.5,
    ("elbow.L", "wrist.L"): 4.0,
    ("wrist.L", "hand.L"): 3.5,
    ("chest", "shoulder.R"): 7.0,
    ("shoulder.R", "upperArm.R"): 5.5,
    ("upperArm.R", "elbow.R"): 4.5,
    ("elbow.R", "wrist.R"): 4.0,
    ("wrist.R", "hand.R"): 3.5,
    ("hips", "thigh.L"): 7.0,
    ("thigh.L", "knee.L"): 8.0,
    ("knee.L", "ankle.L"): 6.0,
    ("ankle.L", "foot.L"): 5.5,
    ("hips", "thigh.R"): 7.0,
    ("thigh.R", "knee.R"): 8.0,
    ("knee.R", "ankle.R"): 6.0,
    ("ankle.R", "foot.R"): 5.5,
}


def skin_weights(vertices_cm, params=None, joint_offset=5):
    """Distance-based smooth weights; результат подходит для glTF JOINTS_0/WEIGHTS_0."""
    points = np.asarray(vertices_cm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("vertices_cm must have shape (n, 3)")

    specs = bone_specs(params)
    names = [name for name, _, _ in specs]
    positions = {name: np.asarray(pos, dtype=np.float64) for name, _, pos in specs}
    lookup = {name: i for i, name in enumerate(names)}
    scores = np.zeros((len(points), len(names)), dtype=np.float64)

    for (a_name, b_name), radius in _SEGMENT_RADII.items():
        a = positions[a_name]
        b = positions[b_name]
        ab = b - a
        denom = max(float(np.dot(ab, ab)), 1e-9)
        t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
        nearest = a[None, :] + t[:, None] * ab[None, :]
        distance = np.linalg.norm(points - nearest, axis=1)
        influence = np.exp(-0.5 * (distance / float(radius)) ** 2)
        scores[:, lookup[a_name]] += influence * (1.0 - t)
        scores[:, lookup[b_name]] += influence * t

    if len(names) < 4:
        raise ValueError("At least four body joints are required")
    top = np.argpartition(scores, -4, axis=1)[:, -4:]
    values = np.take_along_axis(scores, top, axis=1)
    order = np.argsort(values, axis=1)[:, ::-1]
    top = np.take_along_axis(top, order, axis=1)
    values = np.take_along_axis(values, order, axis=1)
    totals = values.sum(axis=1, keepdims=True)
    bad = totals[:, 0] <= 1e-12
    if np.any(bad):
        top[bad] = 0
        values[bad] = 0.0
        values[bad, 0] = 1.0
        totals[bad] = 1.0
    weights = (values / totals).astype(np.float32)
    joints = (top + int(joint_offset)).astype(np.uint8)

    if not np.all(np.isfinite(weights)) or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Invalid body skin weights")
    return joints, weights
