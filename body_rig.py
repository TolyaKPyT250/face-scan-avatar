# -*- coding: utf-8 -*-
"""Humanoid skeleton and smooth skin weights for the procedural body.

Coordinates match gen_body2.py: centimetres, +Y up. The first five glTF
skin slots are reserved for the existing Neck, Head, Jaw and eye joints.
"""
import numpy as np


_FINGER_OFFSETS = (
    ("Index", -1.5, 7.4),
    ("Middle", -0.5, 8.4),
    ("Ring", 0.5, 8.4),
    ("Pinky", 1.5, 7.4),
)


def bone_specs(params=None):
    """Return (name, parent, world_position_cm) in parent-before-child order."""
    p = dict(params or {})
    shoulder = float(p.get("shoulder", 16.2))
    arm_r = float(p.get("arm_r", 1.0))
    hip_w = float(p.get("hip_w", 14.8))
    floor = float(p.get("floor", -138.0))

    bones = [
        ("Hips", None, (0.0, -67.0, 0.0)),
        ("Spine", "Hips", (0.0, -48.0, 0.0)),
        ("Chest", "Spine", (0.0, -29.0, 0.0)),
    ]

    for side, suffix in ((1.0, "L"), (-1.0, "R")):
        sh = side * shoulder
        upper = side * (shoulder + 1.5 * arm_r)
        elbow = side * (shoulder + 3.0 * arm_r)
        wrist = side * (shoulder + 4.8 * arm_r)
        bones.extend([
            (f"Shoulder.{suffix}", "Chest", (sh, -19.0, 0.0)),
            (f"UpperArm.{suffix}", f"Shoulder.{suffix}", (upper, -32.25, 0.5)),
            (f"LowerArm.{suffix}", f"UpperArm.{suffix}", (elbow, -45.5, 1.0)),
            (f"Hand.{suffix}", f"LowerArm.{suffix}", (wrist, -67.0, 2.6)),
        ])

        palm = np.array([wrist * 1.03, -75.8, 2.9], dtype=np.float64)
        for finger_name, offset, length in _FINGER_OFFSETS:
            spread = side * offset
            base = np.array([palm[0] + spread * 0.82, palm[1] - 4.0, palm[2] + 0.15])
            middle = np.array([palm[0] + spread * 0.93, base[1] - length * 0.52, palm[2] + 0.23])
            tip = np.array([palm[0] + spread * 1.02, base[1] - length, palm[2] + 0.30])
            n0 = f"{finger_name}Proximal.{suffix}"
            n1 = f"{finger_name}Intermediate.{suffix}"
            n2 = f"{finger_name}Distal.{suffix}"
            bones.extend([
                (n0, f"Hand.{suffix}", tuple(base)),
                (n1, n0, tuple(middle)),
                (n2, n1, tuple(tip)),
            ])

        thumb_base = np.array([palm[0] + side * 1.8, palm[1] - 1.5, palm[2] + 0.1])
        thumb_mid = np.array([palm[0] + side * 2.9, palm[1] - 3.2, palm[2] + 0.35])
        thumb_tip = np.array([palm[0] + side * 4.0, palm[1] - 5.0, palm[2] + 0.55])
        bones.extend([
            (f"ThumbProximal.{suffix}", f"Hand.{suffix}", tuple(thumb_base)),
            (f"ThumbIntermediate.{suffix}", f"ThumbProximal.{suffix}", tuple(thumb_mid)),
            (f"ThumbDistal.{suffix}", f"ThumbIntermediate.{suffix}", tuple(thumb_tip)),
        ])

    for side, suffix in ((1.0, "L"), (-1.0, "R")):
        hip = side * hip_w * 0.56
        knee = side * hip_w * 0.60
        ankle = side * hip_w * 0.62
        bones.extend([
            (f"UpperLeg.{suffix}", "Hips", (hip, -67.0, 0.0)),
            (f"LowerLeg.{suffix}", f"UpperLeg.{suffix}", (knee, -96.0, 0.6)),
            (f"Foot.{suffix}", f"LowerLeg.{suffix}", (ankle, -131.0, 0.0)),
            (f"Toes.{suffix}", f"Foot.{suffix}", (ankle, floor + 3.3, 5.2)),
        ])
    return bones


def append_nodes(nodes, params=None, root_node_index=None, root_position_cm=(0.0, 0.0, 0.0), scale=0.01):
    """Append body bones; when root_node_index is None, first bone is a scene root."""
    specs = bone_specs(params)
    by_name = {}
    indices = {}
    root_position = np.asarray(root_position_cm, dtype=np.float64)
    positions = []
    for name, parent, pos in specs:
        world = np.asarray(pos, dtype=np.float64)
        if parent is None:
            parent_index = root_node_index
            parent_world = root_position
        else:
            parent_index = indices[parent]
            parent_world = by_name[parent]
        idx = len(nodes)
        local = ((world - parent_world) * float(scale)).tolist()
        nodes.append({"name": name, "translation": [float(x) for x in local]})
        if parent_index is not None:
            nodes[parent_index].setdefault("children", []).append(idx)
        by_name[name] = world
        indices[name] = idx
        positions.append(world)
    return [indices[name] for name, _, _ in specs], np.asarray(positions, dtype=np.float64)


_SEGMENT_RADII = {
    ("Hips", "Spine"): 12.0,
    ("Spine", "Chest"): 11.0,
    ("Chest", "Neck"): 7.0,
    ("Chest", "Shoulder.L"): 7.0,
    ("Shoulder.L", "UpperArm.L"): 5.5,
    ("UpperArm.L", "LowerArm.L"): 4.5,
    ("LowerArm.L", "Hand.L"): 4.0,
    ("Hand.L", "IndexProximal.L"): 1.4,
    ("IndexProximal.L", "IndexIntermediate.L"): 0.95,
    ("IndexIntermediate.L", "IndexDistal.L"): 0.72,
    ("Hand.L", "MiddleProximal.L"): 1.4,
    ("MiddleProximal.L", "MiddleIntermediate.L"): 0.95,
    ("MiddleIntermediate.L", "MiddleDistal.L"): 0.72,
    ("Hand.L", "RingProximal.L"): 1.4,
    ("RingProximal.L", "RingIntermediate.L"): 0.95,
    ("RingIntermediate.L", "RingDistal.L"): 0.72,
    ("Hand.L", "PinkyProximal.L"): 1.4,
    ("PinkyProximal.L", "PinkyIntermediate.L"): 0.95,
    ("PinkyIntermediate.L", "PinkyDistal.L"): 0.72,
    ("Hand.L", "ThumbProximal.L"): 1.4,
    ("ThumbProximal.L", "ThumbIntermediate.L"): 1.0,
    ("ThumbIntermediate.L", "ThumbDistal.L"): 0.78,
    ("Chest", "Shoulder.R"): 7.0,
    ("Shoulder.R", "UpperArm.R"): 5.5,
    ("UpperArm.R", "LowerArm.R"): 4.5,
    ("LowerArm.R", "Hand.R"): 4.0,
    ("Hand.R", "IndexProximal.R"): 1.4,
    ("IndexProximal.R", "IndexIntermediate.R"): 0.95,
    ("IndexIntermediate.R", "IndexDistal.R"): 0.72,
    ("Hand.R", "MiddleProximal.R"): 1.4,
    ("MiddleProximal.R", "MiddleIntermediate.R"): 0.95,
    ("MiddleIntermediate.R", "MiddleDistal.R"): 0.72,
    ("Hand.R", "RingProximal.R"): 1.4,
    ("RingProximal.R", "RingIntermediate.R"): 0.95,
    ("RingIntermediate.R", "RingDistal.R"): 0.72,
    ("Hand.R", "PinkyProximal.R"): 1.4,
    ("PinkyProximal.R", "PinkyIntermediate.R"): 0.95,
    ("PinkyIntermediate.R", "PinkyDistal.R"): 0.72,
    ("Hand.R", "ThumbProximal.R"): 1.4,
    ("ThumbProximal.R", "ThumbIntermediate.R"): 1.0,
    ("ThumbIntermediate.R", "ThumbDistal.R"): 0.78,
    ("Hips", "UpperLeg.L"): 7.0,
    ("UpperLeg.L", "LowerLeg.L"): 8.0,
    ("LowerLeg.L", "Foot.L"): 6.0,
    ("Foot.L", "Toes.L"): 5.5,
    ("Hips", "UpperLeg.R"): 7.0,
    ("UpperLeg.R", "LowerLeg.R"): 8.0,
    ("LowerLeg.R", "Foot.R"): 6.0,
    ("Foot.R", "Toes.R"): 5.5,
}


def skin_weights(vertices_cm, params=None, joint_offset=5, neck_joint_index=0,
                 neck_position_cm=(0.0, -10.0, -1.0)):
    """Return normalized 4-influence glTF weights; neck uses existing skin slot 0."""
    points = np.asarray(vertices_cm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("vertices_cm must have shape (n, 3)")

    specs = bone_specs(params)
    names = [name for name, _, _ in specs]
    positions = {name: np.asarray(pos, dtype=np.float64) for name, _, pos in specs}
    positions["Neck"] = np.asarray(neck_position_cm, dtype=np.float64)
    all_names = ["Neck"] + names
    lookup = {name: i for i, name in enumerate(all_names)}
    scores = np.zeros((len(points), len(all_names)), dtype=np.float64)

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
    joint_ids = np.asarray([neck_joint_index] + [joint_offset + i for i in range(len(names))], dtype=np.int64)
    joints = joint_ids[top].astype(np.uint8)

    if not np.all(np.isfinite(weights)) or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Invalid body skin weights")
    return joints, weights
