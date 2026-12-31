# -*- coding: utf-8 -*-
"""Unity-Humanoid-friendly body skeleton and smooth skin weights.

Coordinates match gen_body2.py: centimetres, +Y up. The first five glTF
skin slots are reserved for the existing Neck, Head, Jaw and eye joints.
"""
import numpy as np


_FINGER_OFFSETS = (
    ("Index", -1.65, 10.0),
    ("Middle", -0.55, 10.8),
    ("Ring", 0.55, 10.0),
    ("Pinky", 1.65, 8.6),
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

    for side, label in ((1.0, "Left"), (-1.0, "Right")):
        clavicle = side * 3.5
        shoulder_joint = side * shoulder
        elbow = side * (shoulder + 3.0 * arm_r)
        wrist = side * (shoulder + 4.8 * arm_r)
        bones.extend([
            # Shoulder is the clavicle; UpperArm begins at the actual shoulder joint.
            (f"{label}Shoulder", "Chest", (clavicle, -12.5, -0.5)),
            (f"{label}UpperArm", f"{label}Shoulder", (shoulder_joint, -19.0, 0.0)),
            (f"{label}LowerArm", f"{label}UpperArm", (elbow, -45.5, 1.0)),
            (f"{label}Hand", f"{label}LowerArm", (wrist, -67.0, 2.6)),
        ])

        palm = np.array([wrist * 1.03, -75.8, 2.9], dtype=np.float64)
        for finger_name, offset, length in _FINGER_OFFSETS:
            spread = side * offset
            base = np.array([palm[0] + spread * 1.10, palm[1] - 4.0, palm[2] + 0.15])
            middle = np.array([palm[0] + spread * 1.20, base[1] - length * 0.52, palm[2] + 0.23])
            tip = np.array([palm[0] + spread * 1.30, base[1] - length, palm[2] + 0.30])
            n0 = f"{label}{finger_name}Proximal"
            n1 = f"{label}{finger_name}Intermediate"
            n2 = f"{label}{finger_name}Distal"
            bones.extend([
                (n0, f"{label}Hand", tuple(base)),
                (n1, n0, tuple(middle)),
                (n2, n1, tuple(tip)),
            ])

        thumb_base = np.array([palm[0] + side * 1.8, palm[1] - 1.5, palm[2] + 0.1])
        thumb_mid = np.array([palm[0] + side * 2.9, palm[1] - 3.2, palm[2] + 0.35])
        thumb_tip = np.array([palm[0] + side * 4.0, palm[1] - 5.0, palm[2] + 0.55])
        bones.extend([
            (f"{label}ThumbProximal", f"{label}Hand", tuple(thumb_base)),
            (f"{label}ThumbIntermediate", f"{label}ThumbProximal", tuple(thumb_mid)),
            (f"{label}ThumbDistal", f"{label}ThumbIntermediate", tuple(thumb_tip)),
        ])

    for side, label in ((1.0, "Left"), (-1.0, "Right")):
        hip = side * hip_w * 0.56
        knee = side * hip_w * 0.60
        ankle = side * hip_w * 0.62
        bones.extend([
            (f"{label}UpperLeg", "Hips", (hip, -67.0, 0.0)),
            (f"{label}LowerLeg", f"{label}UpperLeg", (knee, -96.0, 0.6)),
            (f"{label}Foot", f"{label}LowerLeg", (ankle, -131.0, 0.0)),
            (f"{label}Toes", f"{label}Foot", (ankle, floor + 3.3, 5.2)),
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
    ("Chest", "LeftShoulder"): 7.0,
    ("LeftShoulder", "LeftUpperArm"): 5.5,
    ("LeftUpperArm", "LeftLowerArm"): 4.5,
    ("LeftLowerArm", "LeftHand"): 4.0,
    ("LeftHand", "LeftIndexProximal"): 1.4,
    ("LeftIndexProximal", "LeftIndexIntermediate"): 0.95,
    ("LeftIndexIntermediate", "LeftIndexDistal"): 0.72,
    ("LeftHand", "LeftMiddleProximal"): 1.4,
    ("LeftMiddleProximal", "LeftMiddleIntermediate"): 0.95,
    ("LeftMiddleIntermediate", "LeftMiddleDistal"): 0.72,
    ("LeftHand", "LeftRingProximal"): 1.4,
    ("LeftRingProximal", "LeftRingIntermediate"): 0.95,
    ("LeftRingIntermediate", "LeftRingDistal"): 0.72,
    ("LeftHand", "LeftPinkyProximal"): 1.4,
    ("LeftPinkyProximal", "LeftPinkyIntermediate"): 0.95,
    ("LeftPinkyIntermediate", "LeftPinkyDistal"): 0.72,
    ("LeftHand", "LeftThumbProximal"): 1.4,
    ("LeftThumbProximal", "LeftThumbIntermediate"): 1.0,
    ("LeftThumbIntermediate", "LeftThumbDistal"): 0.78,
    ("Chest", "RightShoulder"): 7.0,
    ("RightShoulder", "RightUpperArm"): 5.5,
    ("RightUpperArm", "RightLowerArm"): 4.5,
    ("RightLowerArm", "RightHand"): 4.0,
    ("RightHand", "RightIndexProximal"): 1.4,
    ("RightIndexProximal", "RightIndexIntermediate"): 0.95,
    ("RightIndexIntermediate", "RightIndexDistal"): 0.72,
    ("RightHand", "RightMiddleProximal"): 1.4,
    ("RightMiddleProximal", "RightMiddleIntermediate"): 0.95,
    ("RightMiddleIntermediate", "RightMiddleDistal"): 0.72,
    ("RightHand", "RightRingProximal"): 1.4,
    ("RightRingProximal", "RightRingIntermediate"): 0.95,
    ("RightRingIntermediate", "RightRingDistal"): 0.72,
    ("RightHand", "RightPinkyProximal"): 1.4,
    ("RightPinkyProximal", "RightPinkyIntermediate"): 0.95,
    ("RightPinkyIntermediate", "RightPinkyDistal"): 0.72,
    ("RightHand", "RightThumbProximal"): 1.4,
    ("RightThumbProximal", "RightThumbIntermediate"): 1.0,
    ("RightThumbIntermediate", "RightThumbDistal"): 0.78,
    ("Hips", "LeftUpperLeg"): 7.0,
    ("LeftUpperLeg", "LeftLowerLeg"): 8.0,
    ("LeftLowerLeg", "LeftFoot"): 6.0,
    ("LeftFoot", "LeftToes"): 5.5,
    ("Hips", "RightUpperLeg"): 7.0,
    ("RightUpperLeg", "RightLowerLeg"): 8.0,
    ("RightLowerLeg", "RightFoot"): 6.0,
    ("RightFoot", "RightToes"): 5.5,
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
