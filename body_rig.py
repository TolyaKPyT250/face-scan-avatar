# -*- coding: utf-8 -*-
"""Humanoid skeleton and anatomically constrained skin weights.

Coordinates match gen_body2.py: centimetres, +Y up. The first five glTF
skin slots belong to the unchanged face rig; body weights use body joints only.
"""
import numpy as np

import character_spec as cs


def bone_specs(params=None):
    """Return (name, parent, world_position_cm) in parent-before-child order."""
    p = dict(params or {})
    core = cs.core_joints(p)
    floor = float(p.get("floor", -138.0))
    bones = [
        ("Hips", None, (0.0, -67.0, 0.0)),
        ("Spine", "Hips", (0.0, -48.0, 0.0)),
        ("Chest", "Spine", (0.0, -29.0, 0.0)),
    ]

    for side, label in ((1.0, "Left"), (-1.0, "Right")):
        joints = cs.limb_joints(p, side)
        bones.extend([
            (f"{label}Shoulder", "Chest", tuple(core["clavicle"] * np.array([side, 1.0, 1.0]))),
            (f"{label}UpperArm", f"{label}Shoulder", tuple(joints["shoulder"])),
            (f"{label}LowerArm", f"{label}UpperArm", tuple(joints["elbow"])),
            (f"{label}Hand", f"{label}LowerArm", tuple(joints["wrist"])),
        ])

        hand = cs.hand_layout(joints["wrist"], side, joints["elbow"])
        for digit in hand["fingers"]:
            n0 = f"{label}{digit['name']}Proximal"
            n1 = f"{label}{digit['name']}Intermediate"
            n2 = f"{label}{digit['name']}Distal"
            bones.extend([
                (n0, f"{label}Hand", tuple(digit["base"])),
                (n1, n0, tuple(digit["middle"])),
                (n2, n1, tuple(digit["tip"])),
            ])
        thumb = hand["thumb"]
        bones.extend([
            (f"{label}ThumbProximal", f"{label}Hand", tuple(thumb["base"])),
            (f"{label}ThumbIntermediate", f"{label}ThumbProximal", tuple(thumb["middle"])),
            (f"{label}ThumbDistal", f"{label}ThumbIntermediate", tuple(thumb["tip"])),
        ])

    for side, label in ((1.0, "Left"), (-1.0, "Right")):
        joints = cs.limb_joints(p, side)
        toes = np.array([joints["ankle"][0], floor + 3.3, 5.2], dtype=np.float64)
        bones.extend([
            (f"{label}UpperLeg", "Hips", tuple(joints["hip"])),
            (f"{label}LowerLeg", f"{label}UpperLeg", tuple(joints["knee"])),
            (f"{label}Foot", f"{label}LowerLeg", tuple(joints["ankle"])),
            (f"{label}Toes", f"{label}Foot", tuple(toes)),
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


def _segment_specs(params=None):
    """Segments and local influence radii (cm), derived from the shared joint spec."""
    names = {name for name, _, _ in bone_specs(params)}
    segments = [
        ("Hips", "Spine", 8.0),
        ("Spine", "Chest", 8.5),
    ]
    for label in ("Left", "Right"):
        segments.extend([
            ("Chest", f"{label}Shoulder", 6.5),
            (f"{label}Shoulder", f"{label}UpperArm", 5.0),
            (f"{label}UpperArm", f"{label}LowerArm", 4.2),
            (f"{label}LowerArm", f"{label}Hand", 3.8),
            (f"Hips", f"{label}UpperLeg", 7.0),
            (f"{label}UpperLeg", f"{label}LowerLeg", 7.0),
            (f"{label}LowerLeg", f"{label}Foot", 5.5),
            (f"{label}Foot", f"{label}Toes", 4.8),
        ])
        for digit in ("Index", "Middle", "Ring", "Pinky"):
            a = f"{label}{digit}Proximal"
            b = f"{label}{digit}Intermediate"
            c = f"{label}{digit}Distal"
            segments.extend([
                (f"{label}Hand", a, 1.15),
                (a, b, 0.95),
                (b, c, 0.82),
            ])
        segments.extend([
            (f"{label}Hand", f"{label}ThumbProximal", 1.5),
            (f"{label}ThumbProximal", f"{label}ThumbIntermediate", 1.25),
            (f"{label}ThumbIntermediate", f"{label}ThumbDistal", 1.05),
        ])
    return [(a, b, radius) for a, b, radius in segments if a in names and b in names]


def _point_segment_distance(points, a, b):
    ab = b - a
    denom = max(float(np.dot(ab, ab)), 1e-12)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    nearest = a[None, :] + t[:, None] * ab[None, :]
    distance = np.linalg.norm(points - nearest, axis=1)
    return distance, t


def _digit_regions(points, params=None):
    """Return nearest digit name per vertex; adjacent fingers are mutually exclusive."""
    p = dict(params or {})
    n = len(points)
    selected = np.full(n, "", dtype=object)
    best = np.full(n, np.inf, dtype=np.float64)
    y = points[:, 1]
    for side, label in ((1.0, "Left"), (-1.0, "Right")):
        if side > 0:
            side_mask = points[:, 0] > 0.0
        else:
            side_mask = points[:, 0] < 0.0
        if not np.any(side_mask):
            continue
        joints = cs.limb_joints(p, side)
        wrist = joints["wrist"]
        hand = cs.hand_layout(wrist, side, joints["elbow"])
        for digit in hand["fingers"]:
            d0, _ = _point_segment_distance(points, digit["base"], digit["middle"])
            d1, _ = _point_segment_distance(points, digit["middle"], digit["tip"])
            dist = np.minimum(d0, d1)
            eligible = side_mask & (y < hand["palm"][1] - 2.0) & (dist < 0.92)
            take = eligible & (dist < best)
            selected[take] = label + digit["name"]
            best[take] = dist[take]
        thumb = hand["thumb"]
        d0, _ = _point_segment_distance(points, thumb["base"], thumb["middle"])
        d1, _ = _point_segment_distance(points, thumb["middle"], thumb["tip"])
        dist = np.minimum(d0, d1)
        eligible = side_mask & (y < hand["palm"][1] - 1.0) & (dist < 1.45)
        take = eligible & (dist < best)
        selected[take] = label + "Thumb"
        best[take] = dist[take]
    return selected


def classify_body_regions(vertices_cm, params=None):
    """Public test helper: classify torso, arms/hands, legs and isolated digits."""
    points = np.asarray(vertices_cm, dtype=np.float64)
    p = dict(params or {})
    hip_y = float(p.get("hip_y", -67.0))
    abs_x = np.abs(points[:, 0])
    y = points[:, 1]
    leg = (y < hip_y + 7.0) & (abs_x < 17.0)
    hand = (y < -60.0) & (abs_x >= 17.0)
    arm_threshold = np.interp(y, [-60.0, -35.0, -10.0], [15.0, 13.0, 10.5])
    arm = ((y >= -60.0) & (abs_x > arm_threshold)) | hand
    torso = ~(leg | arm)
    digits = _digit_regions(points, p)
    finger = digits != ""
    return {
        "torso": torso,
        "arm": arm,
        "hand": hand,
        "leg": leg,
        "finger": finger,
        "digit": digits,
    }


def _allowed_joint_mask(points, specs, params=None):
    """Anatomical region masks. No face joints, opposite limbs or foreign fingers."""
    p = dict(params or {})
    regions = classify_body_regions(points, p)
    y = points[:, 1]
    x = points[:, 0]
    n = len(points)
    names = [name for name, _, _ in specs]
    allow = np.zeros((n, len(names)), dtype=bool)

    for ji, name in enumerate(names):
        if name == "Hips":
            allow[:, ji] = regions["torso"] | regions["leg"]
        elif name == "Spine":
            allow[:, ji] = regions["torso"]
        elif name == "Chest":
            allow[:, ji] = regions["torso"] | (regions["arm"] & (y > -38.0))

        elif name.startswith("Left"):
            side_ok = x > 0.0
            if name == "LeftShoulder":
                allow[:, ji] = side_ok & (y > -34.0) & (regions["torso"] | regions["arm"])
            elif name == "LeftUpperArm":
                allow[:, ji] = side_ok & regions["arm"] & (y > -52.0)
            elif name == "LeftLowerArm":
                allow[:, ji] = side_ok & regions["arm"] & (y < -25.0)
            elif name == "LeftHand":
                allow[:, ji] = side_ok & (regions["hand"] | regions["finger"])
            elif name.startswith("LeftUpperLeg") or name.startswith("LeftLowerLeg") or name.startswith("LeftFoot") or name.startswith("LeftToes"):
                allow[:, ji] = side_ok & regions["leg"]
            elif name.startswith("Left"):
                digit = name[len("Left"):]
                digit = digit.split("Proximal")[0].split("Intermediate")[0].split("Distal")[0]
                allow[:, ji] = side_ok & (regions["digit"] == ("Left" + digit))

        elif name.startswith("Right"):
            side_ok = x < 0.0
            if name == "RightShoulder":
                allow[:, ji] = side_ok & (y > -34.0) & (regions["torso"] | regions["arm"])
            elif name == "RightUpperArm":
                allow[:, ji] = side_ok & regions["arm"] & (y > -52.0)
            elif name == "RightLowerArm":
                allow[:, ji] = side_ok & regions["arm"] & (y < -25.0)
            elif name == "RightHand":
                allow[:, ji] = side_ok & (regions["hand"] | regions["finger"])
            elif name.startswith("RightUpperLeg") or name.startswith("RightLowerLeg") or name.startswith("RightFoot") or name.startswith("RightToes"):
                allow[:, ji] = side_ok & regions["leg"]
            elif name.startswith("Right"):
                digit = name[len("Right"):]
                digit = digit.split("Proximal")[0].split("Intermediate")[0].split("Distal")[0]
                allow[:, ji] = side_ok & (regions["digit"] == ("Right" + digit))
    return allow, regions


def _smooth_weights(weights, allowed, faces, iterations=12, blend=0.35):
    """Laplacian smoothing over mesh edges while preserving anatomical masks."""
    if faces is None or len(faces) == 0 or len(weights) == 0:
        return weights
    f = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]), axis=0)
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)
    if len(edges) == 0:
        return weights
    n = len(weights)
    degree = np.zeros(n, dtype=np.float64)
    np.add.at(degree, edges[:, 0], 1.0)
    np.add.at(degree, edges[:, 1], 1.0)
    degree = np.maximum(degree, 1.0)
    current = weights.copy()
    for _ in range(int(iterations)):
        accum = np.zeros_like(current)
        np.add.at(accum, edges[:, 0], current[edges[:, 1]])
        np.add.at(accum, edges[:, 1], current[edges[:, 0]])
        average = accum / degree[:, None]
        current = (1.0 - blend) * current + blend * average
        current[~allowed] = 0.0
        total = current.sum(axis=1, keepdims=True)
        current /= np.maximum(total, 1e-12)
    return current


def skin_weights(vertices_cm, params=None, joint_offset=5, faces=None,
                 neck_joint_index=0, neck_position_cm=(0.0, -10.0, -1.0),
                 smoothing_iterations=12):
    """Return normalized 4-influence weights with local, side- and digit-aware masks.

    The legacy neck arguments remain accepted for call compatibility, but body
    vertices never receive face-joint weights. Pass the full body F array to
    smooth over the connected mesh before material primitives are split.
    """
    points = np.asarray(vertices_cm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("vertices_cm must have shape (n, 3)")
    if len(points) == 0:
        return np.zeros((0, 4), np.uint8), np.zeros((0, 4), np.float32)

    specs = bone_specs(params)
    names = [name for name, _, _ in specs]
    lookup = {name: i for i, name in enumerate(names)}
    positions = {name: np.asarray(pos, dtype=np.float64) for name, _, pos in specs}
    allowed, regions = _allowed_joint_mask(points, specs, params)
    scores = np.zeros((len(points), len(names)), dtype=np.float64)

    for a_name, b_name, radius in _segment_specs(params):
        a = positions[a_name]
        b = positions[b_name]
        distance, t = _point_segment_distance(points, a, b)
        influence = np.clip(1.0 - distance / float(radius), 0.0, 1.0) ** 2
        ia, ib = lookup[a_name], lookup[b_name]
        if np.any(allowed[:, ia]):
            scores[:, ia] += influence * (1.0 - t) * allowed[:, ia]
        if np.any(allowed[:, ib]):
            scores[:, ib] += influence * t * allowed[:, ib]

    scores[~allowed] = 0.0
    totals = scores.sum(axis=1, keepdims=True)
    missing = totals[:, 0] <= 1e-12
    if np.any(missing):
        # Fallback is restricted to the same anatomical region and same side.
        miss_idx = np.where(missing)[0]
        for row in miss_idx:
            candidate = np.where(allowed[row])[0]
            if len(candidate) == 0:
                candidate = np.array([lookup["Hips"]], dtype=np.int64)
            d = np.linalg.norm(points[row][None, :] - np.asarray([positions[names[k]] for k in candidate]), axis=1)
            scores[row, candidate[int(np.argmin(d))]] = 1.0
        totals = scores.sum(axis=1, keepdims=True)

    scores /= np.maximum(totals, 1e-12)
    scores = _smooth_weights(scores, allowed, faces, iterations=smoothing_iterations)

    top = np.argpartition(scores, -min(4, scores.shape[1]), axis=1)[:, -4:]
    values = np.take_along_axis(scores, top, axis=1)
    order = np.argsort(values, axis=1)[:, ::-1]
    top = np.take_along_axis(top, order, axis=1)
    values = np.take_along_axis(values, order, axis=1)
    totals = values.sum(axis=1, keepdims=True)
    values /= np.maximum(totals, 1e-12)

    joint_ids = (top + int(joint_offset)).astype(np.uint8)
    weights = values.astype(np.float32)
    if not np.all(np.isfinite(weights)) or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Invalid body skin weights")
    return joint_ids, weights


def skin_vertices(vertices_cm, joints, weights, joint_matrices):
    """Apply four-influence linear blend skinning using world-space joint matrices."""
    points = np.asarray(vertices_cm, dtype=np.float64)
    joint_ids = np.asarray(joints, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    matrices = np.asarray(joint_matrices, dtype=np.float64)
    if joint_ids.shape != weights.shape or joint_ids.shape != (len(points), 4):
        raise ValueError("joints and weights must both have shape (n, 4)")
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError("joint_matrices must have shape (joint_count, 4, 4)")
    if joint_ids.size and int(joint_ids.max()) >= len(matrices):
        raise ValueError("joint index exceeds joint_matrices")
    hp = np.concatenate((points, np.ones((len(points), 1), dtype=np.float64)), axis=1)
    out = np.zeros_like(points)
    for k in range(4):
        transformed = np.einsum("nij,nj->ni", matrices[joint_ids[:, k]], hp)[:, :3]
        out += transformed * weights[:, k:k + 1]
    return out


if __name__ == "__main__":
    print("body bones:", len(bone_specs()))
    print("body skin slots:", len(bone_specs()), "(face slots remain 0..4)")
