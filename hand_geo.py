# -*- coding: utf-8 -*-
"""Faceted articulated hands with a shared forearm wrist ring."""
import numpy as np

from body_mesh import _MeshBuilder
import character_spec as cs


def _finger_sections(digit, radius_scale=1.0):
    base = np.asarray(digit["base"], dtype=np.float64)
    middle = np.asarray(digit["middle"], dtype=np.float64)
    tip = np.asarray(digit["tip"], dtype=np.float64)

    def mix(a, b, t):
        return a * (1.0 - t) + b * t

    points = [
        base,
        mix(base, middle, 0.32),
        mix(base, middle, 0.72),
        middle,
        mix(middle, tip, 0.32),
        mix(middle, tip, 0.76),
        tip,
    ]
    name_scale = {
        "Index": 0.98,
        "Middle": 1.04,
        "Ring": 0.96,
        "Pinky": 0.88,
    }.get(digit["name"], 1.0)
    radii = np.array([0.78, 0.76, 0.72, 0.68, 0.60, 0.50, 0.42], dtype=np.float64)
    radii *= float(radius_scale) * name_scale
    return [(point, float(radius), float(radius * 0.82)) for point, radius in zip(points, radii)]


def _thumb_sections(thumb):
    base = np.asarray(thumb["base"], dtype=np.float64)
    middle = np.asarray(thumb["middle"], dtype=np.float64)
    tip = np.asarray(thumb["tip"], dtype=np.float64)

    def mix(a, b, t):
        return a * (1.0 - t) + b * t

    points = [
        base,
        mix(base, middle, 0.30),
        mix(base, middle, 0.72),
        middle,
        mix(middle, tip, 0.40),
        tip,
    ]
    radii = [0.92, 0.88, 0.82, 0.76, 0.66, 0.55]
    return [(point, radius, radius * 0.82) for point, radius in zip(points, radii)]


def build_hand(side=1.0, params=None):
    """Build one 500–650 triangle hand and preserve the forearm's exact wrist ring."""
    side = 1.0 if float(side) >= 0.0 else -1.0
    p = dict(params or {})
    builder = _MeshBuilder()
    joints = cs.limb_joints(p, side)
    wrist = joints["wrist"]
    spec = cs.hand_layout(wrist, side, joints["elbow"])
    axis = spec["axis"]
    label = "Left" if side > 0 else "Right"
    arm_scale = float(p.get("arm_r", 1.0))

    # First ring is byte-for-byte equivalent in construction to the final arm
    # ring in body_mesh.py: same centre, direction, side count and superellipse.
    # Both surfaces are open at this ring and overlap exactly, preventing the
    # old 0.65 cm lateral step at the wrist.
    palm_sections = [
        (wrist, 2.25 * arm_scale, 2.15 * arm_scale),
        (wrist + axis * 1.6, 2.45 * arm_scale, 2.00 * arm_scale),
        (wrist + axis * 4.4, 2.78 * arm_scale, 1.82 * arm_scale),
        (wrist + axis * 7.1, 2.72 * arm_scale, 1.65 * arm_scale),
        (wrist + axis * 8.15, 2.55 * arm_scale, 1.45 * arm_scale),
    ]
    builder.path_loft(
        palm_sections, 0, sides=10, power=2.65,
        cap_start=False, cap_end=False,
    )
    wrist_ring = np.asarray(builder.vertices[:10], dtype=np.float64).copy()

    # Four independent fingers begin at the knuckle line. Their longer visible
    # sections and tapered phalanges now read as fingers, not spikes.
    for digit in spec["fingers"]:
        builder.path_loft(
            _finger_sections(digit), 0, sides=8, power=2.65,
            cap_start=False, cap_end=True,
        )

    # Opposed thumb grows from the outer palm and sweeps inward and forward.
    builder.path_loft(
        _thumb_sections(spec["thumb"]), 0, sides=8, power=2.6,
        cap_start=False, cap_end=True,
    )

    mesh = builder.finish({"side": label, **p})
    mesh["wrist_ring"] = wrist_ring
    mesh["wrist"] = wrist.copy()
    mesh["hand_axis"] = axis.copy()
    return mesh


def build_hands(params=None):
    """Build left and right hands into one skin mesh for the common body skin."""
    left = build_hand(1.0, params)
    right = build_hand(-1.0, params)
    offset = len(left["V"])
    vertices = np.vstack([left["V"], right["V"]])
    faces = np.vstack([left["F"], right["F"] + offset])
    materials = np.concatenate([left["Fmat"], right["Fmat"]])
    return {"V": vertices, "F": faces, "Fmat": materials, "params": dict(params or {})}


if __name__ == "__main__":
    for side in (1.0, -1.0):
        hand = build_hand(side)
        print(hand["params"]["side"], len(hand["V"]), "verts,", len(hand["F"]), "triangles")
