# -*- coding: utf-8 -*-
"""Faceted low-poly hand meshes driven by the shared humanoid hand specification."""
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
        "Pinky": 0.86,
    }.get(digit["name"], 1.0)
    radii = np.array([0.88, 0.84, 0.80, 0.77, 0.69, 0.59, 0.48], dtype=np.float64)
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
    radii = [1.08, 1.04, 0.98, 0.92, 0.80, 0.66]
    return [(point, radius, radius * 0.82) for point, radius in zip(points, radii)]


def build_hand(side=1.0, params=None):
    """Build one hand; returns V/F/Fmat/params. Target budget: about 500-650 triangles."""
    side = 1.0 if float(side) >= 0.0 else -1.0
    p = dict(params or {})
    builder = _MeshBuilder()
    joints = cs.limb_joints(p, side)
    wrist = joints["wrist"]
    spec = cs.hand_layout(wrist, side)
    palm = spec["palm"]
    label = "Left" if side > 0 else "Right"

    # Palm: six block-like cross sections, broad at the knuckles and tapered at wrist.
    palm_sections = [
        (wrist[1] + 0.25, palm[0] - 0.05, palm[2] - 0.05, 2.25, 1.75),
        (wrist[1] - 1.5, palm[0] - 0.02, palm[2], 2.55, 1.95),
        (palm[1] - 0.3, palm[0], palm[2] + 0.05, 2.95, 1.95),
        (palm[1] - 2.0, palm[0], palm[2] + 0.08, 3.15, 1.85),
        (palm[1] - 4.0, palm[0], palm[2] + 0.12, 3.12, 1.55),
        (palm[1] - 5.2, palm[0], palm[2] + 0.15, 2.75, 1.35),
    ]
    builder.vertical_loft(palm_sections, 0, sides=10, power=2.75)

    # Four distinct tapered fingers. Each has several rings around the knuckles
    # and phalange transitions; no voxel-resolution dependency or needle tips.
    for digit in spec["fingers"]:
        builder.path_loft(
            _finger_sections(digit), 0, sides=8, power=2.65,
            cap_start=False, cap_end=True,
        )

    # Opposed thumb is a separate curved loft, rooted at the index side of the palm.
    builder.path_loft(
        _thumb_sections(spec["thumb"]), 0, sides=8, power=2.6,
        cap_start=False, cap_end=True,
    )

    mesh = builder.finish({"side": label, **p})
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
