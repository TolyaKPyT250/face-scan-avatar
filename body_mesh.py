# -*- coding: utf-8 -*-
"""Parametric, faceted low-poly body built from controlled loft sections.

Coordinate system: centimetres, +Y up, +Z forward. This deliberately avoids
SDF sphere unions: silhouette is defined by section profiles and limb splines.
"""
import numpy as np

import character_spec as cs


MAT_SKIN, MAT_SHIRT, MAT_PANTS, MAT_SHOES = 0, 1, 2, 3
MAT_NAMES = ["BodySkin", "Shirt", "Pants", "Shoes"]
MAT_COLORS = [
    (0.78, 0.59, 0.49),
    (0.37, 0.39, 0.42),
    (0.07, 0.075, 0.09),
    (0.045, 0.05, 0.06),
]


class _MeshBuilder:
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.materials = []

    @staticmethod
    def _superellipse(cos_a, sin_a, power):
        exponent = 2.0 / float(power)
        return (
            np.sign(cos_a) * np.abs(cos_a) ** exponent,
            np.sign(sin_a) * np.abs(sin_a) ** exponent,
        )

    def _append_loft(self, ring_points, centers, material, cap_start=False, cap_end=False,
                     cap_directions=None):
        if len(ring_points) < 2:
            return
        sides = len(ring_points[0])
        base = len(self.vertices)
        for ring in ring_points:
            self.vertices.extend(np.asarray(ring, dtype=np.float64).tolist())

        for k in range(len(ring_points) - 1):
            upper = base + k * sides
            lower = base + (k + 1) * sides
            center = 0.5 * (np.asarray(centers[k]) + np.asarray(centers[k + 1]))
            for j in range(sides):
                j2 = (j + 1) % sides
                quad = [
                    [upper + j, upper + j2, lower + j],
                    [upper + j2, lower + j2, lower + j],
                ]
                for tri in quad:
                    p0, p1, p2 = (np.asarray(self.vertices[i]) for i in tri)
                    normal = np.cross(p1 - p0, p2 - p0)
                    face_center = (p0 + p1 + p2) / 3.0
                    radial = face_center - center
                    if float(np.dot(normal, radial)) < 0.0:
                        tri[1], tri[2] = tri[2], tri[1]
                    self.faces.append(tri)
                    self.materials.append(int(material))

        if cap_directions is None:
            start_dir = np.asarray(centers[0]) - np.asarray(centers[1])
            end_dir = np.asarray(centers[-1]) - np.asarray(centers[-2])
        else:
            start_dir, end_dir = (np.asarray(v, dtype=np.float64) for v in cap_directions)

        def cap(ring_index, direction):
            ring_base = base + ring_index * sides
            center_idx = len(self.vertices)
            center_point = np.mean(ring_points[ring_index], axis=0)
            self.vertices.append(center_point.tolist())
            for j in range(sides):
                j2 = (j + 1) % sides
                tri = [center_idx, ring_base + j, ring_base + j2]
                p0, p1, p2 = (np.asarray(self.vertices[i]) for i in tri)
                normal = np.cross(p1 - p0, p2 - p0)
                if float(np.dot(normal, direction)) < 0.0:
                    tri[1], tri[2] = tri[2], tri[1]
                self.faces.append(tri)
                self.materials.append(int(material))

        if cap_start:
            cap(0, start_dir)
        if cap_end:
            cap(len(ring_points) - 1, end_dir)

    def vertical_loft(self, sections, material, sides=12, power=2.8,
                      cap_top=True, cap_bottom=True):
        """Loft horizontal superellipse sections, ordered from top to bottom."""
        sections = sorted(sections, key=lambda section: float(section[0]), reverse=True)
        ring_points, centers = [], []
        for y, cx, cz, rx, rz in sections:
            center = np.array([cx, y, cz], dtype=np.float64)
            centers.append(center)
            ring = []
            for j in range(sides):
                a = 2.0 * np.pi * j / sides
                sx, sz = self._superellipse(np.cos(a), np.sin(a), power)
                ring.append([
                    cx + float(rx) * sx,
                    float(y),
                    cz + float(rz) * sz,
                ])
            ring_points.append(np.asarray(ring, dtype=np.float64))
        self._append_loft(
            ring_points, centers, material,
            cap_start=cap_top, cap_end=cap_bottom,
            cap_directions=(np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])),
        )

    def path_loft(self, sections, material, sides=10, power=2.65,
                  cap_start=True, cap_end=True):
        """Loft elliptical sections normal to a polyline; sections are ordered along it."""
        ring_points, centers, tangents = [], [], []
        centers_raw = [np.asarray(section[0], dtype=np.float64) for section in sections]
        for i, section in enumerate(sections):
            center, rx, rz = np.asarray(section[0], dtype=np.float64), float(section[1]), float(section[2])
            if i == 0:
                tangent = centers_raw[1] - centers_raw[0]
            elif i == len(sections) - 1:
                tangent = centers_raw[-1] - centers_raw[-2]
            else:
                tangent = centers_raw[i + 1] - centers_raw[i - 1]
            tangent /= max(float(np.linalg.norm(tangent)), 1e-12)

            reference = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            u = np.cross(reference, tangent)
            if np.linalg.norm(u) < 1e-6:
                reference = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                u = np.cross(reference, tangent)
            u /= max(float(np.linalg.norm(u)), 1e-12)
            v = np.cross(tangent, u)
            v /= max(float(np.linalg.norm(v)), 1e-12)

            ring = []
            for j in range(sides):
                a = 2.0 * np.pi * j / sides
                sx, sz = self._superellipse(np.cos(a), np.sin(a), power)
                point = center + u * (rx * sx) + v * (rz * sz)
                ring.append(point)
            centers.append(center)
            tangents.append(tangent)
            ring_points.append(np.asarray(ring, dtype=np.float64))

        self._append_loft(
            ring_points, centers, material,
            cap_start=cap_start, cap_end=cap_end,
            cap_directions=(-tangents[0], tangents[-1]),
        )

    def finish(self, params):
        vertices = np.asarray(self.vertices, dtype=np.float32)
        faces = np.asarray(self.faces, dtype=np.int64)
        materials = np.asarray(self.materials, dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise RuntimeError("Body loft produced an invalid vertex array")
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) != len(materials):
            raise RuntimeError("Body loft produced invalid triangle/material arrays")
        if len(faces) and int(faces.max()) >= len(vertices):
            raise RuntimeError("Body loft produced an out-of-range face index")
        if not np.all(np.isfinite(vertices)):
            raise RuntimeError("Body loft contains non-finite vertices")
        return {"V": vertices, "F": faces, "Fmat": materials, "params": dict(params)}


def defaults():
    return dict(
        floor=-138.0,
        shoulder=16.2,
        chest_w=16.0, chest_d=9.4,
        waist_w=12.0, waist_d=8.0,
        hip_w=14.8, hip_d=9.4,
        hip_y=-67.0, knee_y=-96.0, ankle_y=-131.0,
        arm_r=1.0, leg_r=1.0, fat=0.0, muscle=0.0,
        sleeve_y=-33.0, hem_y=-63.0, shoe_y=-129.5,
    )


def build_body(params=None, step=None, bounds=None):
    """Build PS2-style faceted torso, sleeves, skin arms, pants and low-poly sneakers.

    The legacy step and bounds arguments are accepted for call compatibility;
    the new loft mesh is profile-driven and does not use a voxel grid.
    """
    p = defaults()
    if params:
        p.update({key: float(value) for key, value in params.items() if key in p})
    builder = _MeshBuilder()
    core = cs.core_joints(p)
    fat = float(p["fat"])
    muscle = float(p["muscle"])
    arm_scale = float(p["arm_r"])
    leg_scale = float(p["leg_r"])

    chest_w = float(p["chest_w"]) + fat + 0.55 * muscle
    chest_d = float(p["chest_d"]) + fat + 0.35 * muscle
    waist_w = float(p["waist_w"]) + fat
    waist_d = float(p["waist_d"]) + 0.65 * fat
    hip_w = float(p["hip_w"]) + fat
    hip_d = float(p["hip_d"]) + 0.7 * fat

    # Shirt torso: angular sections define chest, waist and hem. Shoulders are
    # a continuous sloped silhouette, not a row of spherical shoulder blobs.
    shirt_sections = [
        # Broad upper ring overlaps the collar and fully hides the lower neck.
        (-13.0, 0.0, -0.55, 5.95, 5.35),
        (-14.5, 0.0, -0.65, 7.6, 5.5),
        (-17.0, 0.0, -0.45, 12.0, 6.7),
        (-19.5, 0.0, -0.15, 15.1, 8.0),
        (-22.0, 0.0, 0.0, 16.2, 8.9),
        (-26.0, 0.0, 0.15, chest_w, chest_d),
        (-30.0, 0.0, 0.2, chest_w, chest_d),
        (-35.0, 0.0, 0.2, chest_w * 0.98, chest_d * 0.98),
        (-40.0, 0.0, 0.15, 14.5 + 0.5 * muscle, 8.6),
        (-45.0, 0.0, 0.1, waist_w + 0.5, waist_d),
        (-49.0, 0.0, 0.1, waist_w, waist_d),
        (-54.0, 0.0, 0.05, waist_w + 0.35, waist_d + 0.2),
        (-58.0, 0.0, 0.0, 13.0 + fat, 8.0 + 0.4 * fat),
        (-61.0, 0.0, 0.0, 13.5 + fat, 8.15 + 0.4 * fat),
        (-63.0, 0.0, 0.0, 13.7 + fat, 8.2 + 0.4 * fat),
        (-64.0, 0.0, 0.0, 13.35 + fat, 7.9 + 0.4 * fat),
    ]
    builder.vertical_loft(shirt_sections, MAT_SHIRT, sides=16, power=3.0)

    # A compact folded collar sits around the base of the neck.
    collar_sections = [
        (-11.2, 0.0, -0.55, 5.95, 5.35),
        (-11.8, 0.0, -0.55, 6.15, 5.55),
        (-12.7, 0.0, -0.55, 6.15, 5.55),
        (-13.7, 0.0, -0.55, 6.05, 5.45),
    ]
    # The upper opening sits outside the neck; the lower edge is buried 0.7 cm
    # inside the shirt torso so neither an open tube nor the neck seam is visible.
    builder.vertical_loft(collar_sections, MAT_SHIRT, sides=16, power=2.7,
                          cap_top=False, cap_bottom=False)

    # Pants pelvis: one faceted hip shell; the two legs overlap into it at the crotch.
    pelvis_sections = [
        (-56.0, 0.0, 0.0, hip_w * 0.93, hip_d * 0.92),
        (-60.0, 0.0, 0.0, hip_w, hip_d),
        (-64.0, 0.0, 0.0, hip_w * 0.98, hip_d * 0.96),
        (-68.0, 0.0, 0.0, hip_w * 0.94, hip_d * 0.93),
        (-72.0, 0.0, 0.0, hip_w * 0.88, hip_d * 0.88),
        (-76.0, 0.0, 0.0, hip_w * 0.82, hip_d * 0.81),
        (-79.0, 0.0, 0.0, hip_w * 0.76, hip_d * 0.75),
    ]
    builder.vertical_loft(pelvis_sections, MAT_PANTS, sides=14, power=2.7)

    def along(a, b, t):
        return a * (1.0 - t) + b * t

    # Arms are individual lofts with an actual elbow profile. The shirt gets a
    # clavicle-to-deltoid bridge: its medial rings are buried in the torso and
    # its outer rings are weighted into the upper arm, like a low-poly deltoid
    # helper surface rather than a loose spherical shoulder cap.
    shoulder_bridge_ranges = []
    forearm_wrist_rings = []
    for side in (1.0, -1.0):
        joints = cs.limb_joints(p, side)
        shoulder, elbow, wrist = joints["shoulder"], joints["elbow"], joints["wrist"]

        bridge_start = len(builder.vertices)
        bridge_sections = [
            (np.array([side * 7.8, -18.2, -0.35], dtype=np.float64), 2.65, 3.65),
            (np.array([side * 10.7, -18.45, -0.22], dtype=np.float64), 3.25, 4.15),
            (np.array([side * 13.6, -18.8, -0.08], dtype=np.float64), 3.85, 4.35),
            (shoulder.copy(), 4.05, 4.15),
        ]
        builder.path_loft(bridge_sections, MAT_SHIRT, sides=10, power=3.0,
                          cap_start=True, cap_end=True)
        shoulder_bridge_ranges.append((bridge_start, len(builder.vertices)))

        # Skin arm begins below the shirt's shoulder bridge. Its endpoint at
        # the wrist is intentionally open so the hand can share the same ring.
        arm_sections = [
            (shoulder + np.array([0.0, -1.0, 0.0]), 4.25 * arm_scale, 3.95 * arm_scale),
            (along(shoulder, elbow, 0.12), 4.25 * arm_scale, 3.85 * arm_scale),
            (along(shoulder, elbow, 0.28), 4.05 * arm_scale + 0.15 * muscle, 3.7 * arm_scale),
            (along(shoulder, elbow, 0.46), 3.55 * arm_scale + 0.15 * muscle, 3.35 * arm_scale),
            (elbow, 3.35 * arm_scale, 3.15 * arm_scale),
            (along(elbow, wrist, 0.18), 3.25 * arm_scale, 3.05 * arm_scale),
            (along(elbow, wrist, 0.42), 3.05 * arm_scale, 2.85 * arm_scale),
            (along(elbow, wrist, 0.68), 2.75 * arm_scale, 2.55 * arm_scale),
            (along(elbow, wrist, 0.88), 2.5 * arm_scale, 2.35 * arm_scale),
            (wrist, 2.25 * arm_scale, 2.15 * arm_scale),
        ]
        arm_vertex_start = len(builder.vertices)
        builder.path_loft(arm_sections, MAT_SKIN, sides=10, power=2.65,
                          cap_start=True, cap_end=False)
        wrist_ring_start = arm_vertex_start + (len(arm_sections) - 1) * 10
        forearm_wrist_rings.append(
            np.asarray(builder.vertices[wrist_ring_start:wrist_ring_start + 10],
                       dtype=np.float64).copy()
        )

        # The sleeve's first ring is closed and buried under the deltoid bridge;
        # the lower cuff remains open over the exposed forearm.
        cuff_center = along(shoulder, elbow, 0.57)
        sleeve_sections = [
            (shoulder + np.array([0.0, -0.10, 0.0]), 4.85, 4.45),
            (along(shoulder, elbow, 0.10), 4.85, 4.45),
            (along(shoulder, elbow, 0.26), 4.65, 4.2),
            (along(shoulder, elbow, 0.42), 4.35, 4.0),
            (along(shoulder, elbow, 0.50), 4.15, 3.8),
            (cuff_center, 3.95, 3.65),
            (along(shoulder, elbow, 0.60), 4.25, 3.95),
            (along(shoulder, elbow, 0.63), 3.8, 3.55),
        ]
        builder.path_loft(sleeve_sections, MAT_SHIRT, sides=10, power=2.8,
                          cap_start=True, cap_end=False)

    # Trousers have separate thigh, knee, calf and ankle sections.
    for side in (1.0, -1.0):
        joints = cs.limb_joints(p, side)
        hip, knee, ankle = joints["hip"].copy(), joints["knee"].copy(), joints["ankle"].copy()
        hip[1] = -66.5
        ankle[1] = -130.5
        leg_sections = [
            (hip + np.array([0.0, 0.8, 0.0]), 6.8 * leg_scale + fat, 6.8 * leg_scale + 0.3 * fat),
            (along(hip, knee, 0.12), 6.7 * leg_scale + fat, 6.6 * leg_scale),
            (along(hip, knee, 0.28), 6.25 * leg_scale + fat, 6.2 * leg_scale),
            (along(hip, knee, 0.46), 5.8 * leg_scale + fat, 5.85 * leg_scale),
            (along(hip, knee, 0.72), 5.45 * leg_scale + fat, 5.5 * leg_scale),
            (knee + np.array([0.0, 1.4, 0.0]), 5.35 * leg_scale, 5.25 * leg_scale),
            (knee, 5.15 * leg_scale, 5.15 * leg_scale),
            (along(knee, ankle, 0.16), 5.2 * leg_scale, 5.15 * leg_scale),
            (along(knee, ankle, 0.34), 5.65 * leg_scale, 5.55 * leg_scale),
            (along(knee, ankle, 0.48), 5.25 * leg_scale, 5.1 * leg_scale),
            (along(knee, ankle, 0.65), 4.85 * leg_scale, 4.75 * leg_scale),
            (along(knee, ankle, 0.82), 4.45 * leg_scale, 4.4 * leg_scale),
            (ankle, 4.15 * leg_scale, 4.1 * leg_scale),
        ]
        builder.path_loft(leg_sections, MAT_PANTS, sides=12, power=2.8)

        # A low-poly sneaker uses a wide toe box and layered sole sections.
        shoe_x = float(ankle[0])
        shoe_z = 6.0
        floor = float(p["floor"])
        shoe_sections = [
            (-127.4, shoe_x, shoe_z - 0.2, 3.65, 5.7),
            (-129.0, shoe_x, shoe_z, 4.0, 8.4),
            (-132.0, shoe_x, shoe_z + 0.5, 4.45, 10.6),
            (-134.8, shoe_x, shoe_z + 0.4, 4.85, 11.9),
            (-136.0, shoe_x, shoe_z + 0.2, 5.15, 12.6),
            (floor + 1.2, shoe_x, shoe_z, 5.35, 13.0),
            (floor + 0.4, shoe_x, shoe_z, 5.5, 13.0),
            (floor, shoe_x, shoe_z, 5.2, 12.7),
        ]
        builder.vertical_loft(shoe_sections, MAT_SHOES, sides=12, power=3.4)

    result = builder.finish(p)
    result["parts"] = {
        "shoulder_bridge": [
            np.arange(start, end, dtype=np.int64)
            for start, end in shoulder_bridge_ranges
        ],
        "forearm_wrist_rings": forearm_wrist_rings,
    }
    return result


def connected_cleanup(V, F, Fmat, min_area=0.15):
    """Remove only tiny isolated mesh islands; preserve meaningful body parts."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    Fmat = np.asarray(Fmat, dtype=np.int32)
    if len(F) == 0:
        return V.astype(np.float32), F, Fmat
    parent = np.arange(len(V), dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in F:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra
    roots = np.asarray([find(int(face[0])) for face in F], dtype=np.int64)
    tri = V[F]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    unique_roots, inverse = np.unique(roots, return_inverse=True)
    component_areas = np.bincount(inverse, weights=areas, minlength=len(unique_roots))
    keep_components = component_areas >= float(min_area)
    if not np.any(keep_components):
        keep_components[np.argmax(component_areas)] = True
    keep = np.isin(roots, unique_roots[keep_components])
    F2, Fm2 = F[keep], Fmat[keep]
    used = np.unique(F2)
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used].astype(np.float32), remap[F2], Fm2


if __name__ == "__main__":
    body = build_body()
    counts = np.bincount(body["Fmat"], minlength=4)
    print("body loft:", len(body["V"]), "vertices,", len(body["F"]), "triangles")
    print("materials:", dict(zip(MAT_NAMES, counts.tolist())))
    print("bounds:", body["V"].min(0), body["V"].max(0))
