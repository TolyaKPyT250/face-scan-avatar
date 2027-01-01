# -*- coding: utf-8 -*-
"""Regression tests for the faceted PS2 body, dedicated hands and hair geometry."""
import unittest
import numpy as np

import avatar_geo as ag
import body_mesh as bm
import body_rig as br
import character_spec as cs
import gen_body2 as legacy_body
import hand_geo as hg


class BodyMeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = bm.build_body()
        cls.hands = hg.build_hands()
        offset = len(cls.body["V"])
        cls.full_v = np.vstack([cls.body["V"], cls.hands["V"]]).astype(np.float64)
        cls.full_f = np.vstack([cls.body["F"], cls.hands["F"] + offset]).astype(np.int64)
        cls.full_m = np.concatenate([cls.body["Fmat"], cls.hands["Fmat"]])

    def test_loft_mesh_is_finite_faceted_and_within_ps2_budget(self):
        v, f, fm = self.body["V"], self.body["F"], self.body["Fmat"]
        self.assertEqual(v.ndim, 2)
        self.assertEqual(v.shape[1], 3)
        self.assertEqual(f.shape[1], 3)
        self.assertEqual(len(fm), len(f))
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertTrue(np.all(f >= 0))
        self.assertLess(int(f.max()), len(v))
        self.assertGreater(len(f), 1500)
        self.assertLess(len(f), 7000)
        self.assertTrue(set(np.unique(fm).tolist()).issuperset({
            bm.MAT_SKIN, bm.MAT_SHIRT, bm.MAT_PANTS, bm.MAT_SHOES
        }))

    def test_hands_are_dedicated_low_poly_meshes_with_five_digits(self):
        for side in (1.0, -1.0):
            hand = hg.build_hand(side)
            self.assertGreaterEqual(len(hand["F"]), 400)
            self.assertLessEqual(len(hand["F"]), 900)
            self.assertTrue(np.all(np.isfinite(hand["V"])))
            self.assertTrue(np.all(hand["F"] >= 0))
            self.assertLess(int(hand["F"].max()), len(hand["V"]))
            spec = cs.hand_layout(cs.limb_joints(side=side)["wrist"], side, cs.limb_joints(side=side)["elbow"])
            self.assertEqual(len(spec["fingers"]), 4)
            self.assertIn("thumb", spec)
        self.assertGreater(len(self.hands["F"]), 800)
        self.assertLess(len(self.hands["F"]), 1800)

    def test_a_pose_and_joint_sections_define_limb_silhouette(self):
        specs = {name: np.asarray(pos) for name, _, pos in br.bone_specs()}
        left_shoulder = specs["LeftUpperArm"]
        left_elbow = specs["LeftLowerArm"]
        left_wrist = specs["LeftHand"]
        upper_angle = np.degrees(np.arctan2(
            left_elbow[0] - left_shoulder[0], left_shoulder[1] - left_elbow[1]
        ))
        self.assertGreater(upper_angle, 7.0)
        self.assertLess(upper_angle, 12.0)
        self.assertGreater(left_wrist[0], left_elbow[0])

    def test_real_loft_mesh_weights_respect_anatomical_regions(self):
        joints, weights = br.skin_weights(
            self.full_v, self.body["params"], faces=self.full_f, smoothing_iterations=12
        )
        self.assertEqual(joints.shape, (len(self.full_v), 4))
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-5)
        names = [name for name, _, _ in br.bone_specs(self.body["params"])]
        slot = {name: 5 + i for i, name in enumerate(names)}
        regions = br.classify_body_regions(self.full_v, self.body["params"])

        arm_rows = np.where(regions["arm"])[0]
        self.assertGreater(len(arm_rows), 0)
        forbidden = ["Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes",
                     "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes"]
        for name in forbidden:
            amount = np.sum(weights[arm_rows] * (joints[arm_rows] == slot[name]), axis=1)
            self.assertLessEqual(float(amount.max()), 0.005, name)

        finger_rows = np.where(regions["finger"])[0]
        self.assertGreater(len(finger_rows), 0)
        for row in finger_rows:
            digit = str(regions["digit"][row])
            side = "Right" if digit.startswith("Right") else "Left"
            own = digit[len(side):]
            for other in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
                if other == own:
                    continue
                names_for_digit = [n for n in names
                                   if n.startswith(side) and n[len(side):].startswith(other)]
                foreign = sum(float(np.sum(weights[row] * (joints[row] == slot[n])))
                              for n in names_for_digit)
                self.assertLess(foreign, 0.02, (digit, other, foreign))

    def test_material_boundary_split_legacy_helper_remains_exact(self):
        v = np.array([
            [0.0, -32.0, 0.0], [1.0, -34.0, 0.0], [0.0, -31.0, 1.0],
            [3.0, -62.0, 0.0], [4.0, -64.0, 0.0], [3.0, -61.0, 1.0],
            [5.0, -129.0, 0.0], [6.0, -131.0, 0.0], [5.0, -128.0, 1.0],
        ], dtype=np.float64)
        f = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int64)
        vo, fo, mo = legacy_body._split_material_boundaries(
            v, f, np.array([True, False, False]), -33.0, -63.0, -129.5
        )
        self.assertTrue(set(np.unique(mo).tolist()).issuperset({
            legacy_body.MAT_SKIN, legacy_body.MAT_SHIRT,
            legacy_body.MAT_PANTS, legacy_body.MAT_SHOES
        }))
        edge_materials = {}
        for face, material in zip(fo, mo):
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                key = tuple(sorted((int(a), int(b))))
                edge_materials.setdefault(key, set()).add(int(material))
        crossing = [edge for edge, mats in edge_materials.items() if len(mats) > 1]
        self.assertGreaterEqual(len(crossing), 3)
        for edge in crossing:
            ys = vo[np.asarray(edge), 1]
            self.assertTrue(any(np.allclose(ys, plane, atol=1e-6)
                                for plane in (-33.0, -63.0, -129.5)), ys)

    def test_hand_proportions_and_forearm_wrist_ring_are_continuous(self):
        for index, side in enumerate((1.0, -1.0)):
            joints = cs.limb_joints(self.body["params"], side)
            hand = hg.build_hand(side, self.body["params"])
            spec = cs.hand_layout(joints["wrist"], side, joints["elbow"])
            delta = hand["V"].astype(np.float64) - joints["wrist"][None, :]
            axial = delta @ spec["axis"]
            lateral = delta @ spec["lateral"]

            self.assertGreaterEqual(float(axial.min()), -0.03)
            self.assertLessEqual(float(axial.max()), 16.5)
            self.assertLessEqual(float(np.ptp(lateral)), 5.8)
            self.assertGreaterEqual(float(np.linalg.norm(spec["thumb"]["tip"] - spec["thumb"]["base"])), 5.3)
            self.assertLessEqual(float(np.linalg.norm(spec["thumb"]["tip"] - spec["thumb"]["base"])), 6.0)

            # The hand's first 10 vertices use the same path frame and radii as
            # the open last ring of the forearm. No lateral offset or wrist step.
            forearm_ring = self.body["parts"]["forearm_wrist_rings"][index]
            np.testing.assert_allclose(hand["wrist_ring"], forearm_ring, atol=1e-5, rtol=0.0)

    def test_shoulder_bridge_has_chest_to_upperarm_weight_transition(self):
        joints, weights = br.skin_weights(
            self.body["V"], self.body["params"],
            faces=self.body["F"], smoothing_iterations=12
        )
        names = [name for name, _, _ in br.bone_specs(self.body["params"])]
        slot = {name: 5 + i for i, name in enumerate(names)}

        def total(rows, bone_names):
            result = np.zeros(len(rows), dtype=np.float64)
            for name in bone_names:
                result += np.sum(weights[rows] * (joints[rows] == slot[name]), axis=1)
            return result

        for side, bridge in zip(("Left", "Right"), self.body["parts"]["shoulder_bridge"]):
            inner = bridge[:10]
            outer = bridge[30:40]
            self.assertGreater(float(total(inner, ["Chest", side + "Shoulder"]).mean()), 0.20)
            self.assertGreater(float(total(outer, [side + "UpperArm"]).mean()), 0.02)
            self.assertTrue(np.all(np.isfinite(self.body["V"][bridge])))

    def test_collar_encloses_the_neck_with_a_real_overlap_margin(self):
        collar = np.asarray([
            [-11.2, -0.55, 5.95, 5.35],
            [-11.8, -0.55, 6.15, 5.55],
            [-12.7, -0.55, 6.15, 5.55],
            [-13.7, -0.55, 6.05, 5.45],
        ], dtype=np.float64)
        neck = np.asarray([
            [-3.0, -1.3, 5.00, 4.70],
            [-6.5, -1.2, 4.95, 4.60],
            [-10.0, -0.9, 5.05, 4.65],
            [-13.0, -0.4, 5.50, 5.00],
        ], dtype=np.float64)
        for y in np.linspace(-13.0, -11.2, 10):
            # Columns are y, centre-z, radius-x, radius-z.
            crx = np.interp(y, collar[::-1, 0], collar[::-1, 2])
            crz = np.interp(y, collar[::-1, 0], collar[::-1, 3])
            ccz = np.interp(y, collar[::-1, 0], collar[::-1, 1])
            nrx = np.interp(y, neck[::-1, 0], neck[::-1, 2])
            nrz = np.interp(y, neck[::-1, 0], neck[::-1, 3])
            ncz = np.interp(y, neck[::-1, 0], neck[::-1, 1])
            self.assertGreaterEqual(float(crx - nrx), 0.35)
            self.assertGreaterEqual(float(crz - nrz - abs(ccz - ncz)), 0.30)

    def test_low_poly_ears_are_mirrored_and_have_recessed_conchae(self):
        head_v, head_f = ag.ellipsoid(
            0.0, -0.6, 0.6, 7.8, 8.3, 8.2, n_az=40, n_lat=18
        )
        front_mask = head_v[head_f][:, :, 2].mean(axis=1) >= 0.6
        front_f = head_f[front_mask]
        loops = ag.boundary_loops(front_f)
        self.assertTrue(loops)
        rim = max(loops, key=len)

        ears_v, ears_f, ears_m = ag.build_ears(head_v, rim, sides=10)
        self.assertTrue(np.all(np.isfinite(ears_v)))
        self.assertTrue(np.all(ears_f >= 0))
        self.assertLess(int(ears_f.max()), len(ears_v))
        self.assertEqual(len(ears_m), len(ears_f))
        self.assertEqual(set(np.unique(ears_m).tolist()), {3, 10})

        ear_skin = ears_f[ears_m == 3]
        skin_centres_x = ears_v[ear_skin].mean(axis=1)[:, 0]
        self.assertEqual(int(np.count_nonzero(skin_centres_x > 0.0)), 130)
        self.assertEqual(int(np.count_nonzero(skin_centres_x < 0.0)), 130)

        used = np.unique(ears_f.reshape(-1))
        self.assertEqual(len(used), len(ears_v), "ear mesh contains unused vertices")
        positive = ears_v[ears_v[:, 0] > 0.0]
        negative = ears_v[ears_v[:, 0] < 0.0]
        self.assertLessEqual(abs(float(positive[:, 0].min() + negative[:, 0].max())), 0.02)
        self.assertLessEqual(abs(float(positive[:, 0].max() + negative[:, 0].min())), 0.02)
        np.testing.assert_allclose(
            [positive[:, 1].min(), positive[:, 1].max(), positive[:, 2].min(), positive[:, 2].max()],
            [negative[:, 1].min(), negative[:, 1].max(), negative[:, 2].min(), negative[:, 2].max()],
            atol=0.02, rtol=0.0
        )

        concha = ears_f[ears_m == 10]
        concha_centres_x = ears_v[concha].mean(axis=1)[:, 0]
        concha_positive = ears_v[np.unique(concha[concha_centres_x > 0.0])]
        concha_negative = ears_v[np.unique(concha[concha_centres_x < 0.0])]
        skin_positive = ears_v[ears_v[:, 0] > 0.0, 0]
        skin_negative = ears_v[ears_v[:, 0] < 0.0, 0]
        self.assertLess(float(concha_positive[:, 0].max()), float(skin_positive.max()) - 0.20)
        self.assertGreater(float(concha_negative[:, 0].min()), float(skin_negative.min()) + 0.20)
        self.assertLess(len(ears_f), 600)


    def test_cheek_skin_sampling_and_srgb_linear_conversion(self):
        cheek_color = np.array([165, 124, 106], dtype=np.uint8)
        texture = np.zeros((8, 8, 3), dtype=np.uint8)
        texture[:] = [52, 40, 34]
        texture[2:6, 2:6] = cheek_color
        vertices = []
        uvs = []
        for x in (-6.0, -5.0, -3.0, 3.0, 5.0, 6.0):
            for y in (-4.0, -1.0, 2.0, 3.5):
                vertices.append([x, y, 4.0])
                uvs.append([0.5, 0.5])
        for x in (-1.0, 0.0, 1.0):
            vertices.append([x, 0.0, 4.0])
            uvs.append([0.0, 0.0])

        sampled = ag.sample_cheek_skin_color(
            np.asarray(vertices, dtype=np.float64),
            np.asarray(uvs, dtype=np.float64),
            texture,
        )
        np.testing.assert_allclose(
            sampled, cheek_color.astype(np.float64) / 255.0, atol=1e-8
        )
        linear = ag.srgb_to_linear(np.array([0.647, 0.486, 0.416]))
        np.testing.assert_allclose(linear, [0.376, 0.201, 0.145], atol=0.002)
        self.assertTrue(np.all((linear >= 0.0) & (linear <= 1.0)))

    def test_neck_has_a_closed_base_for_head_only_exports(self):
        rings = [
            (-3.0, -1.3, 5.0, 4.7),
            (-6.5, -1.2, 4.95, 4.6),
            (-10.0, -0.9, 5.05, 4.65),
            (-13.0, -0.4, 5.5, 5.0),
        ]
        sides = 16
        neck_v, neck_f, neck_y = ag.build_neck(rings, sides=sides, cap_bottom=True)
        self.assertEqual(len(neck_v), len(rings) * sides + 1)
        self.assertEqual(len(neck_f), (len(rings) - 1) * sides * 2 + sides)
        self.assertTrue(np.all(np.isfinite(neck_v)))
        self.assertTrue(np.all(np.isfinite(neck_y)))
        cap_center = neck_v[-1]
        np.testing.assert_allclose(cap_center, neck_v[-1 - sides:-1].mean(axis=0), atol=1e-8)

    def test_neck_tapers_and_has_subtle_underjaw_ao(self):
        rings = [
            (-3.0, -1.3, 5.00, 4.70),
            (-6.2, -1.15, 4.92, 4.58),
            (-9.8, -0.85, 4.86, 4.52),
            (-13.0, -0.4, 4.82, 4.48),
        ]
        neck_v, neck_f, _ = ag.build_neck(rings, sides=16, cap_bottom=True)
        colors = ag.neck_ao_colors(neck_v, rings, strength=0.16, center_y=-4.25, sigma=1.05)
        self.assertEqual(colors.shape, (len(neck_v), 4))
        self.assertTrue(np.all(np.isfinite(colors)))
        self.assertTrue(np.all(colors[:, :3] >= 0.78))
        self.assertTrue(np.all(colors[:, :3] <= 1.0))
        self.assertLess(float(neck_v[-17:-1, 0].max()), 4.83)

        ring_slice = neck_v[16:32]
        ring_colors = colors[16:32, 0]
        front_index = int(np.argmax(ring_slice[:, 2]))
        side_index = int(np.argmax(np.abs(ring_slice[:, 0])))
        self.assertLess(float(ring_colors[front_index]), float(ring_colors[side_index]))
        self.assertAlmostEqual(float(colors[-1, 0]), 1.0, delta=1e-6)

    def test_hairline_is_continuous_and_hair_is_low_poly(self):
        theta = np.linspace(0.0, 2.0 * np.pi, 257, endpoint=False)
        line = ag.hairline_y(theta)
        self.assertTrue(np.all(np.isfinite(line)))
        self.assertLess(float(np.max(np.abs(np.diff(line)))), 0.5)
        self.assertAlmostEqual(ag.hairline_y(0.0), 6.0, delta=0.05)
        self.assertAlmostEqual(ag.hairline_y(np.pi / 2.0), 3.25, delta=0.1)
        self.assertAlmostEqual(ag.hairline_y(np.pi), -6.0, delta=0.1)

        head_v, head_f = ag.ellipsoid(
            0.0, -0.6, 0.6, 7.8, 8.3, 8.2, n_az=40, n_lat=18
        )
        head = (head_v, head_f)
        hair_v, hair_f = ag.build_hair(head_front=head)
        self.assertTrue(np.all(np.isfinite(hair_v)))
        self.assertTrue(np.all(hair_f >= 0))
        self.assertLess(int(hair_f.max()), len(hair_v))
        self.assertGreaterEqual(len(hair_f), 300)
        self.assertLessEqual(len(hair_f), 450)

        clearance = ag.hair_surface_clearance(hair_v, head_front=head)
        self.assertTrue(np.all(np.isfinite(clearance)))
        self.assertGreaterEqual(float(clearance.min()), 0.20, (int(np.argmin(clearance)), hair_v[int(np.argmin(clearance))].tolist(), float(clearance.min())))
        sideburns = hair_v[-16:]
        self.assertLess(float(sideburns[:, 1].min()), 1.90)
        self.assertGreater(float(sideburns[:, 0].max()), 0.0)
        self.assertLess(float(sideburns[:, 0].min()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
