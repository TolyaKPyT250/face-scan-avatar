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

    def test_hairline_is_continuous_and_hair_is_low_poly(self):
        theta = np.linspace(0.0, 2.0 * np.pi, 257, endpoint=False)
        line = ag.hairline_y(theta)
        self.assertTrue(np.all(np.isfinite(line)))
        self.assertLess(float(np.max(np.abs(np.diff(line)))), 0.5)
        self.assertAlmostEqual(ag.hairline_y(0.0), 6.0, delta=0.05)
        self.assertAlmostEqual(ag.hairline_y(np.pi / 2.0), 2.2, delta=0.1)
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
        self.assertLessEqual(len(hair_f), 800)

        clearance = ag.hair_surface_clearance(hair_v, head_front=head)
        self.assertTrue(np.all(np.isfinite(clearance)))
        self.assertGreaterEqual(float(clearance.min()), 0.20, (int(np.argmin(clearance)), hair_v[int(np.argmin(clearance))].tolist(), float(clearance.min())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
