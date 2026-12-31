# -*- coding: utf-8 -*-
"""Smoke tests for the procedural body surface, hair and material boundaries."""
import unittest
import numpy as np

import gen_body2 as gb
import avatar_geo as ag
import body_rig as br


class BodyMeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = gb.build_body(step=1.4)

    def test_mesh_is_finite_and_indices_are_valid(self):
        v = self.body["V"]
        f = self.body["F"]
        fm = self.body["Fmat"]
        self.assertEqual(v.ndim, 2)
        self.assertEqual(v.shape[1], 3)
        self.assertEqual(f.ndim, 2)
        self.assertEqual(f.shape[1], 3)
        self.assertEqual(len(fm), len(f))
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertTrue(np.all(f >= 0))
        self.assertTrue(int(f.max()) < len(v))

    def test_body_has_full_hand_extent_and_all_material_regions(self):
        v = self.body["V"]
        self.assertGreater(float(v[:, 0].max()), 24.0)
        self.assertLess(float(v[:, 0].min()), -24.0)
        self.assertTrue(set(np.unique(self.body["Fmat"]).tolist()).issuperset({
            gb.MAT_SKIN, gb.MAT_SHIRT, gb.MAT_PANTS, gb.MAT_SHOES
        }))

    def test_real_mesh_weights_respect_anatomical_regions(self):
        v = self.body["V"].astype(np.float64)
        f = self.body["F"].astype(np.int64)
        joints, weights = br.skin_weights(
            v, self.body["params"], faces=f, smoothing_iterations=12
        )
        self.assertEqual(joints.shape, (len(v), 4))
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-5)

        names = [name for name, _, _ in br.bone_specs(self.body["params"])]
        slot = {name: 5 + i for i, name in enumerate(names)}
        regions = br.classify_body_regions(v, self.body["params"])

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

    def test_material_boundary_split_uses_exact_planes(self):
        v = np.array([
            [0.0, -32.0, 0.0], [1.0, -34.0, 0.0], [0.0, -31.0, 1.0],  # sleeve
            [3.0, -62.0, 0.0], [4.0, -64.0, 0.0], [3.0, -61.0, 1.0],  # hem
            [5.0, -129.0, 0.0], [6.0, -131.0, 0.0], [5.0, -128.0, 1.0],  # shoe
        ], dtype=np.float64)
        f = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int64)
        is_arm = np.array([True, False, False])
        vo, fo, mo = gb._split_material_boundaries(v, f, is_arm, -33.0, -63.0, -129.5)

        self.assertTrue(set(np.unique(mo).tolist()).issuperset({
            gb.MAT_SKIN, gb.MAT_SHIRT, gb.MAT_PANTS, gb.MAT_SHOES
        }))
        edge_materials = {}
        for face, material in zip(fo, mo):
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                key = tuple(sorted((int(a), int(b))))
                edge_materials.setdefault(key, set()).add(int(material))
        planes = (-33.0, -63.0, -129.5)
        crossing = [edge for edge, mats in edge_materials.items() if len(mats) > 1]
        self.assertGreaterEqual(len(crossing), 3)
        for edge in crossing:
            ys = vo[np.asarray(edge), 1]
            self.assertTrue(any(np.allclose(ys, plane, atol=1e-6) for plane in planes), ys)

    def test_hairline_is_continuous_and_hair_is_low_poly(self):
        theta = np.linspace(0.0, 2.0 * np.pi, 257, endpoint=False)
        line = ag.hairline_y(theta)
        self.assertTrue(np.all(np.isfinite(line)))
        self.assertLess(float(np.max(np.abs(np.diff(line)))), 0.5)
        self.assertAlmostEqual(ag.hairline_y(0.0), 6.0, delta=0.05)
        self.assertAlmostEqual(ag.hairline_y(np.pi / 2.0), 0.8, delta=0.1)
        self.assertAlmostEqual(ag.hairline_y(np.pi), -6.0, delta=0.1)

        hair_v, hair_f = ag.build_hair()
        self.assertTrue(np.all(np.isfinite(hair_v)))
        self.assertTrue(np.all(hair_f >= 0))
        self.assertLess(int(hair_f.max()), len(hair_v))
        self.assertGreaterEqual(len(hair_f), 300)
        self.assertLessEqual(len(hair_f), 800)


if __name__ == "__main__":
    unittest.main(verbosity=2)
