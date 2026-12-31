# -*- coding: utf-8 -*-
"""Smoke tests for the procedural low-poly body surface."""
import unittest
import numpy as np

import gen_body2 as gb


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
        # Finger/thumb silhouettes extend beyond the forearm and shoulder width.
        self.assertGreater(float(v[:, 0].max()), 24.0)
        self.assertLess(float(v[:, 0].min()), -24.0)
        self.assertTrue(set(np.unique(self.body["Fmat"]).tolist()).issuperset({
            gb.MAT_SKIN, gb.MAT_SHIRT, gb.MAT_PANTS, gb.MAT_SHOES
        }))


if __name__ == "__main__":
    unittest.main(verbosity=2)
