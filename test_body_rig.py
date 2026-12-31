# -*- coding: utf-8 -*-
"""Fast structural tests for the procedural humanoid body rig."""
import unittest
import numpy as np

import body_rig as br


class BodyRigTests(unittest.TestCase):
    def test_bones_are_parent_ordered_and_cover_humanoid(self):
        specs = br.bone_specs()
        names = [name for name, _, _ in specs]
        self.assertEqual(len(names), len(set(names)))
        seen = set()
        for name, parent, position in specs:
            self.assertTrue(np.all(np.isfinite(position)), name)
            if parent is not None:
                self.assertIn(parent, seen, (name, parent))
            seen.add(name)

        for name in (
            "Hips", "Spine", "Chest", "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
            "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftThumbProximal",
            "LeftIndexProximal", "RightMiddleDistal",
        ):
            self.assertIn(name, names)

        positions = {name: np.asarray(pos) for name, _, pos in specs}
        np.testing.assert_allclose(positions["LeftUpperArm"], [16.2, -19.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(positions["LeftLowerArm"], [19.2, -45.5, 1.0], atol=1e-6)
        np.testing.assert_allclose(positions["LeftHand"], [21.0, -67.0, 2.6], atol=1e-6)

    def test_skin_weights_are_valid_and_normalized(self):
        points = np.array([
            [0.0, -67.0, 0.0], [0.0, -48.0, 0.0], [0.0, -29.0, 0.0],
            [16.2, -19.0, 0.0], [19.2, -45.5, 1.0],
            [21.0, -79.8, 2.9], [22.0, -87.0, 3.2],
            [-8.0, -96.0, 0.6], [0.0, -134.0, 5.2],
        ], dtype=np.float64)
        joints, weights = br.skin_weights(points)
        self.assertEqual(joints.shape, (len(points), 4))
        self.assertEqual(weights.shape, (len(points), 4))
        self.assertTrue(np.all(joints < 5 + len(br.bone_specs())))
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertTrue(np.all(weights >= 0.0))
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-5)

        # A vertex at a fingertip must retain influence from its distal finger joint.
        specs = br.bone_specs()
        distal_index = next(i for i, (name, _, _) in enumerate(specs)
                            if name == "LeftIndexDistal")
        distal_tip = np.asarray(specs[distal_index][2], dtype=np.float64)[None, :]
        finger_joints, finger_weights = br.skin_weights(distal_tip)
        finger_slot = 5 + distal_index
        self.assertIn(finger_slot, finger_joints[0])
        self.assertGreater(float(finger_weights[0, np.where(finger_joints[0] == finger_slot)[0][0]]), 0.0)

    def test_body_node_tree_is_parented_from_hips(self):
        nodes = [
            {"name": "FaceMesh"},
            {"name": "Neck", "children": ["Head"]},
        ]
        joint_nodes, positions = br.append_nodes(nodes)
        self.assertEqual(len(joint_nodes), len(br.bone_specs()))
        self.assertEqual(positions.shape, (len(joint_nodes), 3))
        self.assertEqual(nodes[joint_nodes[0]]["name"], "Hips")
        self.assertNotIn(joint_nodes[0], nodes[1].get("children", []))
        parent = {}
        for i, node in enumerate(nodes):
            for child in node.get("children", []):
                if isinstance(child, int):
                    parent[child] = i
        for child in joint_nodes[1:]:
            self.assertIn(child, parent)


if __name__ == "__main__":
    unittest.main(verbosity=2)
