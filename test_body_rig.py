# -*- coding: utf-8 -*-
"""Regression tests for anatomical skinning and the shared humanoid specification."""
import unittest
import numpy as np

import body_rig as br
import character_spec as cs


class BodyRigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = br.bone_specs()
        cls.names = [name for name, _, _ in cls.specs]
        cls.slot_by_name = {name: 5 + i for i, name in enumerate(cls.names)}

    def _weight(self, joints, weights, name):
        slot = self.slot_by_name[name]
        return np.sum(weights * (joints == slot), axis=1)

    def test_bones_are_parent_ordered_and_cover_humanoid(self):
        names = self.names
        self.assertEqual(len(names), len(set(names)))
        seen = set()
        for name, parent, position in self.specs:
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

        positions = {name: np.asarray(pos) for name, _, pos in self.specs}
        np.testing.assert_allclose(positions["LeftUpperArm"], [16.2, -19.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(positions["LeftLowerArm"], [20.6, -45.5, 1.0], atol=1e-6)
        np.testing.assert_allclose(positions["LeftHand"], [23.2, -67.0, 2.6], atol=1e-6)

    def test_shared_hand_spec_orders_index_beside_thumb(self):
        left = cs.hand_layout(cs.limb_joints(side=1.0)["wrist"], 1.0, cs.limb_joints(side=1.0)["elbow"])
        right = cs.hand_layout(cs.limb_joints(side=-1.0)["wrist"], -1.0, cs.limb_joints(side=-1.0)["elbow"])
        left_digits = {d["name"]: d for d in left["fingers"]}
        right_digits = {d["name"]: d for d in right["fingers"]}

        self.assertGreater(left_digits["Index"]["base"][0], left_digits["Pinky"]["base"][0])
        self.assertLess(right_digits["Index"]["base"][0], right_digits["Pinky"]["base"][0])
        self.assertGreater((left["thumb"]["base"][0] - left["palm"][0]), 0.0)
        self.assertGreater((left_digits["Index"]["base"][0] - left["palm"][0]), 0.0)
        self.assertLess((left["thumb"]["tip"][0] - left["thumb"]["base"][0]), 0.0)
        self.assertGreater(left["thumb"]["tip"][2], left["thumb"]["base"][2])

        positions = {name: np.asarray(pos) for name, _, pos in self.specs}
        np.testing.assert_allclose(positions["LeftIndexProximal"], left_digits["Index"]["base"], atol=1e-6)
        np.testing.assert_allclose(positions["LeftThumbDistal"], left["thumb"]["tip"], atol=1e-6)

    def test_arm_vertices_have_no_hip_or_leg_weights(self):
        wrist = cs.limb_joints(side=1.0)["wrist"]
        hand = cs.hand_layout(wrist, 1.0, cs.limb_joints(side=1.0)["elbow"])
        points = np.vstack([
            hand["palm"],
            hand["fingers"][0]["tip"],
            hand["fingers"][1]["tip"],
            hand["thumb"]["tip"],
            np.array([18.5, -52.0, 1.2]),
        ])
        joints, weights = br.skin_weights(points)
        forbidden = ["Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes",
                     "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes"]
        for name in forbidden:
            self.assertTrue(np.all(self._weight(joints, weights, name) <= 0.005), name)

    def test_opposite_side_weights_are_zero(self):
        points = np.array([
            [12.0, -24.0, 2.0], [17.0, -42.0, 1.0], [20.0, -74.0, 2.0],
            [-12.0, -24.0, 2.0], [-17.0, -42.0, 1.0], [-20.0, -74.0, 2.0],
        ], dtype=np.float64)
        joints, weights = br.skin_weights(points)
        for i in range(3):
            right_total = sum(self._weight(joints[i:i+1], weights[i:i+1], n)[0]
                              for n in self.names if n.startswith("Right"))
            left_total = sum(self._weight(joints[i+3:i+4], weights[i+3:i+4], n)[0]
                             for n in self.names if n.startswith("Left"))
            self.assertLessEqual(right_total, 0.005)
            self.assertLessEqual(left_total, 0.005)

    def test_finger_tips_do_not_influence_neighbouring_digits(self):
        all_points = []
        expected_names = []
        for side, label in ((1.0, "Left"), (-1.0, "Right")):
            wrist = cs.limb_joints(side=side)["wrist"]
            hand = cs.hand_layout(wrist, side, cs.limb_joints(side=side)["elbow"])
            for digit in hand["fingers"]:
                all_points.append(digit["tip"])
                expected_names.append(label + digit["name"])
            all_points.append(hand["thumb"]["tip"])
            expected_names.append(label + "Thumb")

        joints, weights = br.skin_weights(np.asarray(all_points))
        digit_roots = ("Index", "Middle", "Ring", "Pinky", "Thumb")
        for row, expected in enumerate(expected_names):
            for other in digit_roots:
                if expected.endswith(other):
                    continue
                other_names = [n for n in self.names
                               if n.startswith(expected[:4]) and other in n]
                foreign = sum(self._weight(joints[row:row+1], weights[row:row+1], n)[0]
                              for n in other_names)
                self.assertLess(foreign, 0.02, (expected, other, foreign))

    def test_pose_smoke_hand_ignores_leg_and_left_chest_ignores_right_shoulder(self):
        left_wrist = cs.limb_joints(side=1.0)["wrist"]
        left_hand = cs.hand_layout(left_wrist, 1.0, cs.limb_joints(side=1.0)["elbow"])
        hand_points = np.vstack([left_hand["palm"], left_hand["fingers"][0]["tip"],
                                 left_hand["fingers"][1]["tip"], left_hand["thumb"]["tip"]])
        joints, weights = br.skin_weights(hand_points)

        positions = {name: np.asarray(pos) for name, _, pos in self.specs}
        matrices = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 5 + len(self.specs), axis=0)
        leg_slot = self.slot_by_name["LeftUpperLeg"]
        pivot = positions["LeftUpperLeg"]
        angle = np.radians(30.0)
        rot = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                        [np.sin(angle), np.cos(angle), 0.0],
                        [0.0, 0.0, 1.0]])
        m = np.eye(4)
        m[:3, :3] = rot
        m[:3, 3] = pivot - rot @ pivot
        matrices[leg_slot] = m
        moved = br.skin_vertices(hand_points, joints, weights, matrices)
        self.assertLess(float(np.max(np.linalg.norm(moved - hand_points, axis=1))), 0.05)  # 0.5 mm

        chest_points = np.array([[6.0, -24.0, 0.0], [10.0, -28.0, 3.0],
                                 [12.0, -27.0, -3.0]], dtype=np.float64)
        cj, cw = br.skin_weights(chest_points)
        matrices[:] = np.eye(4)
        shoulder_slot = self.slot_by_name["RightShoulder"]
        pivot = positions["RightShoulder"]
        m = np.eye(4)
        m[:3, :3] = rot
        m[:3, 3] = pivot - rot @ pivot
        matrices[shoulder_slot] = m
        chest_moved = br.skin_vertices(chest_points, cj, cw, matrices)
        self.assertLess(float(np.max(np.linalg.norm(chest_moved - chest_points, axis=1))), 0.1)  # 1 mm

    def test_skin_weights_are_finite_normalized_and_reject_face_slots(self):
        points = np.array([
            [0.0, -67.0, 0.0], [0.0, -48.0, 0.0], [0.0, -29.0, 0.0],
            [16.2, -19.0, 0.0], [19.2, -45.5, 1.0],
            [21.0, -79.8, 2.9], [22.0, -87.0, 3.2],
            [-8.0, -96.0, 0.6], [0.0, -134.0, 5.2],
        ], dtype=np.float64)
        joints, weights = br.skin_weights(points)
        self.assertEqual(joints.shape, (len(points), 4))
        self.assertEqual(weights.shape, (len(points), 4))
        self.assertTrue(np.all(joints >= 5))
        self.assertTrue(np.all(joints < 5 + len(self.specs)))
        self.assertTrue(np.all(np.isfinite(weights)))
        self.assertTrue(np.all(weights >= 0.0))
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-5)

    def test_body_node_tree_is_parented_from_hips(self):
        nodes = [{"name": "FaceMesh"}, {"name": "Neck", "children": ["Head"]}]
        joint_nodes, positions = br.append_nodes(nodes)
        self.assertEqual(len(joint_nodes), len(self.specs))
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
