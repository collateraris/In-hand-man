"""Численные проверки геометрии без запуска тяжёлого симулятора."""

import math
import unittest

import numpy as np

from scripts.learning_hand.controller import InHandController
from scripts.learning_hand.kinematics import PlanarHandKinematics, wrap_angle


class LearningKinematicsTests(unittest.TestCase):
    def setUp(self):
        self.hand = PlanarHandKinematics()

    def test_fk_ik_round_trip_inside_selected_elbow_branch(self):
        # Три разных изгиба, а не одна специально удобная поза.
        joints = np.array(((-0.8, 1.6), (-0.6, 1.9), (-0.4, 1.4)))
        solved = self.hand.solve(self.hand.forward(joints))
        self.assertTrue(solved.reachable.all())
        np.testing.assert_allclose(solved.joint_positions, joints, atol=1e-12)

    def test_jacobian_matches_independent_finite_difference(self):
        joints = np.array(((-0.8, 1.6), (-0.6, 1.9), (-0.4, 1.4)))
        analytical = self.hand.jacobian(joints)
        epsilon = 1e-7
        for joint in range(2):
            positive, negative = joints.copy(), joints.copy()
            positive[:, joint] += epsilon
            negative[:, joint] -= epsilon
            numerical = (self.hand.forward(positive) - self.hand.forward(negative)) / (2 * epsilon)
            np.testing.assert_allclose(analytical[:, :, joint], numerical, atol=1e-9)

    def test_unreachable_target_is_reported_without_invalid_joint_angles(self):
        solution = self.hand.solve(np.full((3, 2), 10.0))
        self.assertFalse(solution.reachable.any())
        self.assertTrue(np.isfinite(solution.joint_positions).all())
        self.assertTrue((solution.joint_positions >= self.hand.joint_limits[:, 0]).all())
        self.assertTrue((solution.joint_positions <= self.hand.joint_limits[:, 1]).all())
        self.assertGreater(
            float(np.linalg.norm(solution.solved_targets - solution.requested_targets)), 1.0
        )

    def test_controller_exposes_approach_grasp_rotate_and_hold(self):
        controller = InHandController(self.hand)
        cube_xy = np.zeros(2)
        target = math.radians(45)
        self.assertEqual(controller.update(0.4, cube_xy, 0.0, target).phase, "approach")
        self.assertEqual(controller.update(0.6, cube_xy, 0.0, target).phase, "grasp")
        output = controller.update(0.5, cube_xy, 0.0, target)
        self.assertEqual(output.phase, "rotate")
        self.assertTrue(output.reachable.all())
        self.assertEqual(output.joint_targets.shape, (3, 2))
        self.assertLessEqual(abs(output.lead_angle), controller.max_lead)
        self.assertEqual(controller.update(0.02, cube_xy, target, target).phase, "hold")
        np.testing.assert_array_equal(cube_xy, np.zeros(2))

    def test_workspace_limit_and_wrapped_yaw_are_distinct(self):
        controller = InHandController(self.hand)
        output = controller.update(2.0, np.zeros(2), 0.0, math.radians(120.0))
        self.assertTrue(output.goal_limited)
        self.assertAlmostEqual(output.goal_yaw, math.radians(60.0))
        controller.reset(cube_yaw=math.pi - 0.01)
        output = controller.update(2.0, np.zeros(2), math.pi - 0.01, -math.pi + 0.01)
        self.assertFalse(output.goal_limited)
        self.assertAlmostEqual(output.error, 0.02)
        self.assertAlmostEqual(wrap_angle(2 * math.pi + 0.1), 0.1)

    def test_second_link_centerlines_stay_outside_cube_across_rotation_range(self):
        # Проверка не заменяет contact solver: у реальных звеньев есть толщина.
        # Но она ловит грубую ошибку, когда ИК тянет центр фаланги сквозь куб.
        controller = InHandController(self.hand)
        controller.elapsed = 2.0
        interpolation = np.linspace(0.0, 1.0, 101)[:, None]
        for angle in np.linspace(-math.pi / 3, math.pi / 3, 17):
            output = controller.update(10.0, np.zeros(2), angle, angle)
            joints = output.joint_targets
            headings = self.hand.base_headings + joints[:, 0]
            elbows = self.hand.base_positions + self.hand.link_lengths[0] * np.column_stack(
                (np.cos(headings), np.sin(headings))
            )
            tips = self.hand.forward(joints)
            world_to_cube = np.array(
                ((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle)))
            )
            for finger in range(3):
                centerline = elbows[finger] + interpolation * (tips[finger] - elbows[finger])
                local_points = centerline @ world_to_cube
                inside = np.max(np.abs(local_points), axis=1) < controller.cube_size / 2 - 1e-8
                self.assertFalse(inside.any(), (finger, math.degrees(angle)))


if __name__ == "__main__":
    unittest.main()
