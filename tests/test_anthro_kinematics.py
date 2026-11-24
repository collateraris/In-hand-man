"""Независимые численные проверки собственной пространственной кисти."""

import math
import unittest

import numpy as np

from scripts.anthro_hand.config import HandConfig
from scripts.anthro_hand.controller import AnthroHandController
from scripts.anthro_hand.kinematics import AnthroHandKinematics


class AnthroKinematicsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = HandConfig()
        self.hand = AnthroHandKinematics(self.cfg.fingers)
        self.controller = AnthroHandController(self.hand)
        self.center = np.asarray(self.cfg.cube_initial_position)

    def test_open_pose_extends_forefingers_and_abducts_thumb_outside_palm(self):
        tips = self.hand.forward(self.hand.initial_joints)
        expected = self.hand.base_positions.copy()
        expected[:, 1] += self.hand.link_lengths.sum(axis=1)
        np.testing.assert_allclose(tips[:3], expected[:3], atol=1e-14)
        # Большой палец раскрыт наружу и отведён от плоскости ладони. Это
        # отдельная кинематическая цепь CMC/MCP/IP, а не четвёртый прямой палец.
        thumb = self.hand.thumb_index
        self.assertGreater(tips[thumb, 0], self.hand.base_positions[thumb, 0])
        self.assertGreater(tips[thumb, 2], self.hand.base_positions[thumb, 2])
        self.assertGreater(abs(self.hand.base_rotations[thumb, 0, 2]), 0.7)

    def test_analytic_grasp_ik_reaches_all_four_contact_targets(self):
        targets, _, _ = self.controller._contact_geometry(self.center, 0.0)
        solution = self.hand.solve(targets)
        self.assertTrue(solution.reachable.all())
        np.testing.assert_allclose(self.hand.forward(solution.joint_positions), targets, atol=1e-12)
        np.testing.assert_allclose(
            solution.joint_positions[:, 1:].sum(axis=1), (1.6, 1.6, 1.6, 1.4)
        )

    def test_thumb_opposition_turns_the_pad_toward_forefinger_pads(self):
        # Сфера не имеет ориентации и могла бы скрыть захват тыльной стороной.
        # Проверяем физическую сторону зелёной подушечки, локальную +Z.
        for degrees in np.linspace(-10.0, 10.0, 81):
            yaw = math.radians(degrees)
            targets, _, outward = self.controller._contact_geometry(self.center, yaw)
            solution = self.hand.solve(targets)
            self.assertTrue(solution.reachable.all(), degrees)
            inward = -outward
            alignment = np.einsum("ni,ni->n", self.hand.pad_normals(solution.joint_positions), inward)
            self.assertGreater(float(alignment.min()), 0.9, (degrees, alignment))

    def test_spatial_jacobian_matches_finite_difference_for_all_16_joints(self):
        joints = self.controller.grasp_joint_positions(self.center, 0.0)
        analytical = self.hand.jacobian(joints)
        epsilon = 1e-7
        for joint in range(4):
            positive, negative = joints.copy(), joints.copy()
            positive[:, joint] += epsilon
            negative[:, joint] -= epsilon
            numerical = (self.hand.forward(positive) - self.hand.forward(negative)) / (2 * epsilon)
            np.testing.assert_allclose(analytical[:, :, joint], numerical, atol=1e-9)

    def test_surface_contact_jacobian_includes_rotation_of_the_pad(self):
        joints = self.controller.grasp_joint_positions(self.center, 0.0)
        _, _, normals = self.controller._contact_geometry(self.center, 0.0)
        offsets = -self.cfg.tip_radius * normals
        local_offsets = np.einsum("nji,nj->ni", self.hand.distal_rotations(joints), offsets)
        analytical = self.hand.jacobian(joints, offsets)

        def material_point(q):
            return self.hand.forward(q) + np.einsum(
                "nij,nj->ni", self.hand.distal_rotations(q), local_offsets
            )

        for joint in range(4):
            positive, negative = joints.copy(), joints.copy()
            positive[:, joint] += 1e-7
            negative[:, joint] -= 1e-7
            numerical = (material_point(positive) - material_point(negative)) / 2e-7
            np.testing.assert_allclose(analytical[:, :, joint], numerical, atol=1e-9)

    def test_thumb_preshape_does_not_sweep_its_tip_through_the_cube(self):
        self.assertTrue(self.controller._fold_reachable)
        expanded_half = self.cfg.cube_size / 2 + self.cfg.tip_radius - 1e-6
        for _ in range(260):
            output = self.controller.update(0.01, self.center, 0.0, 0.0, self.hand.initial_joints)
            if output.phase in ("grasp", "hold", "rotate"):
                break
            thumb_tip = self.hand.forward(output.joint_targets)[-1]
            inside_expanded_cube = np.all(np.abs(thumb_tip - self.center) < expanded_half)
            self.assertFalse(inside_expanded_cube, (output.phase, thumb_tip))

    def test_force_commands_balance_grip_and_create_requested_small_yaw_torque(self):
        joints = self.controller.grasp_joint_positions(self.center, 0.0)
        output = self.controller.update(10.0, self.center, 0.0, math.radians(10), joints)
        np.testing.assert_allclose(output.fingertip_forces.sum(axis=0), 0.0, atol=1e-14)
        np.testing.assert_allclose(output.object_wrench, (0, 0, 0.002), atol=1e-14)
        self.assertTrue((output.fingertip_forces[:3, 1] < 0).all())
        self.assertGreater(output.fingertip_forces[-1, 1], 0)

    def test_zero_force_mode_does_not_follow_a_slipping_cube(self):
        controller = AnthroHandController(
            self.hand, grip_force=0, yaw_stiffness=0, yaw_damping=0, center_stiffness=0
        )
        joints = controller.grasp_joint_positions(self.center, 0.0)
        output = controller.update(10.0, self.center + (0.001, 0, 0), 0.01, 0.0, joints)
        np.testing.assert_allclose(output.joint_targets, joints, atol=1e-14)

    def test_posture_spring_restores_shape_independently_of_cube_motion(self):
        controller = AnthroHandController(
            self.hand, grip_force=0, yaw_stiffness=0, yaw_damping=0, center_stiffness=0
        )
        measured = controller.grasp_joint_positions(self.center, 0.0)
        measured[1, 1] += 0.2
        first = controller.update(10.0, self.center, 0.0, 0.0, measured)
        second = controller.update(0.02, self.center + (0, 0, 0.01), 0.03, 0.0, measured)
        self.assertLess(first.joint_targets[1, 1], measured[1, 1])
        self.assertAlmostEqual(first.posture_torques[1, 1], -0.03)
        np.testing.assert_allclose(first.joint_targets, second.joint_targets, atol=1e-14)

    def test_commanded_goal_moves_posture_reference_but_cube_slip_does_not(self):
        first, second = AnthroHandController(self.hand), AnthroHandController(self.hand)
        joints = first.grasp_joint_positions(self.center, 0.0)
        for controller in (first, second):
            controller.update(4.0, self.center, 0.0, 0.0, joints)
        output = first.update(0.1, self.center + (0.002, 0.001, 0.003), 0.02, 0.0, joints)
        self.assertAlmostEqual(output.planned_yaw, 0.0)
        np.testing.assert_allclose(first._posture_reference, second._posture_reference, atol=1e-14)
        output = first.update(
            0.1, self.center + (0.002, 0.001, 0.003), 0.02, math.radians(5), joints
        )
        second.update(0.1, self.center, 0.0, math.radians(5), joints)
        self.assertTrue(output.reference_reachable)
        self.assertAlmostEqual(math.degrees(output.planned_yaw), 0.2)
        np.testing.assert_allclose(first._posture_reference, second._posture_reference, atol=1e-14)
        self.assertGreater(float(np.max(np.abs(first._posture_reference - first._grasp))), 1e-4)

    def test_unreachable_planned_reference_keeps_last_safe_pose(self):
        controller = AnthroHandController(self.hand)
        joints = controller.grasp_joint_positions(self.center, 0.0)
        controller.update(4.0, self.center, 0.0, 0.0, joints)
        initial_reference = controller._posture_reference.copy()
        # Уменьшаем разрешённое отведение, сохраняя начальную позу допустимой.
        # Запрошенный поворот требует пройти за новый механический упор.
        self.hand.joint_limits[0, 0, 1] = -0.12
        output = controller.update(1.0, self.center, 0.0, math.radians(10), joints)
        self.assertFalse(output.reference_reachable)
        self.assertAlmostEqual(controller.planned_yaw, 0.0)
        np.testing.assert_allclose(controller._posture_reference, initial_reference, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
