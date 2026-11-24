"""Силы и моменты проверяются отдельно от контактного решателя PhysX."""

import math
import unittest

import numpy as np

from scripts.learning_hand.controller import (
    BalancedForceController,
    balanced_grip_forces,
    planar_grasp_matrix,
)
from scripts.learning_hand.kinematics import PlanarHandKinematics


class LearningForceControllerTests(unittest.TestCase):
    def setUp(self):
        self.hand = PlanarHandKinematics()
        self.controller = BalancedForceController(self.hand)

    def test_grasp_matrix_matches_sum_of_forces_and_cross_products(self):
        points = np.array(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)))
        forces = np.array(((0.0, 2.0), (-3.0, 0.0), (0.0, -4.0)))
        np.testing.assert_allclose(planar_grasp_matrix(points) @ forces.reshape(-1), (-3, -2, 9))

    def test_grip_pushes_each_face_without_translating_or_rotating_cube(self):
        points, normals = self.controller._contact_points, self.controller._contact_normals
        forces = balanced_grip_forces(points, normals, 0.25)
        np.testing.assert_allclose(planar_grasp_matrix(points) @ forces.reshape(-1), 0, atol=1e-14)
        np.testing.assert_allclose(-np.sum(forces * normals, axis=1), 0.25, atol=1e-14)
        tangent_forces = forces + 0.25 * normals
        # Для удержания нужны касательные силы ≤ N/2, то есть mu >= 0.5.
        self.assertLessEqual(float(np.max(np.linalg.norm(tangent_forces, axis=1))), 0.125 + 1e-14)

    def test_force_allocation_is_invariant_to_rotation_of_the_scene(self):
        points, normals = self.controller._contact_points, self.controller._contact_normals
        angle = 0.71
        rotation = np.array(
            ((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle)))
        )
        original = balanced_grip_forces(points, normals, 0.3)
        rotated = balanced_grip_forces(points @ rotation.T, normals @ rotation.T, 0.3)
        np.testing.assert_allclose(rotated, original @ rotation.T, atol=1e-14)

    def test_rotation_command_has_requested_torque_and_zero_net_force(self):
        output = self.controller.update(2.0, np.zeros(2), 0.0, math.pi / 4)
        np.testing.assert_allclose(output.object_wrench, (0, 0, 0.006), atol=1e-14)
        np.testing.assert_allclose(output.fingertip_forces.sum(axis=0), 0, atol=1e-14)
        self.assertTrue(output.reachable.all())
        self.assertTrue(np.isfinite(output.joint_targets).all())

    def test_zero_force_does_not_make_joints_follow_measured_cube_yaw(self):
        controller = BalancedForceController(
            self.hand,
            grip_force=0.0,
            yaw_stiffness=0.0,
            yaw_damping=0.0,
            center_stiffness=0.0,
            center_damping=0.0,
        )
        # Сначала существует старая IK-цель подведения. Затем куб случайно
        # поворачивается, но при нулевых силах суставы не должны следовать ему.
        controller.update(0.2, np.zeros(2), 0.0, 0.0)
        measured = np.array(((-0.80, 1.65), (-0.90, 1.80), (-0.78, 1.80)))
        output = controller.update(2.0, np.zeros(2), 0.2, 0.4, joint_positions=measured)
        np.testing.assert_allclose(output.joint_targets, measured, atol=1e-14)
        np.testing.assert_allclose(output.object_wrench, 0.0, atol=1e-14)

    def test_joint_offset_obeys_virtual_work_at_pad_surface(self):
        # Независимая конечная разность точки на ПОВЕРХНОСТИ подушечки ловит
        # пропуск рычага её радиуса: один J центра сферы даёт другую работу.
        output = self.controller.update(2.0, np.zeros(2), 0.0, math.pi / 4)
        nominal = self.hand.inverse(output.fingertip_targets)
        normal_world = self.controller._contact_normals
        offsets_world = -self.controller.tip_radius * normal_world
        body_angles = self.hand.base_headings + nominal.sum(axis=1)
        offsets_local = np.empty_like(offsets_world)
        for finger, angle in enumerate(body_angles):
            rotation = np.array(
                ((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle)))
            )
            offsets_local[finger] = rotation.T @ offsets_world[finger]

        def physical_contact_positions(joints):
            result = self.hand.forward(joints)
            for finger, angle in enumerate(self.hand.base_headings + joints.sum(axis=1)):
                rotation = np.array(
                    ((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle)))
                )
                result[finger] += rotation @ offsets_local[finger]
            return result

        epsilon = 1e-7
        torque_by_virtual_work = np.empty_like(nominal)
        for joint in range(2):
            positive, negative = nominal.copy(), nominal.copy()
            positive[:, joint] += epsilon
            negative[:, joint] -= epsilon
            derivative = (
                physical_contact_positions(positive) - physical_contact_positions(negative)
            ) / (2 * epsilon)
            torque_by_virtual_work[:, joint] = np.sum(derivative * output.fingertip_forces, axis=1)
        spring_torque = self.controller.joint_stiffness * (output.joint_targets - nominal)
        np.testing.assert_allclose(spring_torque, torque_by_virtual_work, atol=2e-10)


if __name__ == "__main__":
    unittest.main()
