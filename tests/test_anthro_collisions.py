"""ИК кончика должна быть совместима с объёмом ВСЕХ фаланг, а не только сферы.

Здесь нет Isaac Sim: проверяем ориентированные коробки геометрическим SAT.
Регрессионный пример показывает старую проблему: математически достижимый
центр подушечки ещё не гарантирует, что средняя фаланга не проходит сквозь куб.
"""

import math
import unittest
from dataclasses import replace

import numpy as np

from scripts.anthro_hand.config import HandConfig
from scripts.anthro_hand.controller import AnthroHandController
from scripts.anthro_hand.kinematics import AnthroHandKinematics


def contact_targets(cfg, cube_yaw=0.0):
    center = np.asarray(cfg.cube_initial_position)
    half = cfg.cube_size / 2
    spread = 0.016 * cfg.cube_size / 0.045
    targets = np.repeat(center[None, :], 4, axis=0)
    targets[:3, 0] += (-spread, 0, spread)
    targets[:3, 1] += half + cfg.tip_radius
    targets[3, 1] -= half + cfg.tip_radius
    return center + (targets - center) @ rotation(cube_yaw, 0.0).T


def rotation(heading, pitch):
    ch, sh, cp, sp = math.cos(heading), math.sin(heading), math.cos(pitch), math.sin(pitch)
    return np.array(((ch, -sh * cp, sh * sp), (sh, ch * cp, -ch * sp), (0, sp, cp)))


def box_cube_penetration(box_center, box_rotation, box_half, cube_center, cube_half):
    """15 осей SAT: 3 мировые, 3 оси коробки, 9 попарных векторных произведений."""
    world_axes = np.eye(3)
    box_axes = box_rotation.T
    candidates = [*world_axes, *box_axes]
    candidates.extend(np.cross(first, second) for first in world_axes for second in box_axes)
    depths = []
    for axis in candidates:
        norm = np.linalg.norm(axis)
        if norm < 1e-10:
            continue  # параллельные оси дают нулевое векторное произведение
        axis = axis / norm
        box_radius = np.abs(box_rotation.T @ axis) @ box_half
        cube_radius = np.sum(np.abs(axis) * cube_half)
        overlap = box_radius + cube_radius - abs((cube_center - box_center) @ axis)
        if overlap <= 1e-8:
            return 0.0  # найдена разделяющая ось; касание допустимо
        depths.append(overlap)
    return float(min(depths))


def phalanx_boxes(cfg, kinematics, joints):
    """Те же центры, ориентации и полуразмеры коробок, которые строит scene.py."""
    origins = kinematics.joint_origins(joints)
    matrices = kinematics.link_rotations(joints)
    result = []
    for finger_index, finger in enumerate(cfg.fingers):
        for segment, length in enumerate(finger.link_lengths):
            matrix = matrices[finger_index, segment]
            # origins[...,1] — сгибательный q1, [...,2] — q2, [...,3] — q3.
            center = origins[finger_index, segment + 1] + matrix[:, 1] * length / 2
            half = np.array((cfg.link_widths[segment], length, cfg.link_heights[segment])) / 2
            result.append((finger_index, segment, center, matrix, half))
    return result


def phalanx_penetrations(cfg, kinematics, joints, cube_yaw=0.0):
    cube_center = np.asarray(cfg.cube_initial_position)
    cube_rotation = rotation(cube_yaw, 0.0)
    result = []
    for finger_index, segment, center, matrix, half in phalanx_boxes(cfg, kinematics, joints):
        # SAT оставляет куб осево-ориентированным: переводим тело в его
        # систему координат, а не ошибочно считаем вращающийся куб AABB.
        local_center = cube_rotation.T @ (center - cube_center)
        local_rotation = cube_rotation.T @ matrix
        penetration = box_cube_penetration(
            local_center, local_rotation, half, np.zeros(3), cfg.cube_size / 2
        )
        result.append((cfg.fingers[finger_index].name, segment, penetration))
    return result


def sphere_box_penetration(center, radius, box_center, box_rotation, box_half):
    local_center = box_rotation.T @ (center - box_center)
    nearest = np.clip(local_center, -box_half, box_half)
    return max(0.0, radius - float(np.linalg.norm(local_center - nearest)))


def thumb_fore_penetrations(cfg, kinematics, joints):
    """Не допускаем прохода большого пальца сквозь остальные при selfcollision=off."""
    boxes = phalanx_boxes(cfg, kinematics, joints)
    tips = kinematics.forward(joints)
    result = []
    for _, thumb_segment, tc, tr, th in boxes[9:]:
        for fore, segment, fc, fr, fh in boxes[:9]:
            depth = box_cube_penetration(fr.T @ (tc - fc), fr.T @ tr, th, np.zeros(3), fh)
            result.append((f"thumb{thumb_segment}↔{cfg.fingers[fore].name}{segment}", depth))
        for fore in range(3):
            depth = sphere_box_penetration(tips[fore], cfg.tip_radius, tc, tr, th)
            result.append((f"thumb{thumb_segment}↔{cfg.fingers[fore].name}pad", depth))
    for fore, segment, fc, fr, fh in boxes[:9]:
        depth = sphere_box_penetration(tips[3], cfg.tip_radius, fc, fr, fh)
        result.append((f"thumbpad↔{cfg.fingers[fore].name}{segment}", depth))
    for fore in range(3):
        depth = max(0.0, 2 * cfg.tip_radius - float(np.linalg.norm(tips[3] - tips[fore])))
        result.append((f"thumbpad↔{cfg.fingers[fore].name}pad", depth))
    return result


class AnthroCollisionTests(unittest.TestCase):
    def assert_thumb_clear_of_hand(self, cfg, kinematics, joints):
        palm_center = np.array((0, 0, cfg.palm_top_z - cfg.palm_size[2] / 2))
        palm_half = np.asarray(cfg.palm_size) / 2
        for _, segment, center, matrix, half in phalanx_boxes(cfg, kinematics, joints)[9:]:
            depth = box_cube_penetration(center, matrix, half, palm_center, palm_half)
            self.assertLessEqual(depth, 1e-8, f"thumb{segment}↔ладонь: {depth} м")
        depth = sphere_box_penetration(
            kinematics.forward(joints)[3], cfg.tip_radius, palm_center, np.eye(3), palm_half
        )
        self.assertLessEqual(depth, 1e-8, "Подушечка большого пальца проходит сквозь ладонь")
        for pair, depth in thumb_fore_penetrations(cfg, kinematics, joints):
            self.assertLessEqual(depth, 1e-8, f"{pair}: {depth} м")

    def test_oblique_cmc_cylinder_is_separated_from_palm(self):
        cfg = HandConfig()
        kinematics = AnthroHandKinematics(cfg.fingers)
        palm_center = np.array((0, 0, cfg.palm_top_z - cfg.palm_size[2] / 2))
        palm_half = np.asarray(cfg.palm_size) / 2
        axis = kinematics.base_rotations[3, :, 2]
        # Точная проекция наклонного цилиндра на мировые оси. Вращение q0
        # вокруг его оси не меняет проекцию, поэтому проверка покрывает весь путь.
        extent = cfg.link_width * 0.52 * np.sqrt(np.maximum(0, 1 - axis**2))
        extent += cfg.link_height * 0.9 / 2 * np.abs(axis)
        separation = np.abs(np.asarray(cfg.fingers[3].base_position) - palm_center)
        separation -= extent + palm_half
        self.assertGreater(max(separation), 0, "Корпус CMC не отделён от коллайдера ладони")

    def test_thumb_closing_path_clears_palm_and_other_fingers(self):
        cfg = HandConfig()
        kinematics = AnthroHandKinematics(cfg.fingers)
        controller = AnthroHandController(kinematics)
        center = np.asarray(cfg.cube_initial_position)
        controller.reset(center, 0.0)
        measured = controller.open_joint_positions()
        self.assert_thumb_clear_of_hand(cfg, kinematics, measured)
        for step in range(260):
            output = controller.update(0.01, center, 0.0, 0.0, measured)
            measured = output.joint_targets
            with self.subTest(step=step, phase=output.phase):
                self.assert_thumb_clear_of_hand(cfg, kinematics, measured)

    def test_yaw_range_preserves_reachability_and_clearance(self):
        cfg = HandConfig()
        kinematics = AnthroHandKinematics(cfg.fingers)
        center = np.asarray(cfg.cube_initial_position)
        # Между -10° и +10° проверяем не только края, но и 79 промежуточных
        # поз: избыточное сгибание большого пальца мешало лишь при +yaw.
        for degrees in np.linspace(-10.0, 10.0, 81):
            yaw = math.radians(degrees)
            with self.subTest(yaw_degrees=degrees):
                solution = kinematics.solve(contact_targets(cfg, yaw))
                self.assertTrue(solution.reachable.all())
                for finger, segment, penetration in phalanx_penetrations(
                    cfg, kinematics, solution.joint_positions, yaw
                ):
                    self.assertLessEqual(penetration, 1e-8, f"{finger}, фаланга {segment}")
                tips = kinematics.forward(solution.joint_positions)
                local_tips = (tips - center) @ rotation(yaw, 0.0)
                closest = np.clip(local_tips, -cfg.cube_size / 2, cfg.cube_size / 2)
                distances = np.linalg.norm(local_tips - closest, axis=1)
                np.testing.assert_allclose(distances, cfg.tip_radius, atol=1e-8, rtol=0)
                self.assert_thumb_clear_of_hand(cfg, kinematics, solution.joint_positions)

    def test_planned_path_is_collision_free_for_all_twelve_phalanges(self):
        cfg = HandConfig()
        kinematics = AnthroHandKinematics(cfg.fingers)
        controller = AnthroHandController(kinematics)
        center = np.asarray(cfg.cube_initial_position)
        controller.reset(center, 0.0)
        measured = controller.open_joint_positions()
        phases = set()
        worst = (0.0, None)
        # Это геометрическая проверка планируемого пути, не замена PhysX:
        # считаем идеальное слежение приводов и проверяем весь объём звеньев.
        # Финальная поза может быть свободна, хотя промежуточный разворот
        # большого пальца прошёл бы через куб; такой баг уже возникал.
        for step in range(260):
            output = controller.update(0.01, center, 0.0, 0.0, measured)
            measured = output.joint_targets
            phases.add(output.phase)
            for finger, segment, depth in phalanx_penetrations(cfg, kinematics, measured):
                if depth > worst[0]:
                    worst = (depth, (step, output.phase, finger, segment))
        self.assertTrue({"preshape", "opposition", "approach"}.issubset(phases))
        self.assertLessEqual(worst[0], 1e-8, f"Пересечение {worst[0]} м в {worst[1]}")

    def test_nominal_grasp_is_reachable_without_phalanx_penetration(self):
        cfg = HandConfig()
        kinematics = AnthroHandKinematics(cfg.fingers)
        solution = kinematics.solve(contact_targets(cfg))
        self.assertTrue(solution.reachable.all())
        for finger, segment, penetration in phalanx_penetrations(
            cfg, kinematics, solution.joint_positions
        ):
            with self.subTest(finger=finger, segment=segment):
                self.assertLessEqual(penetration, 1e-8)

    def test_nominal_sphere_pads_touch_faces_without_penetration(self):
        cfg = HandConfig()
        kinematics = AnthroHandKinematics(cfg.fingers)
        tips = kinematics.forward(kinematics.inverse(contact_targets(cfg)))
        center = np.asarray(cfg.cube_initial_position)
        closest_cube_points = np.clip(tips - center, -cfg.cube_size / 2, cfg.cube_size / 2)
        distances = np.linalg.norm(tips - center - closest_cube_points, axis=1)
        np.testing.assert_allclose(distances, cfg.tip_radius, atol=1e-8, rtol=0)

    def test_old_tip_only_design_is_detected_as_an_intersection(self):
        current = HandConfig()
        old_thumb = replace(
            current.fingers[3],
            base_position=(0.052, 0.028, 0.466),
            base_heading=math.pi / 2,
            base_tilt=0.0,
            flexion_sign=1.0,
            link_lengths=(0.04, 0.032, 0.025),
            initial_joint_angles=(-math.pi / 2, 0.0, 0.0, 0.0),
            joint_limits=((-1.65, 0.5), (-0.75, 1.5), (0.0, 1.8), (0.0, 1.8)),
        )
        old = replace(
            current,
            fingers=(*current.fingers[:3], old_thumb),
            cube_center_y=0.094,
            link_widths=(0.017, 0.017, 0.017),
            link_heights=(0.016, 0.016, 0.016),
        )
        kinematics = AnthroHandKinematics(old.fingers)
        solution = kinematics.solve(contact_targets(old), (1.2, 1.2, 1.2, 1.8))
        # В старой компоновке решатель IK успешно находил положение кончиков.
        self.assertTrue(solution.reachable.all())
        # Но тело фаланги входило внутрь куба более чем на 5 мм.
        penetrations = phalanx_penetrations(old, kinematics, solution.joint_positions)
        self.assertGreater(max(item[2] for item in penetrations), 0.005)


if __name__ == "__main__":
    unittest.main()
