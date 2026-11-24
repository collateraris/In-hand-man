"""Учебный захват: три передних пальца и противопоставленный большой палец.

Сначала спланированное движение суставов обходит куб, затем удержание идёт
через небольшие физические усилия. Поза куба здесь никогда не изменяется.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import AnthroHandKinematics, wrap_angle


def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)), dtype=float)


def smoothstep(value):
    t = float(np.clip(value, 0.0, 1.0))
    return t * t * (3 - 2 * t)


@dataclass(frozen=True)
class ControllerOutput:
    joint_targets: np.ndarray
    fingertip_targets: np.ndarray
    phase: str
    error: float
    goal_yaw: float
    goal_limited: bool
    reachable: np.ndarray
    fingertip_forces: np.ndarray
    object_wrench: np.ndarray
    angular_velocity: float = 0.0
    lead_angle: float = 0.0
    posture_torques: np.ndarray | None = None
    planned_yaw: float = 0.0
    reference_reachable: bool = True


class AnthroHandController:
    """Небольшие силовые команды через обычные позиционные приводы.

    Это приближение torque control: q_target=q_measured+J.T*F/Kq.
    Реальные силы зависят от решателя контактов и видны в телеметрии.
    Явный путь большого пальца важнее высокой жёсткости: простое смешивание
    открытой и закрытой поз провело бы его кончик прямо сквозь куб.
    """

    def __init__(
        self,
        kinematics: AnthroHandKinematics,
        cube_size=0.045,
        tip_radius=0.008,
        joint_stiffness=3.0,
        grip_force=0.10,
        yaw_stiffness=0.03,
        yaw_damping=0.003,
        max_torque=0.002,
        angle_limit=math.pi / 18,
        support_force=0.0,
        center_stiffness=2.0,
        posture_stiffness=0.25,
        max_posture_torque=0.03,
        posture_yaw_rate=math.pi / 90,
        **kwargs,
    ):
        self.kinematics = kinematics
        self.cube_size, self.tip_radius = float(cube_size), float(tip_radius)
        self.joint_stiffness, self.grip_force = float(joint_stiffness), float(grip_force)
        self.yaw_stiffness, self.yaw_damping = float(yaw_stiffness), float(yaw_damping)
        self.max_torque, self.angle_limit = float(max_torque), float(angle_limit)
        self.support_force = float(support_force)
        self.center_stiffness = float(center_stiffness)
        self.posture_stiffness = float(posture_stiffness)
        self.max_posture_torque = float(max_posture_torque)
        self.posture_yaw_rate = float(posture_yaw_rate)
        self.preshape_time, self.opposition_time = 0.6, 0.6
        self.approach_time, self.grasp_time = 1.4, 0.8
        self.thumb_index = kinematics.thumb_index
        self.fore_indices = tuple(
            i for i in range(kinematics.finger_count) if i != self.thumb_index
        )
        if kinematics.finger_count != 4 or self.joint_stiffness <= 0:
            raise ValueError("Контроллеру нужны четыре пальца и положительная жёсткость Kq.")
        self.reset((0.0, 0.080, 0.4925), 0.0)

    def _contact_geometry(self, center, yaw):
        half, spread = self.cube_size / 2, 0.016 * self.cube_size / 0.045
        points = np.zeros((4, 3))
        normals = np.zeros((4, 3))
        for index, x in zip(self.fore_indices, (-spread, 0.0, spread)):
            points[index] = (x, half, 0.0)
            normals[index] = (0, 1, 0)
        points[self.thumb_index] = (0, -half, 0)
        normals[self.thumb_index] = (0, -1, 0)
        rotation = rotation_z(yaw)
        points_world = points @ rotation.T
        normals_world = normals @ rotation.T
        tips = center + points_world + self.tip_radius * normals_world
        return tips, points_world, normals_world

    def open_joint_positions(self, *args, **kwargs):
        """Три прямых пальца и раскрытый наружу большой палец."""
        return self.kinematics.initial_joints.copy()

    def grasp_joint_positions(self, cube_position=None, cube_yaw=0.0):
        center = (
            self.reference_position
            if cube_position is None
            else np.asarray(cube_position, dtype=float)
        )
        tips, _, _ = self._contact_geometry(center, cube_yaw)
        return self.kinematics.inverse(tips)

    def reset(self, cube_position, cube_yaw=0.0):
        self.reference_position = np.asarray(cube_position, dtype=float).copy()
        if self.reference_position.shape != (3,):
            raise ValueError("Положение куба задаётся XYZ-вектором.")
        self.reference_yaw = float(cube_yaw)
        self.elapsed = 0.0
        self._previous_yaw = None
        self._omega = 0.0
        self._open = self.open_joint_positions()
        grasp_tips, _, _ = self._contact_geometry(self.reference_position, cube_yaw)
        self._grasp_solution = self.kinematics.solve(grasp_tips)
        self._grasp = self._grasp_solution.joint_positions
        self.planned_yaw = self.reference_yaw
        self._posture_reference = self._grasp.copy()
        self._reference_reachable = bool(self._grasp_solution.reachable.all())

        # Противопоставление начинается у основания CMC, а не с глубокого
        # складывания всех фаланг. Наклонённая первая ось отводит большой
        # палец от ладони; вторая проводит пястную кость внутрь и вверх над
        # краем ладони. Умеренные MCP/IP подготавливают подушечку к контакту.
        # Все три кости и подушечка на этом пути проверяются отдельно:
        # совпадение одного центра сферы с целью не доказывает проходимость.
        self._folded = self._open.copy()
        self._folded[self.thumb_index, 1:] = (0.70, 0.65, 0.08)
        self._opposed = self._folded.copy()
        self._opposed[self.thumb_index, 0] = self._grasp[self.thumb_index, 0]
        limits = self.kinematics.joint_limits[self.thumb_index]
        self._fold_reachable = bool(
            np.all(self._folded[self.thumb_index] >= limits[:, 0])
            and np.all(self._folded[self.thumb_index] <= limits[:, 1])
        )

    def _planned_pose(self):
        """Три движения вместо опасной прямой линии в пространстве суставов."""
        first, second = self.preshape_time, self.preshape_time + self.opposition_time
        third = second + self.approach_time
        if self.elapsed < first:
            fraction, start, end, phase = (
                smoothstep(self.elapsed / first),
                self._open,
                self._folded,
                "preshape",
            )
        elif self.elapsed < second:
            fraction = smoothstep((self.elapsed - first) / self.opposition_time)
            start, end, phase = self._folded, self._opposed, "opposition"
        elif self.elapsed < third:
            fraction = smoothstep((self.elapsed - second) / self.approach_time)
            start, end, phase = self._opposed, self._grasp, "approach"
        else:
            return None, third
        return (start + fraction * (end - start), phase), third

    def _advance_posture_reference(self, dt, commanded_yaw):
        """Медленная запланированная переориентация существующего захвата.

        Входы — команда пользователя и часы, а не измеренная поза куба.
        Центр IK остаётся в reference_position. Поэтому случайное скольжение
        объекта не заставляет пальцы автоматически следовать за ним.
        """
        difference = float(wrap_angle(commanded_yaw - self.planned_yaw))
        step = float(np.clip(difference, -self.posture_yaw_rate * dt, self.posture_yaw_rate * dt))
        candidate_yaw = self.planned_yaw + step
        targets, _, _ = self._contact_geometry(self.reference_position, candidate_yaw)
        candidate = self.kinematics.solve(targets)
        self._reference_reachable = bool(candidate.reachable.all())
        if self._reference_reachable:
            self.planned_yaw = candidate_yaw
            self._posture_reference = candidate.joint_positions
        # Если точка недостижима, сохраняем последнюю хорошую опорную позу.
        # Не подменяем достижимость геометрическим «дотягиванием» кубика.

    def update(self, dt, cube_position, cube_yaw, desired_yaw, joint_positions):
        center = np.asarray(cube_position, dtype=float)
        joints = self.kinematics.check_joints(joint_positions)
        if (
            not math.isfinite(dt)
            or dt <= 0
            or center.shape != (3,)
            or not np.isfinite(center).all()
        ):
            raise ValueError("Нужны конечные XYZ и положительный dt.")
        self.elapsed += dt
        relative_goal = float(wrap_angle(desired_yaw - self.reference_yaw))
        safe_relative = float(np.clip(relative_goal, -self.angle_limit, self.angle_limit))
        goal = self.reference_yaw + safe_relative
        error = float(wrap_angle(goal - cube_yaw))
        if self._previous_yaw is not None:
            raw_velocity = float(wrap_angle(cube_yaw - self._previous_yaw)) / dt
            self._omega += dt / (0.05 + dt) * (raw_velocity - self._omega)
        self._previous_yaw = cube_yaw

        planned, approach_end = self._planned_pose()
        zero_forces = np.zeros((4, 3))
        if planned is not None:
            target, phase = planned
            return ControllerOutput(
                target,
                self.kinematics.forward(target),
                phase,
                error,
                goal,
                relative_goal != safe_relative,
                self._grasp_solution.reachable.copy(),
                zero_forces,
                np.zeros(3),
                self._omega,
                planned_yaw=self.planned_yaw,
                reference_reachable=self._reference_reachable,
            )

        grip_scale = smoothstep((self.elapsed - approach_end) / self.grasp_time)
        phase = "grasp" if grip_scale < 1 else "hold"
        if grip_scale >= 1:
            self._advance_posture_reference(dt, goal)
        tips, points, normals = self._contact_geometry(center, cube_yaw)
        nominal = self.kinematics.solve(tips)
        normal_force = max(0.0, self.grip_force) * grip_scale
        spread = 0.016 * self.cube_size / 0.045
        # Увеличение нормального давления слева и уменьшение справа создаёт
        # yaw-момент, не требуя активного проскальзывания всей подушечки.
        # tau = s*(N_left-N_right). Суммарная сила по Y остаётся нулевой.
        torque_limit = min(self.max_torque, 0.8 * 2 * spread * normal_force)
        requested_torque = np.clip(
            self.yaw_stiffness * error - self.yaw_damping * self._omega,
            -torque_limit,
            torque_limit,
        )
        torque = float(requested_torque) if grip_scale >= 1 else 0.0
        loads = np.full(4, normal_force)
        loads[self.thumb_index] = 3 * normal_force
        loads[self.fore_indices[0]] += torque / (2 * spread)
        loads[self.fore_indices[2]] -= torque / (2 * spread)
        forces = -loads[:, None] * normals

        # Необязательная поддержка веса: это силы ПАЛЬЦЕВ вверх через трение,
        # а не сила, добавленная к кубу извне. По умолчанию он опирается на
        # собственные фаланги, поэтому этот экспериментальный член выключен.
        forces[self.thumb_index, 2] += grip_scale * self.support_force / 2
        for index in self.fore_indices:
            forces[index, 2] += grip_scale * self.support_force / 6

        grasp = np.zeros((3, 8))
        grasp[0, 0::2], grasp[1, 1::2] = 1.0, 1.0
        grasp[2, 0::2], grasp[2, 1::2] = -points[:, 1], points[:, 0]
        center_force = self.center_stiffness * (self.reference_position[:2] - center[:2])
        center_force = np.clip(center_force, -0.03, 0.03) * grip_scale
        forces[:, :2] += (np.linalg.pinv(grasp) @ np.r_[center_force, 0.0]).reshape((4, 2))

        # В силовом режиме берём измеренные суставы. Слежение IK за случайным
        # движением куба могло бы раскручивать его; здесь такого слежения нет.
        jacobian = self.kinematics.jacobian(joints, -self.tip_radius * normals)
        torques = np.einsum("nij,ni->nj", jacobian, forces)
        # У пальца четыре DOF, а одного контакта недостаточно, чтобы сохранять
        # всю его форму. Кроме того, вес куба нагружает опорные фаланги.
        # Слабая пружина к ЗАПЛАНИРОВАННОЙ grasp-позе сохраняет сгиб пальцев;
        # эта поза не следует за случайным движением куба. Ограничение момента
        # не даёт пружине жёстко проталкивать фаланги через препятствие.
        posture_torques = grip_scale * np.clip(
            self.posture_stiffness * (self._posture_reference - joints),
            -self.max_posture_torque,
            self.max_posture_torque,
        )
        torques += posture_torques
        target = joints + np.clip(torques / self.joint_stiffness, -0.10, 0.10)
        target = np.clip(
            target, self.kinematics.joint_limits[:, :, 0], self.kinematics.joint_limits[:, :, 1]
        )
        # Тот же допуск 3°, что у near_goal в recording.py: статус «удержание»
        # означает достигнутую учебную точность, а не идеально нулевую ошибку.
        if phase == "hold" and abs(error) >= math.radians(3):
            phase = "rotate"
        return ControllerOutput(
            target,
            tips,
            phase,
            error,
            goal,
            relative_goal != safe_relative,
            nominal.reachable,
            forces,
            grasp @ forces[:, :2].reshape(-1),
            self._omega,
            posture_torques=posture_torques,
            planned_yaw=self.planned_yaw,
            reference_reachable=self._reference_reachable,
        )
