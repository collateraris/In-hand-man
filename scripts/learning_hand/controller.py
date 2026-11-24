"""Простой контроллер поворота кубика: геометрия → цели суставов → контакты.

Здесь нет нейросети, готового робота или команд изменения позы кубика.
Контроллер читает измеренные XY/yaw кубика и двигает только пальцы.
Isaac Sim затем сам вычисляет силы контакта, трение и движение объекта.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .kinematics import PlanarHandKinematics, wrap_angle


def _rotation(angle: float) -> np.ndarray:
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array(((cosine, -sine), (sine, cosine)), dtype=float)


def _smoothstep(value: float) -> float:
    """Нулевые скорости в начале/конце этапа уменьшают удар при закрытии."""
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


@dataclass(frozen=True)
class ControllerOutput:
    joint_targets: np.ndarray
    fingertip_targets: np.ndarray
    phase: str
    error: float
    goal_yaw: float
    goal_limited: bool
    reachable: np.ndarray
    lead_angle: float
    fingertip_forces: np.ndarray | None = None
    object_wrench: np.ndarray | None = None
    angular_velocity: float = 0.0


class InHandController:
    """Учебное позиционное управление с обратной связью по углу объекта.

    Такой способ годится для поддерживаемого ладонью кубика и небольших
    поворотов вокруг Z. Контактные точки привязаны к граням кубика, поэтому
    без перестановки пальцев рабочая область ограничена ±60° от захвата.
    Полные обороты требуют отдельного алгоритма смены контактов (finger gait).
    """

    def __init__(
        self,
        kinematics: PlanarHandKinematics,
        cube_size: float = 0.05,
        tip_radius: float = 0.009,
        grip_penetration: float = 0.001,
        yaw_gain: float = 0.45,
        max_lead: float = 0.06,
        center_gain: float = 0.15,
        angle_limit: float = math.radians(60.0),
        open_gap: float = 0.025,
        approach_time: float = 0.8,
        grasp_time: float = 0.6,
        joint_speed_limit: float = 3.0,
    ):
        self.kinematics = kinematics
        self.cube_size = float(cube_size)
        self.tip_radius = float(tip_radius)
        # Это смещение ЦЕЛИ пальца внутрь поверхности, а не фактическая
        # телепортация в куб. Ограниченный по усилию joint drive создаёт
        # давление, а contact solver удерживает реальные формы раздельно.
        self.grip_penetration = float(grip_penetration)
        self.yaw_gain = float(yaw_gain)
        self.max_lead = float(max_lead)
        self.center_gain = float(center_gain)
        self.angle_limit = float(angle_limit)
        self.open_gap = float(open_gap)
        self.approach_time = float(approach_time)
        self.grasp_time = float(grasp_time)
        self.joint_speed_limit = float(joint_speed_limit)
        if min(self.cube_size, self.tip_radius, self.approach_time, self.grasp_time) <= 0:
            raise ValueError("Размеры и длительности этапов должны быть положительными.")
        self.reset()

    def reset(self, cube_xy=(0.0, 0.0), cube_yaw: float = 0.0) -> None:
        """Начать новый захват; вызывается вместе с reset физической сцены."""
        self.elapsed = 0.0
        self.reference_xy = np.asarray(cube_xy, dtype=float).copy()
        if self.reference_xy.shape != (2,) or not np.isfinite(self.reference_xy).all():
            raise ValueError("Начальное положение кубика должно быть конечным XY-вектором.")
        self.reference_yaw = float(cube_yaw)
        self._last_targets = None
        self._contact_points, self._contact_normals = self._make_contacts(
            self.reference_xy, self.reference_yaw
        )

    def _make_contacts(self, cube_xy: np.ndarray, cube_yaw: float):
        # Переводим лучи «от центра кубика к основаниям пальцев» в систему
        # кубика. Для квадрата пересечение луча u с гранью равно
        # p = (a/2)*u/max(|ux|,|uy|). Нормаль грани — ось её старшей координаты.
        rays_world = self.kinematics.base_positions - cube_xy
        rays_local = rays_world @ _rotation(cube_yaw)
        points = 0.5 * self.cube_size * rays_local / np.max(np.abs(rays_local), axis=1)[:, None]
        normals = np.zeros_like(points)
        axes = np.argmax(np.abs(points), axis=1)
        indices = np.arange(self.kinematics.finger_count)
        normals[indices, axes] = np.sign(points[indices, axes])
        # Достижимость кончика ещё не означает, что вся фаланга поместится
        # снаружи куба. Поэтому наклонные лучи дают контакт у ближайшего края
        # грани: при вращении пальцу проще обойти угол, чем протянуть второе
        # звено сквозь соседнюю грань. Луч точно в центр грани остаётся в центре.
        tangent_axes = 1 - axes
        tangent_values = points[indices, tangent_axes]
        corner_sign = np.where(np.abs(tangent_values) < 1e-8, 0.0, np.sign(tangent_values))
        points[indices, tangent_axes] = 0.5 * self.cube_size * corner_sign
        return points, normals

    def _tips(self, cube_xy: np.ndarray, cube_yaw: float, clearance: float) -> np.ndarray:
        local_tips = self._contact_points + self._contact_normals * (self.tip_radius + clearance)
        return cube_xy + local_tips @ _rotation(cube_yaw).T

    def open_joint_positions(self, cube_xy=(0.0, 0.0), cube_yaw: float = 0.0) -> np.ndarray:
        """Начальная открытая поза для reset робота; движения кубика здесь нет."""
        tips = self._tips(np.asarray(cube_xy, dtype=float), cube_yaw, self.open_gap)
        return self.kinematics.inverse(tips)

    def grasp_joint_positions(self, cube_xy=(0.0, 0.0), cube_yaw: float = 0.0) -> np.ndarray:
        tips = self._tips(np.asarray(cube_xy, dtype=float), cube_yaw, -self.grip_penetration)
        return self.kinematics.inverse(tips)

    def update(
        self,
        dt: float,
        cube_xy: np.ndarray,
        cube_yaw: float,
        desired_yaw: float,
    ) -> ControllerOutput:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt — положительный шаг контроллера в секундах.")
        cube_xy = np.asarray(cube_xy, dtype=float)
        if cube_xy.shape != (2,) or not np.isfinite(cube_xy).all():
            raise ValueError("Измеренное положение кубика должно быть конечным XY-вектором.")
        if not math.isfinite(cube_yaw) or not math.isfinite(desired_yaw):
            raise ValueError("Измеренный и целевой углы должны быть конечными.")

        requested_relative = float(wrap_angle(desired_yaw - self.reference_yaw))
        safe_relative = float(np.clip(requested_relative, -self.angle_limit, self.angle_limit))
        safe_goal = self.reference_yaw + safe_relative
        error = float(wrap_angle(safe_goal - cube_yaw))
        self.elapsed += dt
        lead = 0.0

        # Сначала подводим пальцы снаружи. Затем плавно создаём небольшой
        # преднатяг. Только после устойчивого закрытия разрешаем вращение.
        if self.elapsed < self.approach_time:
            phase = "approach"
            blend = _smoothstep(self.elapsed / self.approach_time)
            clearance = self.open_gap + (0.004 - self.open_gap) * blend
        elif self.elapsed < self.approach_time + self.grasp_time:
            phase = "grasp"
            blend = _smoothstep((self.elapsed - self.approach_time) / self.grasp_time)
            clearance = 0.004 + (-self.grip_penetration - 0.004) * blend
        else:
            phase = "hold" if abs(error) < math.radians(3.0) else "rotate"
            clearance = -self.grip_penetration
            # Контактный треугольник опережает измеренный угол кубика.
            # Возникающее касательное движение пальцев передаёт момент через
            # трение. Ограничение lead не даёт пальцам «пробить» объект при
            # большом скачке заданного пользователем угла.
            lead = float(np.clip(self.yaw_gain * error, -self.max_lead, self.max_lead))

        # Если совсем следовать за измеренным XY, пальцы могут «погнаться»
        # за соскальзывающим кубиком. Небольшое смешивание с начальным центром
        # добавляет мягкое возвращение к середине ладони.
        center_gain = float(np.clip(self.center_gain, 0.0, 1.0))
        target_center = (1.0 - center_gain) * cube_xy + center_gain * self.reference_xy
        tips = self._tips(target_center, cube_yaw + lead, clearance)
        solution = self.kinematics.solve(tips)
        joints = solution.joint_positions

        # Это ограничение скорости ЦЕЛИ, не прямое ограничение динамики.
        # Реальную скорость/усилие звеньев всё равно определяют drive и PhysX.
        if self._last_targets is not None:
            max_change = max(0.0, self.joint_speed_limit) * dt
            joints = self._last_targets + np.clip(
                joints - self._last_targets, -max_change, max_change
            )
        self._last_targets = joints.copy()
        return ControllerOutput(
            joint_targets=joints,
            fingertip_targets=tips,
            phase=phase,
            error=error,
            goal_yaw=safe_goal,
            goal_limited=not math.isclose(requested_relative, safe_relative, abs_tol=1e-8),
            reachable=solution.reachable,
            lead_angle=lead,
        )


def planar_grasp_matrix(contact_points: np.ndarray) -> np.ndarray:
    """G переводит силы [Fx0,Fy0,...] в wrench [ΣFx,ΣFy,Σ(r×F)z].

    Точки заданы ОТНОСИТЕЛЬНО центра объекта. Первые две строки суммируют
    силы; последняя использует плоский векторный момент r_x*F_y-r_y*F_x.
    Единицы результата: Н, Н, Н·м.
    """
    points = np.asarray(contact_points, dtype=float)
    matrix = np.zeros((3, 2 * len(points)), dtype=float)
    matrix[0, 0::2] = 1.0
    matrix[1, 1::2] = 1.0
    matrix[2, 0::2] = -points[:, 1]
    matrix[2, 1::2] = points[:, 0]
    return matrix


def balanced_grip_forces(
    contact_points: np.ndarray, outward_normals: np.ndarray, normal_force: float
) -> np.ndarray:
    """Прижать все грани силой N, не толкая и не поворачивая весь объект.

    Простое -N*n не всегда сбалансировано: у трёх выбранных граней сумма
    нормалей не равна нулю. Поэтому добавляем касательные силы, решая три
    уравнения равновесия. Их может удержать только достаточно большое трение.
    Для нашей геометрии нужны касательные N/2: отношение |Ft|/Fn=0.5.
    """
    points = np.asarray(contact_points, dtype=float)
    normals = np.asarray(outward_normals, dtype=float)
    grasp = planar_grasp_matrix(points)
    normal_forces = -float(normal_force) * normals
    tangents = np.column_stack((-normals[:, 1], normals[:, 0]))
    tangent_wrenches = np.empty((3, len(points)), dtype=float)
    tangent_wrenches[:2] = tangents.T
    tangent_wrenches[2] = points[:, 0] * tangents[:, 1] - points[:, 1] * tangents[:, 0]
    tangent_amplitudes = np.linalg.lstsq(
        tangent_wrenches, -(grasp @ normal_forces.reshape(-1)), rcond=None
    )[0]
    return normal_forces + tangent_amplitudes[:, None] * tangents


class BalancedForceController(InHandController):
    """Контроллер с распределением сил и теми же позиционными приводами.

    Важно: это приближение силового управления, а не точный force servo.
    Датчики силы не замкнуты в обратную связь. Мы задаём ожидаемые контактные
    силы через известную жёсткость суставов; реальные силы считает PhysX.
    """

    def __init__(
        self,
        *args,
        joint_stiffness: float = 5.0,
        grip_force: float = 0.25,
        yaw_stiffness: float = 0.03,
        yaw_damping: float = 0.003,
        max_torque: float = 0.006,
        center_stiffness: float = 3.0,
        center_damping: float = 0.10,
        max_tip_force: float = 0.8,
        **kwargs,
    ):
        self.joint_stiffness = float(joint_stiffness)
        self.grip_force = float(grip_force)
        self.yaw_stiffness = float(yaw_stiffness)
        self.yaw_damping = float(yaw_damping)
        self.max_torque = float(max_torque)
        self.center_stiffness = float(center_stiffness)
        self.center_damping = float(center_damping)
        self.max_tip_force = float(max_tip_force)
        if self.joint_stiffness <= 0 or self.max_tip_force <= 0:
            raise ValueError(
                "Жёсткость позиционных приводов и предел силы должны быть положительными."
            )
        super().__init__(*args, **kwargs)

    def reset(self, cube_xy=(0.0, 0.0), cube_yaw: float = 0.0) -> None:
        super().reset(cube_xy, cube_yaw)
        self._previous_yaw = None
        self._previous_xy = None
        self._filtered_omega = 0.0
        self._filtered_velocity = np.zeros(2)
        self._using_measured_force = False

    def _force_targets(
        self, cube_xy, cube_yaw, clearance, grip_scale, wrench, measured_joints=None
    ):
        tips = self._tips(cube_xy, cube_yaw, clearance)
        solution = self.kinematics.solve(tips)
        q_contact = solution.joint_positions
        rotation = _rotation(cube_yaw)
        relative_points = self._contact_points @ rotation.T
        grasp = planar_grasp_matrix(relative_points)
        grip_local = balanced_grip_forces(
            self._contact_points, self._contact_normals, max(0.0, self.grip_force)
        )
        forces = grip_scale * (grip_local @ rotation.T)
        # Минимальная по квадрату норм сила, дающая нужный суммарный wrench.
        # Это компактное распределение нагрузки между тремя контактами.
        forces += (np.linalg.pinv(grasp) @ wrench).reshape((-1, 2))
        largest_force = float(np.max(np.linalg.norm(forces, axis=1)))
        if largest_force > self.max_tip_force:
            forces *= self.max_tip_force / largest_force

        # Для движения после захвата runner передаёт реальные углы. Если
        # продолжать опираться на IK(измеренный yaw кубика), пальцы начнут
        # активно следовать за случайным скольжением куба. Вращение самих
        # жёстких подушечек может усилить это движение вместо стабилизации.
        # Поэтому в силовом режиме базой привода служит ИЗМЕРЕННОЕ q.
        # Вариант None оставлен для подведения пальцев и численных примеров.
        force_baseline = q_contact if measured_joints is None else measured_joints
        jacobians = self.kinematics.jacobian(force_baseline)
        # Сила приложена к поверхности подушечки, а не к центру сферы.
        # Поворот любого сустава даёт ещё omega×offset для этой точки.
        # При заметном радиусе подушечки пропуск этого рычага искажает момент.
        contact_offsets = -self.tip_radius * (self._contact_normals @ rotation.T)
        offset_derivatives = np.column_stack((-contact_offsets[:, 1], contact_offsets[:, 0]))
        jacobians = jacobians + offset_derivatives[:, :, None]
        # Виртуальная работа: F.T*dx = tau.T*dq и dx=J*dq, поэтому tau=J.T*F.
        # Позиционный привод создаёт tau≈Kq*(q_target-q). Берём измеренное q
        # (при подведении — номинальное q_contact) и добавляем (J.T*F)/Kq.
        # Одинаковые силы теперь НЕ
        # требуют одинакового смещения каждого кончика в миллиметрах.
        torques = np.einsum("nij,ni->nj", jacobians, forces)
        offsets = np.clip(torques / self.joint_stiffness, -0.12, 0.12)
        desired = force_baseline + offsets
        joints = np.clip(
            desired, self.kinematics.joint_limits[:, 0], self.kinematics.joint_limits[:, 1]
        )
        reachable = solution.reachable & np.all(np.abs(joints - desired) < 1e-8, axis=1)
        return joints, tips, reachable, forces, grasp @ forces.reshape(-1)

    def grasp_joint_positions(self, cube_xy=(0.0, 0.0), cube_yaw: float = 0.0) -> np.ndarray:
        joints, *_ = self._force_targets(
            np.asarray(cube_xy, dtype=float), cube_yaw, 0.0, 1.0, np.zeros(3)
        )
        return joints

    def update(self, dt, cube_xy, cube_yaw, desired_yaw, joint_positions=None) -> ControllerOutput:
        """Для rotate/hold передавайте joint_positions из симулятора.

        Без измеренных суставов остаётся только геометрическая оценка силы;
        она полезна для проверки формул, но не устраняет активное слежение IK.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt — положительный шаг контроллера в секундах.")
        cube_xy = np.asarray(cube_xy, dtype=float)
        if cube_xy.shape != (2,) or not np.isfinite(cube_xy).all():
            raise ValueError("Измеренное положение должно быть конечным XY-вектором.")
        if not math.isfinite(cube_yaw) or not math.isfinite(desired_yaw):
            raise ValueError("Измеренный и целевой углы должны быть конечными.")
        if joint_positions is not None:
            joint_positions = self.kinematics._check_joints(joint_positions)
        requested_relative = float(wrap_angle(desired_yaw - self.reference_yaw))
        safe_relative = float(np.clip(requested_relative, -self.angle_limit, self.angle_limit))
        goal = self.reference_yaw + safe_relative
        error = float(wrap_angle(goal - cube_yaw))
        self.elapsed += dt

        # Производная измеренного угла даёт обратную связь по скорости.
        # wrap исключает ложный скачок 2*pi на границе -180/+180 градусов.
        # Фильтр подавляет высокочастотный шум от контактных импульсов.
        if self._previous_yaw is not None:
            alpha = dt / (0.05 + dt)
            omega = float(wrap_angle(cube_yaw - self._previous_yaw)) / dt
            velocity = (cube_xy - self._previous_xy) / dt
            self._filtered_omega += alpha * (omega - self._filtered_omega)
            self._filtered_velocity += alpha * (velocity - self._filtered_velocity)
        self._previous_yaw = float(cube_yaw)
        self._previous_xy = cube_xy.copy()

        wrench = np.zeros(3)
        if self.elapsed < self.approach_time:
            phase = "approach"
            blend = _smoothstep(self.elapsed / self.approach_time)
            clearance = self.open_gap + (0.002 - self.open_gap) * blend
            grip_scale = 0.0
        elif self.elapsed < self.approach_time + self.grasp_time:
            phase = "grasp"
            grip_scale = _smoothstep((self.elapsed - self.approach_time) / self.grasp_time)
            clearance = 0.002 * (1.0 - grip_scale)
        else:
            phase = (
                "hold"
                if abs(error) < math.radians(3.0) and abs(self._filtered_omega) < 0.1
                else "rotate"
            )
            clearance, grip_scale = 0.0, 1.0
            rotation_ramp = _smoothstep((self.elapsed - self.approach_time - self.grasp_time) / 0.5)
            desired_torque = self.yaw_stiffness * error - self.yaw_damping * self._filtered_omega
            wrench[2] = rotation_ramp * np.clip(desired_torque, -self.max_torque, self.max_torque)

        # Возвращение к центру — отдельный физический запрос силы, Н/м * м.
        # Номинальные контакты при этом остаются на измеренных гранях кубика.
        wrench[:2] = grip_scale * (
            self.center_stiffness * (self.reference_xy - cube_xy)
            - self.center_damping * self._filtered_velocity
        )
        measured_force_mode = phase in ("rotate", "hold") and joint_positions is not None
        if measured_force_mode and not self._using_measured_force:
            # Старая IK-цель не должна создавать лишнее усилие в первый кадр
            # переключения из геометрического подведения в силовой режим.
            self._last_targets = None
        self._using_measured_force = measured_force_mode
        joints, tips, reachable, forces, actual_wrench = self._force_targets(
            cube_xy,
            cube_yaw,
            clearance,
            grip_scale,
            wrench,
            joint_positions if measured_force_mode else None,
        )
        if self._last_targets is not None:
            max_change = max(0.0, self.joint_speed_limit) * dt
            joints = self._last_targets + np.clip(
                joints - self._last_targets, -max_change, max_change
            )
        self._last_targets = joints.copy()
        return ControllerOutput(
            joint_targets=joints,
            fingertip_targets=tips,
            phase=phase,
            error=error,
            goal_yaw=goal,
            goal_limited=not math.isclose(requested_relative, safe_relative, abs_tol=1e-8),
            reachable=reachable,
            lead_angle=0.0,
            fingertip_forces=forces,
            object_wrench=actual_wrench,
            angular_velocity=self._filtered_omega,
        )
