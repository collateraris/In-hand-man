"""Кинематика собственной кисти и противопоставленного большого пальца.

Модуль использует только NumPy. Здесь удобно менять длины и проверять
формулы независимо от Isaac Sim, геометрии коллайдеров и контактов.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class IKResult:
    joint_positions: np.ndarray
    requested_targets: np.ndarray
    solved_targets: np.ndarray
    reachable: np.ndarray
    distal_pitch: np.ndarray


class AnthroHandKinematics:
    """Четыре управляемых сустава на палец, все углы в радианах.

    FingerConfig передаётся из config.py: сама математика не зависит от
    классов конфигурации или API симулятора. Нулевая фаланга направлена +Y
    в своей системе. Основание большого пальца наклонено: его первые два
    сустава изображают седловидный CMC, оставшиеся два — MCP и IP. Две
    ортогональные оси CMC здесь учебное приближение, а не точная биомеханика.
    """

    def __init__(self, fingers):
        self.fingers = tuple(fingers)
        self.finger_count = len(self.fingers)
        self.base_positions = np.asarray([finger.base_position for finger in fingers], dtype=float)
        self.base_headings = np.asarray([finger.base_heading for finger in fingers], dtype=float)
        self.base_tilts = np.asarray([finger.base_tilt for finger in fingers], dtype=float)
        self.flexion_signs = np.asarray([finger.flexion_sign for finger in fingers], dtype=float)
        self.base_rotations = np.array(
            [self._rotation(h, t) for h, t in zip(self.base_headings, self.base_tilts)]
        )
        self.link_lengths = np.asarray([finger.link_lengths for finger in fingers], dtype=float)
        self.joint_limits = np.asarray([finger.joint_limits for finger in fingers], dtype=float)
        self.initial_joints = np.asarray(
            [finger.initial_joint_angles for finger in fingers], dtype=float
        )
        self.joint_names = tuple(
            f"{finger.name}_joint_{joint}" for finger in fingers for joint in range(4)
        )
        self.thumb_index = next(
            index for index, finger in enumerate(fingers) if finger.name == "thumb"
        )
        self.preferred_pitch = np.array(
            [1.4 if finger.name == "thumb" else 1.6 for finger in fingers], dtype=float
        )

    @staticmethod
    def _rotation(heading, pitch):
        """Rz(heading) Rx(pitch): столбцы — локальные оси в мировой системе."""
        ch, sh, cp, sp = math.cos(heading), math.sin(heading), math.cos(pitch), math.sin(pitch)
        return np.array(((ch, -sh * cp, sh * sp), (sh, ch * cp, -ch * sp), (0, sp, cp)))

    def check_joints(self, joints):
        joints = np.asarray(joints, dtype=float)
        if joints.shape != (self.finger_count, 4) or not np.isfinite(joints).all():
            raise ValueError(f"Нужны конечные углы формы ({self.finger_count}, 4).")
        return joints

    def joint_origins(self, joints):
        """Мировые центры: первые два шарнира CMC/MCP совпадают в основании."""
        joints = self.check_joints(joints)
        vectors = self.link_rotations(joints)[:, :, :, 1] * self.link_lengths[:, :, None]
        origins = np.repeat(self.base_positions[:, None, :], 4, axis=1)
        origins[:, 2] += vectors[:, 0]
        origins[:, 3] += vectors[:, :2].sum(axis=1)
        return origins

    def forward(self, joints):
        """FK: q → мировые центры четырёх сферических подушечек.

        Сначала складываем векторы звеньев в локальной системе пальца,
        затем поворачиваем основание матрицей B=Rz(heading)Rx(base_tilt).
        У большого пальца B наклоняет CMC-оси; flexion_sign=-1 позволяет
        положительным углам сгибать его навстречу остальным пальцам.
        """
        joints = self.check_joints(joints)
        vectors = self.link_rotations(joints)[:, :, :, 1] * self.link_lengths[:, :, None]
        return self.base_positions + vectors.sum(axis=1)

    def jacobian(self, joints, contact_offsets=None):
        """J[:, :, j] = axis_j × (point - origin_j), форма N×3×4.

        Скорость точки от вращения равна omega×r. Это даёт все столбцы J
        без численного дифференцирования. contact_offsets задаёт смещение
        от центра подушечки к поверхности: сила приложена именно там.
        """
        joints = self.check_joints(joints)
        points = self.forward(joints)
        if contact_offsets is not None:
            points = points + np.asarray(contact_offsets, dtype=float)
        origins = self.joint_origins(joints)
        axes = np.empty((self.finger_count, 4, 3))
        axes[:, 0] = self.base_rotations[:, :, 2]
        local_flex_axes = np.column_stack(
            (np.cos(joints[:, 0]), np.sin(joints[:, 0]), np.zeros(self.finger_count))
        )
        world_flex_axes = np.einsum("nij,nj->ni", self.base_rotations, local_flex_axes)
        axes[:, 1:] = (world_flex_axes * self.flexion_signs[:, None])[:, None, :]
        return np.cross(axes, points[:, None, :] - origins).transpose(0, 2, 1)

    def link_rotations(self, joints):
        """B Rz(q0) Rx(sign*cumsum(flex)): ориентации всех 3 костей каждого пальца."""
        joints = self.check_joints(joints)
        result = np.empty((self.finger_count, 3, 3, 3))
        for index, q in enumerate(joints):
            for segment, pitch in enumerate(np.cumsum(q[1:])):
                result[index, segment] = self.base_rotations[index] @ self._rotation(
                    q[0], self.flexion_signs[index] * pitch
                )
        return result

    def distal_rotations(self, joints):
        """Ориентации кончиков; локальная +Z — видимая контактная сторона подушечки."""
        return self.link_rotations(joints)[:, -1]

    def pad_normals(self, joints):
        """Нормаль зелёной подушечки. Для захвата она направлена внутрь, к кубу."""
        return self.distal_rotations(joints)[:, :, 2]

    def solve(self, targets, distal_pitch=None):
        """Аналитическая IK с выбором суммарного сгибания последней фаланги.

        Четыре DOF задают три координаты, поэтому одно условие выбираем сами:
        pitch=q1+q2+q3. После вычитания последней фаланги остаётся задача 2R,
        решаемая теоремой косинусов. Сначала переводим цель обратной матрицей
        основания B.T: наклон CMC не требует численной оптимизации. У thumb
        выбираем отрицательную геометрическую ветвь локтя, но возвращаем
        положительные анатомические углы с учётом flexion_sign=-1.
        """
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (self.finger_count, 3) or not np.isfinite(targets).all():
            raise ValueError(f"Цели должны иметь форму ({self.finger_count}, 3).")
        pitches = (
            self.preferred_pitch.copy()
            if distal_pitch is None
            else np.broadcast_to(np.asarray(distal_pitch, dtype=float), (self.finger_count,)).copy()
        )
        result = np.empty((self.finger_count, 4))
        reach = np.zeros(self.finger_count, dtype=bool)
        for index in range(self.finger_count):
            delta = self.base_rotations[index].T @ (targets[index] - self.base_positions[index])
            l1, l2, l3 = self.link_lengths[index]
            heading = math.atan2(-delta[0], delta[1])
            q0 = float(wrap_angle(heading))
            radial = float(np.linalg.norm(delta[:2]))
            sign = self.flexion_signs[index]
            p = sign * pitches[index]
            wrist_r = radial - l3 * math.cos(p)
            wrist_z = delta[2] - l3 * math.sin(p)
            cosine = (wrist_r**2 + wrist_z**2 - l1**2 - l2**2) / (2 * l1 * l2)
            q2 = sign * math.acos(float(np.clip(cosine, -1.0, 1.0)))
            q1 = math.atan2(wrist_z, wrist_r) - math.atan2(
                l2 * math.sin(q2), l1 + l2 * math.cos(q2)
            )
            q3 = p - q1 - q2
            raw = np.array((q0, sign * q1, sign * q2, sign * q3))
            result[index] = np.clip(
                raw, self.joint_limits[index, :, 0], self.joint_limits[index, :, 1]
            )
            reach[index] = abs(cosine) <= 1 + 1e-8 and np.max(np.abs(result[index] - raw)) < 1e-8
        return IKResult(result, targets.copy(), self.forward(result), reach, pitches)

    def inverse(self, targets, distal_pitch=None):
        return self.solve(targets, distal_pitch).joint_positions
