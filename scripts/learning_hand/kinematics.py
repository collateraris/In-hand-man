"""Геометрия учебной кисти: три плоских пальца, по два вращательных сустава.

Этот модуль ничего не знает об Isaac Sim. Здесь только геометрия в метрах и
радианах, поэтому формулы удобно проверять отдельно от симулятора.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Привести разность углов к [-pi, pi), то есть выбрать короткий поворот."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class IKResult:
    joint_positions: np.ndarray
    requested_targets: np.ndarray
    solved_targets: np.ndarray
    reachable: np.ndarray


class PlanarHandKinematics:
    """Прямая и обратная кинематика N независимых пальцев 2R.

    Пальцы закреплены по окружности вокруг ладони. При q0=q1=0 каждый
    палец выпрямлен к центру ладони. Положительные углы вращают звенья
    против часовой стрелки, если смотреть сверху вдоль оси -Z.
    """

    def __init__(
        self,
        base_radius: float = 0.12,
        link_lengths: tuple[float, float] = (0.065, 0.06),
        finger_count: int = 3,
        joint_limits: tuple[tuple[float, float], tuple[float, float]] = (
            (-2.4, 2.4),
            (0.15, 2.8),
        ),
    ):
        if finger_count < 2 or base_radius <= 0 or min(link_lengths) <= 0:
            raise ValueError("Положительные длины и минимум два пальца обязательны.")
        self.base_radius = float(base_radius)
        self.link_lengths = tuple(float(length) for length in link_lengths)
        self.finger_count = int(finger_count)
        self.joint_limits = np.asarray(joint_limits, dtype=float)
        if self.joint_limits.shape != (2, 2) or np.any(
            self.joint_limits[:, 0] >= self.joint_limits[:, 1]
        ):
            raise ValueError("Для двух суставов нужны допустимые пары (нижний, верхний) пределы.")

        self.base_angles = np.arange(self.finger_count) * (2.0 * math.pi / self.finger_count)
        self.base_positions = self.base_radius * np.column_stack(
            (np.cos(self.base_angles), np.sin(self.base_angles))
        )
        self.base_headings = self.base_angles + math.pi
        self.joint_names = tuple(
            f"finger_{finger}_joint_{joint}"
            for finger in range(self.finger_count)
            for joint in range(2)
        )

    def _check_joints(self, joints: np.ndarray) -> np.ndarray:
        values = np.asarray(joints, dtype=float)
        if values.shape != (self.finger_count, 2) or not np.isfinite(values).all():
            raise ValueError(
                f"Суставы должны иметь форму ({self.finger_count}, 2) и конечные значения."
            )
        return values

    def forward(self, joints: np.ndarray) -> np.ndarray:
        """FK: углы суставов → координаты центров кончиков пальцев в мировой XY."""
        joints = self._check_joints(joints)
        first_angle = self.base_headings + joints[:, 0]
        second_angle = first_angle + joints[:, 1]
        first_direction = np.column_stack((np.cos(first_angle), np.sin(first_angle)))
        second_direction = np.column_stack((np.cos(second_angle), np.sin(second_angle)))
        l1, l2 = self.link_lengths
        # Конец цепочки = база + вектор первого звена + вектор второго звена.
        return self.base_positions + l1 * first_direction + l2 * second_direction

    def solve(self, targets: np.ndarray) -> IKResult:
        """IK с явной проверкой достижимости и ограничением физических суставов.

        У двухзвенного пальца обычно две конфигурации для одной точки: локоть
        слева или справа. Мы всегда выбираем положительный q1, чтобы пальцы
        изгибались одинаково и не перескакивали между решениями.
        """
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (self.finger_count, 2) or not np.isfinite(targets).all():
            raise ValueError(
                f"Цели должны иметь форму ({self.finger_count}, 2) и конечные значения."
            )
        delta = targets - self.base_positions
        l1, l2 = self.link_lengths
        distance_squared = np.sum(delta * delta, axis=1)

        # Теорема косинусов для треугольника из L1, L2 и расстояния до цели:
        # r² = L1² + L2² + 2*L1*L2*cos(q1).
        cosine = (distance_squared - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
        geometric_reachable = (cosine >= -1.0 - 1e-9) & (cosine <= 1.0 + 1e-9)
        q1 = np.arccos(np.clip(cosine, -1.0, 1.0))
        direction_to_target = np.arctan2(delta[:, 1], delta[:, 0])
        elbow_correction = np.arctan2(l2 * np.sin(q1), l1 + l2 * np.cos(q1))
        q0 = wrap_angle(direction_to_target - self.base_headings - elbow_correction)
        raw_joints = np.column_stack((q0, q1))

        # Даже геометрически достижимую точку может запрещать механический упор.
        # Вместо NaN или «магического» переноса кончика выдаём ближайшие углы
        # внутри ограничений и честно возвращаем reachable=False.
        joints = np.clip(raw_joints, self.joint_limits[:, 0], self.joint_limits[:, 1])
        within_limits = np.all(np.abs(joints - raw_joints) <= 1e-9, axis=1)
        return IKResult(
            joint_positions=joints,
            requested_targets=targets.copy(),
            solved_targets=self.forward(joints),
            reachable=geometric_reachable & within_limits,
        )

    def inverse(self, targets: np.ndarray) -> np.ndarray:
        """Укороченный интерфейс IK, если нужны только массивы целевых углов."""
        return self.solve(targets).joint_positions

    def jacobian(self, joints: np.ndarray) -> np.ndarray:
        """J = d(x,y)/d(q0,q1), форма (число пальцев, 2, 2).

        При малых изменениях dx ≈ J*dq. Это пригодится для следующего урока:
        управление скоростью кончика или преобразование силы через tau=J.T*F.
        Сейчас контроллер использует аналитическую IK, поэтому J не скрыт
        внутри готового оптимизатора и его можно изучать независимо.
        """
        joints = self._check_joints(joints)
        a = self.base_headings + joints[:, 0]
        b = a + joints[:, 1]
        l1, l2 = self.link_lengths
        result = np.empty((self.finger_count, 2, 2), dtype=float)
        result[:, 0, 0] = -l1 * np.sin(a) - l2 * np.sin(b)
        result[:, 1, 0] = l1 * np.cos(a) + l2 * np.cos(b)
        result[:, 0, 1] = -l2 * np.sin(b)
        result[:, 1, 1] = l2 * np.cos(b)
        return result
