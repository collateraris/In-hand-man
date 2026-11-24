"""Параметры эксперимента. Начните изучение проекта с этого файла.

Здесь все длины заданы в метрах, массы — в килограммах, время — в секундах,
углы — в радианах. В интерфейсе углы показаны в градусах для удобства.
После изменения геометрии перезапустите демо: положение суставов и форма
коллайдеров задаются при построении USD-сцены.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HandConfig:
    # Три одинаковых пальца расставлены через 120° вокруг центра ладони.
    # У каждого пальца два поворотных сустава с вертикальными осями Z.
    finger_count: int = 3
    base_radius: float = 0.12
    link_lengths: tuple[float, float] = (0.065, 0.060)
    # Узкие фаланги дают зазор у углов куба при повороте; подушечки шире.
    link_width: float = 0.008
    link_height: float = 0.018
    tip_radius: float = 0.009
    joint_limits: tuple[tuple[float, float], tuple[float, float]] = (
        (-2.4, 2.4),
        (0.15, 2.8),
    )
    initial_joint_angles: tuple[float, float] = (-1.1, 2.2)

    # Верхняя плоскость ладони поддерживает куб против силы тяжести.
    # Поэтому первый эксперимент решает поворот yaw, а не свободное вращение
    # объекта по трём осям. Это упрощение делает контакты и ИК понятнее.
    palm_size: tuple[float, float, float] = (0.28, 0.28, 0.022)
    palm_top_z: float = 0.45
    finger_z: float = 0.475
    palm_mass: float = 0.5
    link_mass: float = 0.025
    cube_size: float = 0.05
    cube_mass: float = 0.04

    # Трение безразмерно. Большое трение подушечек помогает вести куб,
    # а меньшее трение ладони позволяет кубу скользить при повороте.
    tip_friction: float = 1.5
    # Скользкая опора — намеренное упрощение первого опыта. Поставьте 0.25,
    # чтобы увидеть, как ограниченный момент перестаёт преодолевать трение.
    palm_friction: float = 0.02
    cube_friction: float = 1.0

    # Позиционный привод приближённо реализует PD-закон:
    # torque = stiffness * (q_target - q) - damping * q_velocity.
    # Момент ограничен joint_max_force; целевой угол НЕ телепортирует звено.
    # Слишком жёсткие приводы при крупном dt могут раскачивать контакты.
    joint_stiffness: float = 5.0
    joint_damping: float = 0.12
    joint_max_force: float = 0.4

    # Физика выполняется чаще контроллера: четыре физических подшага на одно
    # решение ИК. Это даёт контактному решателю время обработать столкновения.
    physics_dt: float = 1.0 / 240.0
    control_decimation: int = 4
    target_degrees: float = 45.0
    grip_penetration: float = 0.001
    # Сбалансированный контроллер задаёт приблизительную силу сжатия, Н,
    # а не одинаковое геометрическое смещение разных пальцев.
    grip_force: float = 0.15
    yaw_stiffness: float = 0.05
    yaw_damping: float = 0.003
    max_object_torque: float = 0.006
    angle_limit_degrees: float = 45.0

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.control_decimation

    def validate(self) -> None:
        """Поймать опечатки в настройках до запуска тяжёлого симулятора."""
        if self.finger_count != 3:
            raise ValueError("Для первого контроллера нужно ровно три пальца.")
        for name in (
            "base_radius",
            "link_width",
            "link_height",
            "tip_radius",
            "cube_size",
            "cube_mass",
            "link_mass",
            "physics_dt",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} должен быть положительным.")
        if any(length <= 0 for length in self.link_lengths):
            raise ValueError("Длины фаланг должны быть положительными.")
        if self.control_decimation < 1:
            raise ValueError("control_decimation должен быть не меньше 1.")
        if any(lower >= upper for lower, upper in self.joint_limits):
            raise ValueError("Нижний предел сустава должен быть меньше верхнего.")
        if not 0 <= self.grip_penetration < self.tip_radius / 2:
            raise ValueError("Начните с grip_penetration от 0 до половины радиуса подушечки.")
