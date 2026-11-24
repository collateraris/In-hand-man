"""Геометрия собственной антропоморфной кисти и параметры эксперимента.

Все размеры — метры, массы — килограммы, углы — радианы, время — секунды.
Модель создаётся из примитивов при запуске; готовых USD/URDF кистей здесь нет.
Начните эксперименты с сил сжатия и небольших целевых углов. После изменения
геометрии перезапускайте сцену: длины тел и положения суставов задаются один раз.
"""

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FingerConfig:
    """Один палец: отведение q0 и три последовательных сгибания q1/q2/q3.

    Нулевой палец вытянут вдоль своей локальной +Y. Сначала основание задаёт
    B=Rz(base_heading)Rx(base_tilt), затем суставы — Rz(q0)Rx(sign*Σqflex).
    У большого пальца две косые оси CMC противопоставляют подушечку остальным;
    его три звена — пястная кость и две фаланги, суставы — CMC/CMC/MCP/IP.
    """

    name: str
    base_position: tuple[float, float, float]
    base_heading: float
    link_lengths: tuple[float, float, float]
    joint_limits: tuple[tuple[float, float], ...]
    initial_joint_angles: tuple[float, float, float, float]
    # Наклон седловидного основания и направление положительного сгибания.
    # Нули сохраняют прежнюю плоскую систему остальных трёх пальцев.
    base_tilt: float = 0.0
    flexion_sign: float = 1.0


def _default_fingers() -> tuple[FingerConfig, ...]:
    # Небольшое разгибание q1 вниз необходимо, чтобы контакт оставался
    # достижимым при изменении yaw куба в пределах ±10°.
    fore_limits = ((-0.4, 0.4), (-0.5, 1.6), (0.0, 1.8), (0.0, 1.8))
    fingers = tuple(
        FingerConfig(
            name, (x, 0.04, 0.462), 0.0, (0.045, 0.032, 0.025), fore_limits, (0.0, 0.0, 0.0, 0.0)
        )
        for name, x in (("index", -0.025), ("middle", 0.0), ("ring", 0.025))
    )
    # Большой палец начинается у бокового запястного края. Косые оси CMC
    # отводят его из ладони и затем разворачивают подушечку к трём пальцам.
    # Это механическая учебная аппроксимация седловидного сустава, а не
    # анатомически точный CAD. Пястная кость длиннее двух следующих фаланг.
    # Смещение Y и наклон 110° подобраны с SAT-проверкой ВСЕХ звеньев: иначе
    # пястная/проксимальная кость могла бы проходить сквозь ладонь или безымянный.
    thumb = FingerConfig(
        "thumb",
        (0.057, -0.020, 0.459),
        math.pi / 2,
        (0.050, 0.032, 0.025),
        # Умеренные механические пределы этой собственной конструкции:
        # CMC-отведение, CMC-сгибание, MCP, IP. Это не клинические нормы ROM.
        # Они включают раскрытие, подготовку захвата и все опорные позы ±10°.
        ((-1.65, -0.35), (-0.25, 1.0), (0.0, 1.4), (0.0, 1.4)),
        (-0.55, 0.0, 0.0, 0.0),
        base_tilt=math.radians(110),
        flexion_sign=-1.0,
    )
    return (*fingers, thumb)


@dataclass(frozen=True)
class HandConfig:
    fingers: tuple[FingerConfig, ...] = field(default_factory=_default_fingers)
    palm_size: tuple[float, float, float] = (0.09, 0.10, 0.026)
    palm_top_z: float = 0.45
    # Средняя и дистальная фаланги сужаются. Иначе толстая коробка могла бы
    # упереться в куб раньше сферической подушечки, хотя IK её центра верна.
    link_widths: tuple[float, float, float] = (0.017, 0.012, 0.010)
    link_heights: tuple[float, float, float] = (0.016, 0.010, 0.010)
    tip_radius: float = 0.008
    palm_mass: float = 0.18
    knuckle_mass: float = 0.012
    link_mass: float = 0.018
    cube_size: float = 0.045
    cube_mass: float = 0.035
    # При Y=.094 пальцы с данными длинами могли дотянуться только кончиком,
    # но не обхватить куб без проникновения остальных фаланг. Y=.080 оставляет
    # место для настоящего сгиба, что проверяет тест полных коллайдеров.
    cube_center_y: float = 0.080
    target_position: tuple[float, float, float] = (0.17, 0.08, 0.53)

    tip_friction: float = 1.5
    palm_friction: float = 0.7
    cube_friction: float = 1.0

    # Физический привод: tau = Kp*(q_target-q) - Kd*q_velocity, с ограничением
    # момента. Драйв задаёт усилие, а не телепортирует сустав в целевой угол.
    joint_stiffness: float = 3.0
    joint_damping: float = 0.1
    joint_max_force: float = 0.3
    # Учебная замена моторной компенсации веса звеньев: тяжесть выключена
    # только у робота. У КУБА тяжесть включена, его удерживают реальные контакты.
    # Следующий шаг обучения — включить вес робота и вычислять tau_gravity(q).
    robot_gravity_compensation: bool = True
    # Несоседние звенья физически сталкиваются: ручной режим не проводит
    # большой палец сквозь ладонь. Соседние тела разделяют шарнир и исключены.
    self_collisions: bool = True

    physics_dt: float = 1.0 / 240.0
    control_decimation: int = 4
    target_degrees: float = 0.0
    angle_limit_degrees: float = 10.0
    grip_force: float = 0.10
    # Мягкая пружина к однажды найденной позе захвата не даёт лишним
    # степеням свободы опускаться под весом куба в силовом режиме.
    posture_stiffness: float = 0.25
    max_posture_torque: float = 0.03
    # Скорость запланированного поворота опорной IK-позы. Это команда
    # пальцам вокруг исходного центра, не изменение позы самого куба.
    posture_yaw_rate_degrees: float = 2.0
    yaw_stiffness: float = 0.03
    yaw_damping: float = 0.003
    max_object_torque: float = 0.002
    min_contact_force: float = 0.02

    @property
    def finger_count(self) -> int:
        return len(self.fingers)

    @property
    def link_width(self) -> float:
        """Ширина первой фаланги; совместимость с общими помощниками сцены."""
        return self.link_widths[0]

    @property
    def link_height(self) -> float:
        return self.link_heights[0]

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.control_decimation

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(
            f"{finger.name}_joint_{joint}" for finger in self.fingers for joint in range(4)
        )

    @property
    def cube_initial_position(self) -> tuple[float, float, float]:
        # В начале куб опирается на верхние поверхности открытых фаланг,
        # которые находятся перед ладонью, а не на отдельный невидимый стол.
        support_z = self.fingers[0].base_position[2] + self.link_height / 2
        return (0.0, self.cube_center_y, support_z + self.cube_size / 2)

    def validate(self) -> None:
        if self.finger_count != 4:
            raise ValueError("У этой учебной кисти ровно четыре пальца.")
        for name in (
            "link_width",
            "link_height",
            "tip_radius",
            "cube_size",
            "cube_mass",
            "link_mass",
            "knuckle_mass",
            "palm_mass",
            "physics_dt",
            "joint_stiffness",
            "joint_damping",
            "joint_max_force",
            "max_posture_torque",
            "posture_yaw_rate_degrees",
            "tip_friction",
            "palm_friction",
            "cube_friction",
            "grip_force",
            "angle_limit_degrees",
            "min_contact_force",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} должен быть конечным и положительным.")
        # Ноль полезен для учебного сравнения: без пружины позы пальцы могут
        # проседать под нагрузкой. Отрицательная жёсткость была бы не пружиной,
        # а неустойчивой положительной обратной связью.
        if not math.isfinite(self.posture_stiffness) or self.posture_stiffness < 0:
            raise ValueError("posture_stiffness должен быть конечным и неотрицательным.")
        if (
            not math.isfinite(self.target_degrees)
            or abs(self.target_degrees) > self.angle_limit_degrees
        ):
            raise ValueError("target_degrees должен быть конечным и внутри ±angle_limit_degrees.")
        if self.control_decimation < 1:
            raise ValueError("control_decimation должен быть не меньше 1.")
        for dimensions in (self.link_widths, self.link_heights):
            if len(dimensions) != 3 or min(dimensions) <= 0:
                raise ValueError("Для трёх фаланг нужны три положительные ширины и высоты.")
        for finger in self.fingers:
            if not math.isfinite(finger.base_tilt) or finger.flexion_sign not in (-1.0, 1.0):
                raise ValueError(f"У {finger.name} нужен конечный наклон и flexion_sign=±1.")
            if len(finger.link_lengths) != 3 or min(finger.link_lengths) <= 0:
                raise ValueError(f"У {finger.name} нужны три положительные длины фаланг.")
            if len(finger.joint_limits) != 4 or len(finger.initial_joint_angles) != 4:
                raise ValueError(f"У {finger.name} нужны четыре сустава.")
            for angle, (lower, upper) in zip(finger.initial_joint_angles, finger.joint_limits):
                if not lower <= angle <= upper or lower >= upper:
                    raise ValueError(f"Начальные углы {finger.name} должны быть внутри пределов.")


# Имя подчёркивает, что это новый эксперимент; HandConfig оставлен коротким
# для единообразного чтения остальных модулей проекта.
AnthroHandConfig = HandConfig
