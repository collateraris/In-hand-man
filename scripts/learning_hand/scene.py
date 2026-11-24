"""Учебная кисть из USD-примитивов: геометрия, массы, суставы и материалы.

Импортировать этот модуль нужно ПОСЛЕ создания ``SimulationApp``: классы pxr
и PhysX становятся доступны после запуска расширений Isaac Sim.
Здесь нет готовой модели робота, USD-ссылок, URDF или обученных весов.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade


@dataclass(frozen=True)
class SceneHandles:
    """Пути в USD нужны runner для обёрток SingleArticulation/SingleRigidPrim."""

    robot_prim_path: str
    cube_prim_path: str
    target_prim_path: str
    joint_names: tuple[str, ...]
    fingertip_paths: tuple[str, ...]
    finger_body_paths: tuple[str, ...]
    body_paths: tuple[str, ...]
    cube_initial_position: tuple[float, float, float]
    cube_initial_orientation: tuple[float, float, float, float]

    @property
    def fingertip_body_paths(self) -> tuple[str, ...]:
        """Тела link_1 включают и вторую фалангу, и её сферическую подушечку."""
        return self.finger_body_paths


def _yaw_quaternion(angle: float) -> Gf.Quatf:
    """В коде углы в радианах; USD quaternion имеет порядок (w, x, y, z)."""
    return Gf.Quatf(math.cos(angle / 2), Gf.Vec3f(0, 0, math.sin(angle / 2)))


def _pose(prim, position, yaw: float = 0.0):
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    xform.AddOrientOp().Set(_yaw_quaternion(yaw))


def _material(stage, name: str, color, friction: float | None = None, combine="average"):
    material = UsdShade.Material.Define(stage, f"/World/Materials/{name}")
    shader = UsdShade.Shader.Define(stage, f"{material.GetPath()}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if friction is not None:
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(friction)
        physics.CreateDynamicFrictionAttr(friction)
        physics.CreateRestitutionAttr(0.0)
        # Контакт использует материалы ОБОИХ тел. min на ладони даёт низкое
        # трение опоры, max на подушечках — высокое трение захвата.
        material_physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        material_physx.CreateFrictionCombineModeAttr(combine)
    return material


def _bind(prim, material, collision=False):
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(material)
    if collision:
        binding.Bind(material, materialPurpose="physics")
        UsdPhysics.CollisionAPI.Apply(prim)
        # Стандартные большие отступы плохо подходят для сантиметровой кисти.
        # Малый contactOffset создаёт контакт около настоящей поверхности.
        collision_physx = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision_physx.CreateContactOffsetAttr(0.001)
        collision_physx.CreateRestOffsetAttr(0.0)


def _box(stage, path: str, size, position, material, collision=False, yaw=0.0):
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.0)
    _pose(box.GetPrim(), position, yaw)
    UsdGeom.Xformable(box).AddScaleOp().Set(Gf.Vec3f(*size))
    _bind(box.GetPrim(), material, collision)
    return box.GetPrim()


def _sphere(stage, path: str, radius: float, position, material, collision=False):
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(radius)
    _pose(sphere.GetPrim(), position)
    _bind(sphere.GetPrim(), material, collision)
    return sphere.GetPrim()


def _body(stage, path: str, position, yaw: float, mass: float):
    body = UsdGeom.Xform.Define(stage, path).GetPrim()
    _pose(body, position, yaw)
    # Xform сам по себе — только система координат. RigidBodyAPI делает
    # из него динамическое тело, а CollisionAPI на дочерних формах — контакты.
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
    rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
    rigid.CreateLinearDampingAttr(0.02)
    rigid.CreateAngularDampingAttr(0.02)
    rigid.CreateMaxDepenetrationVelocityAttr(1.0)
    return body


def _revolute(stage, path, parent, child, parent_position, parent_yaw, limits, initial, cfg):
    """Один шарнир соединяет две системы координат, а не две поверхности."""
    joint = UsdPhysics.RevoluteJoint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(parent)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(child)])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*parent_position))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot0Attr(_yaw_quaternion(parent_yaw))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
    # Все оси Z вертикальны: фаланги вращаются в плоскости XY.
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(math.degrees(limits[0]))
    joint.CreateUpperLimitAttr(math.degrees(limits[1]))
    # USD хранит угловые пределы, начальное состояние и targetPosition
    # в ГРАДУСАХ. Высокоуровневый ArticulationAction использует РАДИАНЫ.
    state = PhysxSchema.JointStateAPI.Apply(joint.GetPrim(), "angular")
    state.CreatePositionAttr(math.degrees(initial))
    state.CreateVelocityAttr(0.0)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    # В конфиге PD-коэффициенты заданы на РАДИАН, как в tau=kp*dq-kd*qdot.
    # Angular DriveAPI в USD хранит их на ГРАДУС. Например 5 Н·м/рад →
    # 5*pi/180 Н·м/град. Без этого преобразования привод жёстче в 57.3 раза.
    radians_per_degree = math.pi / 180.0
    drive.CreateStiffnessAttr(cfg.joint_stiffness * radians_per_degree)
    drive.CreateDampingAttr(cfg.joint_damping * radians_per_degree)
    drive.CreateMaxForceAttr(cfg.joint_max_force)
    drive.CreateTargetPositionAttr(math.degrees(initial))
    return joint


def _paint_cube(stage, body_path, size, materials, arrow_material):
    """Шесть цветных граней и стрелка помогают заметить поворот вокруг Z.

    Эти тонкие пластинки НЕ имеют CollisionAPI: физическая форма куба
    остаётся одной коробкой, без лишних рёбер и составных столкновений.
    """
    half = size / 2
    plate = 0.00015
    for axis in range(3):
        for sign in (-1, 1):
            position = [0.0, 0.0, 0.0]
            position[axis] = sign * (half + plate / 2)
            dimensions = [0.97 * size] * 3
            dimensions[axis] = plate
            _box(
                stage,
                f"{body_path}/face_{axis}_{'p' if sign > 0 else 'n'}",
                dimensions,
                position,
                materials[2 * axis + (sign > 0)],
            )
    # Стрелка смотрит вдоль локальной +X куба. Она вращается вместе с телом.
    height = half + plate * 2
    _box(
        stage,
        f"{body_path}/arrow_stem",
        (size * 0.55, size * 0.06, plate),
        (-size * 0.04, 0, height),
        arrow_material,
    )
    for sign in (-1, 1):
        _box(
            stage,
            f"{body_path}/arrow_wing_{'p' if sign > 0 else 'n'}",
            (size * 0.23, size * 0.06, plate),
            (size * 0.15, sign * size * 0.055, height),
            arrow_material,
            yaw=-sign * math.pi / 4,
        )


def create_scene(cfg, stage: Usd.Stage) -> SceneHandles:
    """Создать сцену и вернуть имена объектов; управление находится в runner.

    Единицы: метры, килограммы, секунды, радианы в Python. Ладонь поддерживает
    вес куба, пальцы переориентируют его в её плоскости: это упрощённая
    in-hand задача вокруг одной оси, удобная для изучения кинематики.
    """
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Materials")
    floor = _material(stage, "floor", (0.12, 0.15, 0.20), 0.6)
    palm_material = _material(stage, "palm", (0.17, 0.23, 0.31), cfg.palm_friction, "min")
    link_material = _material(stage, "links", (0.84, 0.86, 0.90), 0.3, "min")
    tip_material = _material(stage, "pads", (0.02, 0.62, 0.96), cfg.tip_friction, "max")
    cube_material = _material(stage, "cube", (0.07, 0.08, 0.10), cfg.cube_friction)
    arrow_material = _material(stage, "arrow", (0.035, 0.04, 0.055))
    face_colors = (
        (0.92, 0.17, 0.16),
        (0.06, 0.64, 0.95),
        (0.1, 0.81, 0.39),
        (1.0, 0.62, 0.07),
        (0.67, 0.28, 0.93),
        (0.97, 0.92, 0.65),
    )
    faces = [_material(stage, f"face_{i}", color) for i, color in enumerate(face_colors)]
    _box(stage, "/World/Floor", (2, 2, 0.02), (0, 0, -0.01), floor, collision=True)

    hand_path = "/World/LearningHand"
    hand = UsdGeom.Xform.Define(stage, hand_path).GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(hand)
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(hand)
    articulation.CreateEnabledSelfCollisionsAttr(False)
    articulation.CreateSolverPositionIterationCountAttr(16)
    articulation.CreateSolverVelocityIterationCountAttr(4)
    UsdGeom.Scope.Define(stage, f"{hand_path}/joints")
    palm_center_z = cfg.palm_top_z - cfg.palm_size[2] / 2
    palm_path = f"{hand_path}/palm"
    _body(stage, palm_path, (0, 0, palm_center_z), 0, cfg.palm_mass)
    _box(stage, f"{palm_path}/collider", cfg.palm_size, (0, 0, 0), palm_material, True)
    # FixedJoint к миру означает неподвижную кисть. Остальные тела при этом
    # остаются настоящими динамическими звеньями, связанными шарнирами.
    fixed = UsdPhysics.FixedJoint.Define(stage, f"{hand_path}/joints/fixed_base")
    fixed.CreateBody1Rel().SetTargets([Sdf.Path(palm_path)])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(0, 0, palm_center_z))
    fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    fixed.CreateLocalRot0Attr(Gf.Quatf(1.0))
    fixed.CreateLocalRot1Attr(Gf.Quatf(1.0))
    _box(
        stage,
        "/World/Pedestal",
        (0.11, 0.11, cfg.palm_top_z - cfg.palm_size[2]),
        (0, 0, (cfg.palm_top_z - cfg.palm_size[2]) / 2),
        palm_material,
    )

    joint_names, tips, tip_bodies, bodies = [], [], [], [palm_path]
    l1, l2 = cfg.link_lengths
    q0, q1 = cfg.initial_joint_angles
    for index in range(cfg.finger_count):
        angle = 2 * math.pi * index / cfg.finger_count
        phi = angle + math.pi
        base = (cfg.base_radius * math.cos(angle), cfg.base_radius * math.sin(angle), cfg.finger_z)
        elbow = (base[0] + l1 * math.cos(phi + q0), base[1] + l1 * math.sin(phi + q0), cfg.finger_z)
        first_path = f"{hand_path}/finger_{index}_link_0"
        second_path = f"{hand_path}/finger_{index}_link_1"
        _body(stage, first_path, base, phi + q0, cfg.link_mass)
        _body(stage, second_path, elbow, phi + q0 + q1, cfg.link_mass)
        for body_path, length in ((first_path, l1), (second_path, l2)):
            _box(
                stage,
                f"{body_path}/collider",
                (length, cfg.link_width, cfg.link_height),
                (length / 2, 0, 0),
                link_material,
                True,
            )
        # Sphere принадлежит второму телу, это не отдельный шарнир/rigid body.
        tip_path = f"{second_path}/pad"
        _sphere(stage, tip_path, cfg.tip_radius, (l2, 0, 0), tip_material, True)
        for number, parent, child, offset, local_yaw, initial in (
            (0, palm_path, first_path, (base[0], base[1], cfg.finger_z - palm_center_z), phi, q0),
            (1, first_path, second_path, (l1, 0, 0), 0, q1),
        ):
            name = f"finger_{index}_joint_{number}"
            _revolute(
                stage,
                f"{hand_path}/joints/{name}",
                parent,
                child,
                offset,
                local_yaw,
                cfg.joint_limits[number],
                initial,
                cfg,
            )
            joint_names.append(name)
        tips.append(tip_path)
        tip_bodies.append(second_path)
        bodies.extend((first_path, second_path))

    cube_path = "/World/Cube"
    cube_position = (0.0, 0.0, cfg.palm_top_z + cfg.cube_size / 2 + 0.001)
    _body(stage, cube_path, cube_position, 0.0, cfg.cube_mass)
    cube_physx = PhysxSchema.PhysxRigidBodyAPI(stage.GetPrimAtPath(cube_path))
    cube_physx.CreateSolverPositionIterationCountAttr(16)
    cube_physx.CreateSolverVelocityIterationCountAttr(4)
    _box(stage, f"{cube_path}/collider", (cfg.cube_size,) * 3, (0, 0, 0), cube_material, True)
    _paint_cube(stage, cube_path, cfg.cube_size, faces, arrow_material)

    # Целевой куб — только образец ориентации. Без RigidBody/CollisionAPI он
    # не оказывает сил. Поворачивать этот маркер контроллеру разрешено.
    target_path = "/World/Target"
    target = UsdGeom.Xform.Define(stage, target_path)
    target.AddTranslateOp().Set(Gf.Vec3d(0.23, 0, cube_position[2] + 0.025))
    target.AddRotateZOp().Set(0.0)
    _box(stage, f"{target_path}/base", (cfg.cube_size,) * 3, (0, 0, 0), cube_material)
    _paint_cube(stage, target_path, cfg.cube_size, faces, arrow_material)
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(1800)
    light.CreateColorAttr(Gf.Vec3f(0.91, 0.95, 1.0))
    return SceneHandles(
        hand_path,
        cube_path,
        target_path,
        tuple(joint_names),
        tuple(tips),
        tuple(tip_bodies),
        tuple(bodies),
        cube_position,
        (1.0, 0.0, 0.0, 0.0),
    )
