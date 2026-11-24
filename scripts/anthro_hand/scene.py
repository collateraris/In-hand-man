"""Собственная кисть с тремя параллельными пальцами и противопоставленным большим.

Сходство с промышленной кистью задаёт компоновка, а не загруженная модель.
Все звенья — коробки, суставы — USD RevoluteJoint, кончики — сферы. Четыре
сустава каждого пальца имеют реальные ограничения и физические приводы.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Переиспользуем только собственные функции построения примитивов из первого
# урока. Этот импорт НЕ создаёт трёхпалую модель и не загружает готовых ассетов.
from learning_hand.scene import _body, _box, _material, _paint_cube, _sphere
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade


@dataclass(frozen=True)
class SceneHandles:
    robot_prim_path: str
    cube_prim_path: str
    target_prim_path: str
    joint_names: tuple[str, ...]
    fingertip_body_paths: tuple[str, ...]
    fingertip_paths: tuple[str, ...]
    body_paths: tuple[str, ...]
    cube_initial_position: tuple[float, float, float]
    cube_initial_orientation: tuple[float, float, float, float]
    finger_configs: tuple

    @property
    def finger_body_paths(self):
        return self.fingertip_body_paths


def _orientation(heading: float, flex: float = 0.0):
    """R = Rz(heading)*Rx(flex): сгибаем локальный +Y, затем ориентируем палец."""
    rz = Gf.Quatf(math.cos(heading / 2), Gf.Vec3f(0, 0, math.sin(heading / 2)))
    rx = Gf.Quatf(math.cos(flex / 2), Gf.Vec3f(math.sin(flex / 2), 0, 0))
    return rz * rx


def _finger_orientation(finger, abduction: float, flex: float = 0.0):
    """Косая база CMC и суставные углы применяются в одном порядке с FK/IK.

    B=Rz(heading)Rx(tilt), затем Rz(q0)Rx(sign*flex). У трёх пальцев tilt=0,
    sign=+1; у большого косая база разворачивает внутреннюю сторону +Z к ним.
    """
    base = _orientation(finger.base_heading, finger.base_tilt)
    return base * _orientation(abduction, finger.flexion_sign * flex)


def _robot_body(stage, path, position, orientation, mass, cfg):
    body = _body(stage, path, position, 0.0, mass)
    body.GetAttribute("xformOp:orient").Set(orientation)
    # Это приближение компенсации тяжести робота приводами. Свободный куб
    # не получает эту настройку: его падение и удержание остаются физическими.
    PhysxSchema.PhysxRigidBodyAPI(body).CreateDisableGravityAttr(cfg.robot_gravity_compensation)
    return body


def _cylinder(stage, path, position, radius, length, material, axis="X", collision=False):
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(length)
    cylinder.CreateAxisAttr(axis)
    cylinder.AddTranslateOp().Set(Gf.Vec3d(*position))
    from learning_hand.scene import _bind

    _bind(cylinder.GetPrim(), material, collision=collision)


def _joint(
    stage,
    path,
    parent_path,
    child_path,
    parent_offset,
    parent_rotation,
    axis,
    limits,
    initial_angle,
    cfg,
    child_rotation=None,
):
    joint = UsdPhysics.RevoluteJoint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(parent_path)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(child_path)])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*parent_offset))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot0Attr(parent_rotation)
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0) if child_rotation is None else child_rotation)
    joint.CreateAxisAttr(axis)
    # Соседние тела сходятся в одной оси и могут геометрически перекрываться
    # возле шарнира. Остальные пары защищены self_collisions артикуляции.
    joint.CreateCollisionEnabledAttr(False)
    joint.CreateLowerLimitAttr(math.degrees(limits[0]))
    joint.CreateUpperLimitAttr(math.degrees(limits[1]))
    state = PhysxSchema.JointStateAPI.Apply(joint.GetPrim(), "angular")
    state.CreatePositionAttr(math.degrees(initial_angle))
    state.CreateVelocityAttr(0.0)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    # USD задаёт угловые коэффициенты на градус, а конфиг — на радиан.
    # Момент maxForce уже задан в Н·м и не требует пересчёта.
    drive.CreateStiffnessAttr(cfg.joint_stiffness * math.pi / 180)
    drive.CreateDampingAttr(cfg.joint_damping * math.pi / 180)
    drive.CreateMaxForceAttr(cfg.joint_max_force)
    drive.CreateTargetPositionAttr(math.degrees(initial_angle))


def _pad_ribs(stage, body_path, length, width, height, material):
    """Зелёные полоски показывают внутреннюю контактную сторону фаланги."""
    count = 5
    for rib in range(count):
        y = length * (0.25 + 0.55 * (rib + 0.5) / count)
        _box(
            stage,
            f"{body_path}/grip_rib_{rib}",
            (width * 0.82, length * 0.55 / count * 0.75, 0.001),
            (0, y, height / 2 - 0.0004),
            material,
        )


def _thumb_pad_patch(stage, body_path, length, radius, material):
    """Овальная зелёная поверхность делает направление подушечки видимым.

    Контактная форма остаётся сферой. Эта тонкая сетка на её стороне +Z —
    только краска: она не добавляет скрытых физических упоров к захвату.
    """
    count = 32
    points = [Gf.Vec3f(0, length, radius + 0.0001)]
    for index in range(count):
        angle = 2 * math.pi * index / count
        x, y = radius * 0.80 * math.cos(angle), radius * 0.94 * math.sin(angle)
        z = math.sqrt(radius * radius - x * x - y * y) + 0.0001
        points.append(Gf.Vec3f(x, length + y, z))
    mesh = UsdGeom.Mesh.Define(stage, f"{body_path}/palmar_pad_surface")
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3] * count)
    mesh.CreateFaceVertexIndicesAttr(
        [value for index in range(count) for value in (0, index + 1, (index + 1) % count + 1)]
    )
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def create_scene(cfg, stage) -> SceneHandles:
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Materials")
    # diffuseColor задан в линейном пространстве: 0.4 при ярком Dome выглядел
    # почти белым. Более тёмный материал сохраняет серый корпус в RTX-рендере.
    gray = _material(stage, "anthro_gray", (0.18, 0.20, 0.22), cfg.palm_friction)
    dark = _material(stage, "anthro_dark", (0.025, 0.03, 0.035))
    pads = _material(stage, "anthro_pads", (0.015, 0.60, 0.006), cfg.tip_friction, "max")
    cube_material = _material(stage, "anthro_cube", (0.1, 0.1, 0.12), cfg.cube_friction)
    floor = _material(stage, "anthro_floor", (0.065, 0.07, 0.08), 0.6)
    _box(stage, "/World/Ground", (2, 2, 0.02), (0, 0, -0.01), floor, True)
    # Сетка тоже собственная геометрия: тонкие линии не участвуют в контактах.
    for index in range(-10, 11):
        coordinate = index * 0.1
        _box(
            stage, f"/World/Grid/x_{index + 10}", (2, 0.001, 0.0002), (0, coordinate, 0.0002), gray
        )
        _box(
            stage, f"/World/Grid/y_{index + 10}", (0.001, 2, 0.0002), (coordinate, 0, 0.0002), gray
        )

    root_path = "/World/AnthroHand"
    root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(root)
    # Физические коллайдеры защищают ладонь и несоседние звенья друг от друга.
    # Декоративные крышки/полоски не имеют CollisionAPI и здесь не участвуют.
    articulation.CreateEnabledSelfCollisionsAttr(cfg.self_collisions)
    articulation.CreateSolverPositionIterationCountAttr(16)
    articulation.CreateSolverVelocityIterationCountAttr(4)
    UsdGeom.Scope.Define(stage, f"{root_path}/joints")
    palm_path = f"{root_path}/palm"
    palm_z = cfg.palm_top_z - cfg.palm_size[2] / 2
    _robot_body(stage, palm_path, (0, 0, palm_z), Gf.Quatf(1.0), cfg.palm_mass, cfg)
    _box(stage, f"{palm_path}/collider", cfg.palm_size, (0, 0, 0), gray, True)
    # Визуальные панели и винты объясняют форму ладони; коллайдер остаётся
    # одной простой коробкой, а не десятками маленьких декоративных деталей.
    _box(
        stage,
        f"{palm_path}/top_panel",
        (0.075, 0.075, 0.001),
        (0, -0.005, cfg.palm_size[2] / 2 + 0.0002),
        gray,
    )
    for x in (-0.033, 0.033):
        for y in (-0.03, 0.022):
            _sphere(
                stage,
                f"{palm_path}/screw_{'p' if x > 0 else 'n'}_{'p' if y > 0 else 'n'}",
                0.0022,
                (x, y, cfg.palm_size[2] / 2 + 0.001),
                dark,
            )
    _cylinder(stage, f"{palm_path}/wrist", (0, -0.067, 0), 0.026, 0.06, gray, "Y")
    _cylinder(stage, f"{palm_path}/wrist_ring", (0, -0.093, 0), 0.028, 0.009, dark, "Y")
    fixed = UsdPhysics.FixedJoint.Define(stage, f"{root_path}/joints/fixed_wrist")
    fixed.CreateBody1Rel().SetTargets([Sdf.Path(palm_path)])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(0, 0, palm_z))
    fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    fixed.CreateLocalRot0Attr(Gf.Quatf(1.0))
    fixed.CreateLocalRot1Attr(Gf.Quatf(1.0))

    names, tips, distal_bodies, bodies = [], [], [], [palm_path]
    for finger in cfg.fingers:
        q = finger.initial_joint_angles
        knuckle_path = f"{root_path}/{finger.name}_knuckle"
        _robot_body(
            stage,
            knuckle_path,
            finger.base_position,
            _finger_orientation(finger, q[0]),
            cfg.knuckle_mass,
            cfg,
        )
        _cylinder(
            stage,
            f"{knuckle_path}/cover",
            (0, 0, 0),
            cfg.link_width * 0.52,
            cfg.link_height * 0.9,
            gray,
            "Z",
            collision=True,
        )
        # У q0 отдельное тело без длины: две оси CMC механически независимы.
        # Ось Z здесь ЛОКАЛЬНАЯ: у большого пальца основание косое.
        name = f"{finger.name}_joint_0"
        _joint(
            stage,
            f"{root_path}/joints/{name}",
            palm_path,
            knuckle_path,
            (finger.base_position[0], finger.base_position[1], finger.base_position[2] - palm_z),
            _orientation(finger.base_heading, finger.base_tilt),
            "Z",
            finger.joint_limits[0],
            q[0],
            cfg,
        )
        names.append(name)
        bodies.append(knuckle_path)
        parent = knuckle_path
        point = list(finger.base_position)
        cumulative_flex = 0.0
        # Разворот обоих суставных кадров на 180° вокруг Z меняет X на −X.
        # Так положительный native q большого пальца остаётся положительным
        # анатомическим сгибанием, без скрытого изменения знака в runner.
        flex_frame = Gf.Quatf(1.0) if finger.flexion_sign > 0 else _orientation(math.pi)
        for segment, length in enumerate(finger.link_lengths):
            width, height = cfg.link_widths[segment], cfg.link_heights[segment]
            cumulative_flex += q[segment + 1]
            path = f"{root_path}/{finger.name}_link_{segment}"
            orientation = _finger_orientation(finger, q[0], cumulative_flex)
            _robot_body(stage, path, point, orientation, cfg.link_mass, cfg)
            collider = _box(
                stage,
                f"{path}/collider",
                (width, length, height),
                (0, length / 2, 0),
                gray,
                True,
            )
            # Визуальный цвет и физическое трение — независимые свойства.
            # Контактный материал назначаем отдельно от серой краски корпуса.
            UsdShade.MaterialBindingAPI(collider).Bind(pads, materialPurpose="physics")
            # Пястная кость большого пальца не выглядит третьей фалангой:
            # зелёные контактные накладки остаются на его двух фалангах.
            rib_material = gray if finger.name == "thumb" and segment == 0 else pads
            _pad_ribs(stage, path, length, width, height, rib_material)
            _cylinder(
                stage,
                f"{path}/hinge",
                (0, 0, 0),
                height * 0.56,
                width * 1.07,
                gray,
            )
            name = f"{finger.name}_joint_{segment + 1}"
            offset = (0, 0, 0) if segment == 0 else (0, finger.link_lengths[segment - 1], 0)
            _joint(
                stage,
                f"{root_path}/joints/{name}",
                parent,
                path,
                offset,
                flex_frame,
                "X",
                finger.joint_limits[segment + 1],
                q[segment + 1],
                cfg,
                child_rotation=flex_frame,
            )
            names.append(name)
            bodies.append(path)
            # FK здесь нужна лишь для правильных исходных USD-поз. Во время
            # работы положения звеньев изменяет PhysX, не эта формула.
            extension = orientation.Transform(Gf.Vec3f(0, length, 0))
            point = [point[axis] + extension[axis] for axis in range(3)]
            parent = path
        tip_path = f"{parent}/pad"
        pad = _sphere(
            stage,
            tip_path,
            cfg.tip_radius,
            (0, finger.link_lengths[-1], 0),
            gray if finger.name == "thumb" else pads,
            True,
        )
        UsdShade.MaterialBindingAPI(pad).Bind(pads, materialPurpose="physics")
        if finger.name == "thumb":
            _thumb_pad_patch(stage, parent, finger.link_lengths[-1], cfg.tip_radius, pads)
        tips.append(tip_path)
        distal_bodies.append(parent)

    faces = [
        _material(stage, f"anthro_face_{index}", color)
        for index, color in enumerate(
            (
                (0.97, 0.1, 0.12),
                (0.04, 0.75, 0.97),
                (0.13, 0.89, 0.23),
                (0.98, 0.84, 0.05),
                (0.2, 0.35, 0.98),
                (0.95, 0.14, 0.025),
            )
        )
    ]
    cube_path = "/World/AnthroCube"
    _body(stage, cube_path, cfg.cube_initial_position, 0, cfg.cube_mass)
    PhysxSchema.PhysxRigidBodyAPI(stage.GetPrimAtPath(cube_path)).CreateDisableGravityAttr(False)
    _box(stage, f"{cube_path}/collider", (cfg.cube_size,) * 3, (0, 0, 0), cube_material, True)
    _paint_cube(stage, cube_path, cfg.cube_size, faces, dark)
    target_path = "/World/AnthroTarget"
    target = UsdGeom.Xform.Define(stage, target_path)
    target.AddTranslateOp().Set(Gf.Vec3d(*cfg.target_position))
    target.AddRotateZOp().Set(0)
    _box(stage, f"{target_path}/visual", (cfg.cube_size,) * 3, (0, 0, 0), cube_material)
    _paint_cube(stage, target_path, cfg.cube_size, faces, dark)
    light = UsdLux.DomeLight.Define(stage, "/World/AnthroLight")
    light.CreateIntensityAttr(800)
    light.CreateColorAttr(Gf.Vec3f(0.95, 0.96, 1.0))
    # Источник продолжает освещать сцену, но не рисует белое небо за полом.
    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    return SceneHandles(
        root_path,
        cube_path,
        target_path,
        tuple(names),
        tuple(distal_bodies),
        tuple(tips),
        tuple(bodies),
        cfg.cube_initial_position,
        (1.0, 0.0, 0.0, 0.0),
        cfg.fingers,
    )
