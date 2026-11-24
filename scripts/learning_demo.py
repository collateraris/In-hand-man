"""Учебная in-hand манипуляция с нуля в Isaac Sim.

Порядок чтения: config.py → scene.py → kinematics.py → controller.py → этот
файл. Здесь соединяем собственную механику и контроллер с физическим миром.
Готовые роботы, Isaac Lab и обученные политики для этой демо не нужны.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import sys
import time

from learning_hand.config import HandConfig


ROOT = Path(__file__).resolve().parents[1]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--steps", type=int, default=0, help="0 = работать до нажатия кнопки завершения"
    )
    parser.add_argument("--target-degrees", type=float, default=45)
    parser.add_argument("--mode", choices=("demo", "manual"), default="demo")
    parser.add_argument("--controller", choices=("balanced", "geometry"), default="balanced")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--debug-contacts", action="store_true", help="Подробная диагностика контактных сил"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/learning")
    # Эти параметры удобно сравнивать в отдельных запусках без правки кода.
    parser.add_argument("--cube-mass", type=float, default=None)
    parser.add_argument("--palm-friction", type=float, default=None)
    parser.add_argument("--tip-friction", type=float, default=None)
    parser.add_argument("--stiffness", type=float, default=None)
    parser.add_argument("--grip-mm", type=float, default=None)
    parser.add_argument("--grip-force", type=float, default=None)
    args = parser.parse_args()
    if args.steps < 0 or (args.headless and args.steps == 0):
        parser.error("Для headless задайте конечное число --steps > 0.")
    if (
        not math.isfinite(args.target_degrees)
        or abs(args.target_degrees) > HandConfig().angle_limit_degrees
    ):
        parser.error("Для первого захвата задайте цель в диапазоне -45…45°.")
    if args.smoke_test and (
        args.mode != "demo" or args.steps < 300 or abs(args.target_degrees) < 20
    ):
        parser.error("Smoke test: --mode demo, --steps >= 300 и |target-degrees| >= 20.")
    return args


def yaw_and_tilt(quaternion):
    """Кватернион Isaac Sim имеет порядок w,x,y,z; не путать с x,y,z,w."""
    w, x, y, z = quaternion
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    # При чистом повороте вокруг Z верхняя ось куба совпадает с мировой Z.
    tilt = math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))
    return yaw, tilt


def run(args, cfg):
    # Важен порядок: сначала запускаем Kit, затем импортируем pxr/omni/API.
    # Программный запуск даёт полный контроль над временем физических шагов.
    from isaacsim import SimulationApp

    extra = ["--/app/file/ignoreUnsavedOnExit=true"]
    if os.name == "nt":
        # Проверенный на этой машине backend; Vulkan у Sim 5.1 конфликтует
        # с установленным драйвером. Это настройка рендера, не физики.
        extra.extend(("--/app/vulkan=false", "--/app/d3d12=true"))
        if not args.headless:
            # Шрифт Kit по умолчанию не включает кириллицу в атлас glyphs.
            # Загружаем системный Segoe UI и явно перечисляем нужные символы.
            font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf"
            if font.is_file():
                args.output_dir.mkdir(parents=True, exist_ok=True)
                glyphs = args.output_dir / "ui_glyphs.txt"
                glyphs.write_text(
                    "".join(map(chr, range(32, 127)))
                    + "".join(map(chr, range(0x400, 0x530)))
                    + "°…·→×−—–",
                    encoding="utf-8",
                )
                extra.extend(
                    (
                        f"--/app/font/customFontPath={font.as_posix()}",
                        f"--/app/font/customRegionFiles=[{glyphs.resolve().as_posix()}]",
                    )
                )
    sys.argv = [sys.argv[0]]  # собственные CLI-флаги не передаём парсеру Kit
    app = SimulationApp(
        {
            "headless": args.headless,
            "width": 1280,
            "height": 800,
            "window_width": 1440,
            "window_height": 900,
            "multi_gpu": False,
            "renderer": "RaytracedLighting",
            "anti_aliasing": 2,
            "extra_args": extra,
            "enable_crashreporter": False,
            "fast_shutdown": True,
        }
    )
    world = None
    writer = None
    log = None
    rgb = None
    exit_code = 1  # Любой незавершённый запуск считаем ошибкой, а не успехом.
    try:
        import numpy as np
        from pxr import Gf, UsdGeom
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim, SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.core.utils.viewports import set_camera_view

        from learning_hand.controller import BalancedForceController, InHandController
        from learning_hand.kinematics import PlanarHandKinematics, wrap_angle
        from learning_hand.recording import LearningLog
        from learning_hand.scene import create_scene

        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "config.json").write_text(
            json.dumps(dict(asdict(cfg), controller=args.controller), indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        # Для шести суставов CPU-PhysX вполне достаточно. Геометрия, формулы
        # и контакты от этого не меняются; GPU занимается изображением.
        world = World(
            physics_dt=cfg.physics_dt,
            rendering_dt=cfg.control_dt,
            stage_units_in_meters=1,
            backend="numpy",
            device="cpu",
        )
        world.get_physics_context().set_solver_type("TGS")
        handles = create_scene(cfg, world.stage)
        hand = world.scene.add(SingleArticulation(handles.robot_prim_path, name="learning_hand"))
        # Матрица контактных сил отделяет столкновения с пальцами от опоры
        # на ладонь. Это позволяет проверить, что куб действительно ведут пальцы.
        cube = world.scene.add(
            RigidPrim(
                handles.cube_prim_path,
                name="learning_cube",
                reset_xform_properties=False,
                track_contact_forces=True,
                contact_filter_prim_paths_expr=list(handles.finger_body_paths),
                max_contact_count=128,
            )
        )
        finger_bodies = world.scene.add(
            RigidPrim(
                list(handles.finger_body_paths),
                name="finger_pose_measurements",
                reset_xform_properties=False,
            )
        )
        kinematics = PlanarHandKinematics(
            cfg.base_radius,
            cfg.link_lengths,
            cfg.finger_count,
            cfg.joint_limits,
        )
        controller_type = (
            BalancedForceController if args.controller == "balanced" else InHandController
        )
        controller_options = dict(
            cube_size=cfg.cube_size,
            tip_radius=cfg.tip_radius,
            grip_penetration=cfg.grip_penetration,
            angle_limit=math.radians(cfg.angle_limit_degrees),
        )
        if args.controller == "balanced":
            controller_options.update(
                joint_stiffness=cfg.joint_stiffness,
                grip_force=cfg.grip_force,
                yaw_stiffness=cfg.yaw_stiffness,
                yaw_damping=cfg.yaw_damping,
                max_torque=cfg.max_object_torque,
            )
        controller = controller_type(kinematics, **controller_options)
        log = LearningLog(cfg)
        world.reset()
        # PhysX может упорядочить DOF иначе, чем наш цикл создания пальцев.
        # Поэтому сопоставляем имена, а не считаем, что индексы всегда 0…5.
        joint_indices = np.array([hand.get_dof_index(name) for name in handles.joint_names])
        print("[LEARN] DOF:", dict(zip(handles.joint_names, joint_indices.tolist())), flush=True)
        print("[LEARN] Gains (SI):", hand.get_articulation_controller().get_gains(), flush=True)

        def send_joint_targets(targets):
            # Основная команда управления. apply_action задаёт цель привода.
            # PhysX сам вычислит момент и реальное движение с учётом контактов.
            hand.apply_action(
                ArticulationAction(
                    joint_positions=np.asarray(targets, dtype=np.float32).reshape(-1),
                    joint_indices=joint_indices,
                )
            )

        def reset_scene():
            # Прямое изменение состояния допустимо при RESET. Во время
            # approach/grasp/rotate/hold кубу никогда не задаётся поза или скорость.
            controller.reset(cube_xy=(0, 0), cube_yaw=0)
            opened = controller.open_joint_positions()
            hand.set_joint_positions(opened.reshape(-1), joint_indices=joint_indices)
            hand.set_joint_velocities(np.zeros(6, dtype=np.float32), joint_indices=joint_indices)
            cube.set_world_poses(
                positions=np.array([handles.cube_initial_position], dtype=np.float32),
                orientations=np.array([handles.cube_initial_orientation], dtype=np.float32),
            )
            cube.set_velocities(np.zeros((1, 6), dtype=np.float32))
            send_joint_targets(opened)
            log.reset_boundary()
            return opened

        opened = reset_scene()
        # Сохраняем собственноручно построенную сцену: её можно открыть отдельно
        # и изучить иерархию тел/коллайдеров/суставов в Stage.
        world.stage.GetRootLayer().Export(str(args.output_dir / "scene.usda"))
        set_camera_view(eye=[0.43, -0.53, 0.95], target=[0.04, 0, 0.45])
        goal_attribute = world.stage.GetPrimAtPath(handles.target_prim_path).GetAttribute(
            "xformOp:rotateZ"
        )
        # Оранжевые точки — цели ИК, а не физические объекты или силы.
        target_markers = []
        for index in range(cfg.finger_count):
            marker = UsdGeom.Sphere.Define(world.stage, f"/World/IKTargets/pad_{index}")
            marker.CreateRadiusAttr(0.0025)
            marker.CreateDisplayColorAttr([Gf.Vec3f(1, 0.35, 0.04)])
            target_markers.append(marker.AddTranslateOp())

        panel = None
        if not args.headless:
            from learning_hand.panel import LearningPanel

            panel = LearningPanel(cfg, opened, args.target_degrees, args.mode, args.controller)

        if args.video:
            import imageio.v2 as imageio
            import omni.replicator.core as rep
            from omni.kit.viewport.utility import get_active_viewport

            viewport = get_active_viewport()
            product = rep.create.render_product(str(viewport.camera_path), (1280, 800))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            rgb.attach([product])
            writer = imageio.get_writer(
                str(args.output_dir / "preview.mp4"),
                fps=round(1 / cfg.control_dt),
                codec="libx264",
                quality=8,
                macro_block_size=16,
            )
            for _ in range(12):
                world.render()

        print(
            "[LEARN] Собственная кисть: 3 пальца × 2 сустава; физический куб; ИК + контакты.",
            flush=True,
        )
        step = 0
        target_yaw = math.radians(args.target_degrees)
        mode = args.mode
        while app.is_running() and (args.steps == 0 or step < args.steps):
            started = time.perf_counter()
            if panel and panel.stop_requested:
                break
            positions, orientations = cube.get_world_poses()
            position = positions[0].copy()
            yaw, tilt = yaw_and_tilt(orientations[0])
            if panel:
                target_yaw = math.radians(panel.target_degrees)
                mode = panel.mode
                controller.grip_penetration = panel.grip_mm / 1000
                controller.yaw_gain = panel.yaw_gain
                if args.controller == "balanced":
                    controller.grip_force = panel.grip_force
                    controller.yaw_stiffness = panel.yaw_stiffness
                if panel.reset_requested:
                    opened = reset_scene()
                    panel.set_manual_pose(opened)
                    panel.mode = "demo"
                    panel.reset_requested = False
                    position = np.array(handles.cube_initial_position)
                    yaw, tilt = 0.0, 0.0
                    mode = "demo"
                if panel.auto_requested:
                    controller.reset(position[:2], yaw)
                    panel.auto_requested = False
                if panel.open_requested or panel.grasp_requested:
                    helper = (
                        controller.open_joint_positions
                        if panel.open_requested
                        else controller.grasp_joint_positions
                    )
                    panel.set_manual_pose(helper(position[:2], yaw))
                    panel.open_requested = panel.grasp_requested = False
                    mode = "manual"
                if panel.paused:
                    previous = log.rows[-1] if log.rows else {}
                    panel.update(
                        yaw,
                        float(wrap_angle(target_yaw - yaw)),
                        "pause",
                        previous.get("contact_force_n", 0.0),
                        previous.get("retained", True),
                    )
                    world.render()
                    time.sleep(0.01)
                    continue

            if mode == "demo":
                feedback = {}
                if args.controller == "balanced":
                    # В силовой фазе базовая поза — ИЗМЕРЕННЫЕ суставы.
                    # Если постоянно догонять IK измеренного куба, вращение
                    # материала сферических подушечек может разгонять объект.
                    feedback["joint_positions"] = hand.get_joint_positions(
                        joint_indices=joint_indices,
                    ).reshape(3, 2)
                output = controller.update(
                    cfg.control_dt, position[:2], yaw, target_yaw, **feedback
                )
                targets = output.joint_targets
                phase = output.phase
                target_yaw = output.goal_yaw
                tip_targets = output.fingertip_targets
                limited = output.goal_limited
            else:
                targets = panel.manual_joints.copy() if panel else opened
                tip_targets = kinematics.forward(targets)
                phase, limited = "manual", False
            send_joint_targets(targets)
            goal_attribute.Set(math.degrees(target_yaw))
            for marker, xy in zip(target_markers, tip_targets):
                marker.Set(Gf.Vec3d(float(xy[0]), float(xy[1]), cfg.finger_z + 0.014))

            # Контроллер работает 60 Гц, PhysX — 240 Гц. Между подшагами
            # цель приводов сохраняется, а силы контактов пересчитываются.
            for _ in range(cfg.control_decimation):
                world.step(render=False)
            if panel or writer is not None:
                world.render()
            positions, orientations = cube.get_world_poses()
            yaw, tilt = yaw_and_tilt(orientations[0])
            joints = hand.get_joint_positions(joint_indices=joint_indices).reshape(3, 2)
            if step == 0:
                # Проверяем собственные формулы FK по настоящим положениям
                # звеньев. Это ловит неверный нулевой угол/локальную ось сустава.
                body_positions, body_rotations = finger_bodies.get_world_poses()
                body_yaws = np.array([yaw_and_tilt(q)[0] for q in body_rotations])
                actual_tips = body_positions[:, :2] + cfg.link_lengths[1] * np.column_stack(
                    (
                        np.cos(body_yaws),
                        np.sin(body_yaws),
                    )
                )
                fk_error = float(
                    np.linalg.norm(actual_tips - kinematics.forward(joints), axis=1).max()
                )
                print(
                    f"[LEARN] FK: ошибка формул относительно PhysX = {fk_error:.8f} м", flush=True
                )
                if fk_error > 0.001:
                    raise RuntimeError(
                        "FK не совпала с физической моделью: проверьте joint frames."
                    )
            contact_vectors = cube.get_contact_force_matrix(dt=cfg.physics_dt)
            contact_force = float(np.linalg.norm(contact_vectors, axis=-1).sum())
            step += 1
            if args.debug_contacts and step in (75, 85, 95, 105, 120):
                normals, points, directions, _, counts, starts = cube.get_contact_force_data(
                    dt=cfg.physics_dt
                )
                friction, friction_points, friction_counts, friction_starts = (
                    cube.get_friction_data(dt=cfg.physics_dt)
                )
                measured_wrench = np.zeros(3)
                normal_wrench = np.zeros(3)
                for count, start in zip(counts.flat, starts.flat):
                    for i in range(int(start), int(start + count)):
                        force = normals[i, 0] * directions[i, :2]
                        r = points[i, :2] - positions[0, :2]
                        normal_wrench[:2] += force
                        normal_wrench[2] += r[0] * force[1] - r[1] * force[0]
                measured_wrench[:] = normal_wrench
                for count, start in zip(friction_counts.flat, friction_starts.flat):
                    for i in range(int(start), int(start + count)):
                        force = friction[i, :2]
                        r = friction_points[i, :2] - positions[0, :2]
                        measured_wrench[:2] += force
                        measured_wrench[2] += r[0] * force[1] - r[1] * force[0]
                print(
                    "[CONTACT DEBUG]",
                    step,
                    "yaw",
                    math.degrees(yaw),
                    "desired",
                    getattr(output, "object_wrench", None) if mode == "demo" else None,
                    "normal",
                    normal_wrench,
                    "total",
                    measured_wrench,
                    "matrix",
                    contact_vectors[0],
                    flush=True,
                )
            row = log.record(
                step, positions[0], yaw, target_yaw, phase, contact_force, joints, targets, tilt
            )
            if not row["finite"]:
                raise RuntimeError(
                    "В физическом состоянии появилось NaN/Inf; уменьшите жёсткость или dt."
                )
            if panel and step % 6 == 0:
                if panel.mode == "demo":
                    panel.sync_joint_display(joints)
                panel.update(
                    yaw,
                    float(wrap_angle(target_yaw - yaw)),
                    phase,
                    contact_force,
                    row["retained"],
                    limited,
                )

            if writer is not None:
                frame = np.asarray(rgb.get_data())
                if frame.size and frame.ndim == 3:
                    writer.append_data(frame[:, :, :3])
                    if step == (min(args.steps, 1200) if args.steps else 1200):
                        imageio.imwrite(args.output_dir / "preview.png", frame[:, :, :3])
                # Записываем полный поворот и удержание, до 30 модельных секунд.
                if step >= 1800:
                    writer.close()
                    writer = None
            if step % 300 == 0:
                print(
                    f"[LEARN] step={step} yaw={math.degrees(yaw):.2f}° "
                    f"error={row['error_deg']:.2f}° contacts={contact_force:.3f}N "
                    f"xy={positions[0, :2].round(4).tolist()} phase={phase}",
                    flush=True,
                )
                log.write(args.output_dir, expected_steps=args.steps)
            if not args.headless:
                delay = cfg.control_dt - (time.perf_counter() - started)
                if delay > 0:
                    time.sleep(delay)

        report = log.report(args.steps)
        log.write(args.output_dir, args.steps, plot=True)
        print("[LEARN] Результат:", report, flush=True)
        exit_code = 1 if args.smoke_test and not report["smoke_passed"] else 0
        return exit_code
    except Exception:
        # Сообщаем об ошибке ДО завершения Kit: его native shutdown может
        # перехватить вывод интерпретатора. Диагностика не должна исчезать.
        import traceback

        traceback.print_exc()
        return 1
    finally:
        if writer is not None:
            writer.close()
        if rgb is not None:
            rgb.detach()
        if log is not None:
            log.write(args.output_dir, args.steps)
        if world is not None:
            world.stop()
        # Kit при fast shutdown завершает процесс самостоятельно. Сначала
        # передаём ему наш код результата, иначе ошибка могла бы стать exit 0.
        app.app.post_quit(exit_code)
        app.close()


def main():
    # У Python из uv в Windows вывод через pipe может по умолчанию быть cp1252.
    # UTF-8 нужен не только комментариям, но и русским сообщениям в журнале.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = arguments()
    # Согласие на EULA уже получено в этой сессии; launcher передаёт его
    # процессу через переменную окружения, без изменения настроек Windows.
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in {"YES", "Y", "1"}:
        print(
            "Запустите scripts/run-learning.ps1 -AcceptEula после принятия NVIDIA EULA.",
            file=sys.stderr,
        )
        return 1
    changes = {
        name: value
        for name, value in (
            ("cube_mass", args.cube_mass),
            ("palm_friction", args.palm_friction),
            ("tip_friction", args.tip_friction),
            ("joint_stiffness", args.stiffness),
        )
        if value is not None
    }
    if args.grip_mm is not None:
        changes["grip_penetration"] = args.grip_mm / 1000
    if args.grip_force is not None:
        changes["grip_force"] = args.grip_force
    cfg = replace(HandConfig(), target_degrees=args.target_degrees, **changes)
    cfg.validate()
    return run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
