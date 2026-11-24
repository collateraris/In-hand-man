"""Собственная кисть: три пальца и большой палец с человеческим противопоставлением.

Вся механика находится в anthro_hand/scene.py, параметры — в config.py,
математика — в kinematics.py/controller.py. Этот файл соединяет их с PhysX.
Готовых моделей кисти и обученных весов нет: 16 приводов управляются явно.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from anthro_hand.config import HandConfig

ROOT = Path(__file__).resolve().parents[1]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--target-degrees", type=float, default=None)
    parser.add_argument("--grip-force", type=float, default=None)
    parser.add_argument("--mode", choices=("demo", "manual"), default="demo")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/anthro")
    args = parser.parse_args()
    if args.steps < 0 or (args.headless and args.steps == 0):
        parser.error("В headless нужен конечный --steps > 0.")
    if args.target_degrees is not None and (
        not math.isfinite(args.target_degrees) or abs(args.target_degrees) > 10
    ):
        parser.error("Первый опыт рассчитан на yaw от -10 до +10 градусов.")
    if args.smoke_test and (args.mode != "demo" or args.steps < 300):
        parser.error("Smoke test требует demo и не меньше 300 шагов.")
    return args


def run(args, cfg):
    from sim_runtime import CameraRecorder, launch, yaw_and_tilt

    app = launch(args.headless, args.output_dir)
    world = recorder = log = None
    exit_code = 1
    try:
        import numpy as np
        from anthro_hand.controller import AnthroHandController
        from anthro_hand.kinematics import AnthroHandKinematics, wrap_angle
        from anthro_hand.recording import HandLog
        from anthro_hand.scene import create_scene
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim, SingleArticulation
        from isaacsim.core.utils.rotations import quat_to_rot_matrix
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.core.utils.viewports import set_camera_view

        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "config.json").write_text(
            json.dumps(asdict(cfg), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        world = World(
            physics_dt=cfg.physics_dt,
            rendering_dt=cfg.control_dt,
            stage_units_in_meters=1,
            backend="numpy",
            device="cpu",
        )
        world.get_physics_context().set_solver_type("TGS")
        handles = create_scene(cfg, world.stage)
        hand = world.scene.add(
            SingleArticulation(handles.robot_prim_path, name="anthro_hand")
        )
        cube = world.scene.add(
            RigidPrim(
                handles.cube_prim_path,
                name="anthro_cube",
                reset_xform_properties=False,
                track_contact_forces=True,
                # Охватывающий захват использует и средние фаланги. Один
                # фильтр на каждое из 16 тел позволяет измерять весь палец,
                # а не ошибочно считать отсутствие контакта кончика потерей
                # контакта всей цепочки. Ладонь сюда не включаем.
                contact_filter_prim_paths_expr=list(handles.body_paths[1:]),
                max_contact_count=1024,
            )
        )
        tip_bodies = world.scene.add(
            RigidPrim(
                list(handles.fingertip_body_paths),
                name="tip_pose_measurements",
                reset_xform_properties=False,
            )
        )
        kinematics = AnthroHandKinematics(cfg.fingers)
        controller = AnthroHandController(
            kinematics,
            cube_size=cfg.cube_size,
            tip_radius=cfg.tip_radius,
            joint_stiffness=cfg.joint_stiffness,
            grip_force=cfg.grip_force,
            posture_stiffness=cfg.posture_stiffness,
            max_posture_torque=cfg.max_posture_torque,
            posture_yaw_rate=math.radians(cfg.posture_yaw_rate_degrees),
            yaw_stiffness=cfg.yaw_stiffness,
            yaw_damping=cfg.yaw_damping,
            max_torque=cfg.max_object_torque,
            angle_limit=math.radians(cfg.angle_limit_degrees),
        )
        log = HandLog(cfg)
        world.reset()
        # Порядок PhysX обычно interleaved: index0,middle0,...,index1,...
        # Наши массивы — четыре строки по пальцам. Имена связывают два порядка.
        joint_indices = np.array(
            [hand.get_dof_index(name) for name in handles.joint_names]
        )
        if hand.num_dof != 16:
            raise RuntimeError(f"Ожидалось 16 суставов, получено {hand.num_dof}.")
        print(
            "[ANTHRO] Суставы:",
            dict(zip(handles.joint_names, joint_indices.tolist())),
            flush=True,
        )

        def read_joints():
            return hand.get_joint_positions(joint_indices=joint_indices).reshape(4, 4)

        def command(targets):
            # Цели приводов создают моменты. Это не set_joint_positions:
            # движение звеньев и столкновения с кубиком рассчитывает PhysX.
            hand.apply_action(
                ArticulationAction(
                    joint_positions=np.asarray(targets, dtype=np.float32).reshape(-1),
                    joint_indices=joint_indices,
                )
            )

        def reset_scene():
            controller.reset(np.asarray(handles.cube_initial_position), 0.0)
            opened = controller.open_joint_positions()
            # Прямые setter состояния находятся только в этом обработчике
            # начального состояния/явной кнопки «Сброс». В управлении их нет.
            hand.set_joint_positions(opened.reshape(-1), joint_indices=joint_indices)
            hand.set_joint_velocities(
                np.zeros(16, np.float32), joint_indices=joint_indices
            )
            cube.set_world_poses(
                np.array([handles.cube_initial_position], np.float32),
                np.array([handles.cube_initial_orientation], np.float32),
            )
            cube.set_velocities(np.zeros((1, 6), np.float32))
            command(opened)
            log.reset_boundary()
            return opened

        opened = reset_scene()
        world.stage.GetRootLayer().Export(str(args.output_dir / "scene.usda"))
        set_camera_view(eye=[0.25, 0.32, 0.70], target=[0.015, 0.075, 0.47])
        goal_attribute = world.stage.GetPrimAtPath(
            handles.target_prim_path
        ).GetAttribute("xformOp:rotateZ")
        panel = None
        if not args.headless:
            from anthro_hand.panel import AnthroPanel

            panel = AnthroPanel(cfg, opened, cfg.target_degrees, args.mode)
        if args.video:
            recorder = CameraRecorder(
                world,
                args.output_dir,
                cfg.control_dt,
                frames=1200,
                poster_step=min(720, args.steps) if args.steps else 720,
            )

        step = 0
        goal = math.radians(cfg.target_degrees)
        mode = args.mode
        while app.is_running() and (args.steps == 0 or step < args.steps):
            started = time.perf_counter()
            if panel and panel.stop_requested:
                break
            positions, rotations = cube.get_world_poses()
            position = positions[0].copy()
            yaw, tilt = yaw_and_tilt(rotations[0])
            joints = read_joints()
            if panel:
                mode = panel.mode
                goal = math.radians(panel.target_degrees)
                controller.grip_force = panel.grip_force
                if panel.reset_requested:
                    opened = reset_scene()
                    panel.sync_joint_display(opened)
                    panel.mode = mode = "demo"
                    panel.reset_requested = False
                    position = np.array(handles.cube_initial_position)
                    yaw, tilt = 0.0, 0.0
                    joints = opened
                if panel.auto_requested or panel.grasp_requested:
                    # «Схватить» проходит тот же поэтапный путь большого
                    # пальца, что и демо. Прямой скачок в конечную IK-позу
                    # может провести промежуточные фаланги через кубик.
                    controller.reset(position, yaw)
                    panel.mode = mode = "demo"
                    panel.auto_requested = panel.grasp_requested = False
                if panel.open_requested:
                    panel.set_manual_pose(controller.open_joint_positions())
                    panel.open_requested = False
                    mode = "manual"
                if panel.paused:
                    previous = log.rows[-1] if log.rows else {}
                    forces = [
                        previous.get(f"contact_{f.name}_n", 0) for f in cfg.fingers
                    ]
                    panel.update(
                        yaw,
                        wrap_angle(goal - yaw),
                        "pause",
                        forces,
                        previous.get("retained", True),
                        tilt=tilt,
                        thumb_opposition=previous.get("thumb_opposition_cos"),
                    )
                    world.render()
                    time.sleep(0.01)
                    continue

            if mode == "demo":
                output = controller.update(
                    cfg.control_dt, position, yaw, goal, joint_positions=joints
                )
                targets = output.joint_targets
                phase = output.phase
                planned_yaw = output.planned_yaw
            else:
                targets = panel.manual_joints.copy() if panel else opened
                phase = "manual"
                planned_yaw = yaw
            command(targets)
            goal_attribute.Set(math.degrees(goal))
            for _ in range(cfg.control_decimation):
                world.step(render=False)
            if panel or (recorder and not recorder.closed):
                world.render()
            positions, rotations = cube.get_world_poses()
            yaw, tilt = yaw_and_tilt(rotations[0])
            joints = read_joints()
            # API возвращает нормальные силы контактов с каждым телом.
            # Суммируем модули по четырём телам пальца, чтобы встречные
            # нормали не уничтожали друг друга. Силы трения сюда не входят.
            body_forces = np.linalg.norm(
                cube.get_contact_force_matrix(dt=cfg.physics_dt)[0], axis=1
            )
            forces = body_forces.reshape(4, 4).sum(axis=1)
            body_pos, body_rot = tip_bodies.get_world_poses()
            # Пульпа отмечена на локальной +Z каждого дистального звена.
            # Смотрим ИЗМЕРЕННЫЕ ориентации тел: одних близких центров сфер
            # недостаточно, чтобы доказать человеческое противопоставление.
            pad_normals = np.array([quat_to_rot_matrix(q)[:, 2] for q in body_rot])
            fore_normal = pad_normals[:3].mean(axis=0)
            fore_norm = float(np.linalg.norm(fore_normal))
            opposition = (
                float(np.clip(np.dot(pad_normals[3], -fore_normal / fore_norm), -1, 1))
                if fore_norm > 1e-6
                else -1.0
            )
            step += 1
            if step in (1, 156, 300) or step == args.steps:
                # Проверяем, что физические суставы имеют те же оси и нули,
                # что наши формулы FK; иначе ИК контролировала бы другую руку.
                tips = np.array(
                    [
                        p + quat_to_rot_matrix(q) @ np.array([0, f.link_lengths[-1], 0])
                        for p, q, f in zip(body_pos, body_rot, cfg.fingers)
                    ]
                )
                fk_error = float(
                    np.linalg.norm(tips - kinematics.forward(joints), axis=1).max()
                )
                print(f"[ANTHRO] FK vs PhysX: {fk_error:.8f} м", flush=True)
                if fk_error > 0.001:
                    raise RuntimeError(
                        "FK не совпала с физическими звеньями; проверьте joint frames."
                    )
            row = log.record(
                step,
                positions[0],
                yaw,
                tilt,
                goal,
                phase,
                forces,
                joints,
                targets,
                planned_yaw=planned_yaw,
                thumb_opposition=opposition,
            )
            if not row["finite"]:
                raise RuntimeError("В состоянии физики появилось NaN/Inf.")
            if panel and step % 6 == 0:
                panel.sync_joint_display(joints)
                panel.update(
                    yaw,
                    wrap_angle(goal - yaw),
                    phase,
                    forces,
                    row["retained"],
                    tilt=tilt,
                    thumb_opposition=opposition,
                )
            if recorder and not recorder.closed:
                recorder.capture(step)
            if step % 240 == 0:
                print(
                    f"[ANTHRO] step={step} phase={phase} cube={positions[0].round(4).tolist()} "
                    f"yaw={math.degrees(yaw):.2f}° contacts={forces.round(3).tolist()}",
                    flush=True,
                )
                log.write(args.output_dir, args.steps, plot=step % 1200 == 0)
            if not args.headless:
                delay = cfg.control_dt - (time.perf_counter() - started)
                if delay > 0:
                    time.sleep(delay)

        report = log.report(args.steps)
        log.write(args.output_dir, args.steps, plot=True)
        print("[ANTHRO] Результат:", report, flush=True)
        exit_code = 1 if args.smoke_test and not report["smoke_passed"] else 0
        return exit_code
    except Exception:  # noqa: BLE001 — Kit fast_shutdown может скрыть traceback/exit code.
        import traceback

        traceback.print_exc()
        return 1
    finally:
        if recorder:
            recorder.close()
        if log:
            log.write(args.output_dir, args.steps)
        if world:
            world.stop()
        app.app.post_quit(exit_code)
        app.close()


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = arguments()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in {"YES", "Y", "1"}:
        print(
            "Запустите scripts/run-anthro.ps1 -AcceptEula после принятия NVIDIA EULA.",
            file=sys.stderr,
        )
        return 1
    changes = {}
    if args.target_degrees is not None:
        changes["target_degrees"] = args.target_degrees
    if args.grip_force is not None:
        changes["grip_force"] = args.grip_force
    cfg = replace(HandConfig(), **changes)
    cfg.validate()
    return run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
