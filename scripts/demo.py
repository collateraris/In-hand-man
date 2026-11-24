"""Allegro cube reorientation with NVIDIA's pretrained Isaac Lab policy.

Run through run-demo.ps1, or use --help without importing the simulator.
Physics, observation ordering and action scaling come from the pinned upstream
environment. Only presentation, controls and measurements are added here.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import math
import os
from pathlib import Path
import sys
import time

from demo_metrics import DemoMetrics


ROOT = Path(__file__).resolve().parents[1]
TASK = "Isaac-Repose-Cube-Allegro-Direct-v0"
CHECKPOINT_SHA256 = "6b7bf7e66bd0099ec94f435497e86b7b521c21830c520529daf72013038e63d9"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/allegro-repose.pth")
    parser.add_argument("--headless", action="store_true", help="Run without the simulator window.")
    parser.add_argument(
        "--steps", type=int, default=0, help="Control steps; 0 runs until the window closes."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--smoke-test", action="store_true", help="Require physical manipulation checks to pass."
    )
    parser.add_argument(
        "--video", action="store_true", help="Save the first 600 steps as preview.mp4."
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/latest")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    if args.smoke_test and args.steps < 300:
        parser.error("--smoke-test requires --steps >= 300 (recommended: 1200)")
    if args.headless and args.steps == 0:
        parser.error("headless mode requires a finite --steps value")
    return args


def preflight(args: argparse.Namespace) -> str:
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in {"Y", "YES", "1"}:
        raise RuntimeError(
            "NVIDIA requires EULA acceptance before starting Isaac Sim. Read "
            "https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html "
            "and run scripts/run-demo.ps1 -AcceptEula if you accept the terms."
        )
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint missing: {args.checkpoint}. Run scripts/setup.ps1 first."
        )
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(
            "Checkpoint SHA256 mismatch. Run setup.ps1 to restore the official checkpoint."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return digest


class DemoPanel:
    """UI callbacks request changes; the main simulation loop performs them."""

    def __init__(self):
        import omni.ui as ui

        for title in ("Simulation Settings", "IsaacLab", "Content", "Console"):
            existing = ui.Workspace.get_window(title)
            if existing:
                existing.visible = False
        self.paused = False
        self.reset_requested = False
        self.goal_requested = False
        self.stop_requested = False
        self.window = ui.Window(
            "In-hand manipulation | Demo 01",
            width=350,
            height=340,
            dock_preference=ui.DockPreference.RIGHT_TOP,
        )
        with self.window.frame:
            with ui.VStack(spacing=6):
                ui.Label("ALLEGRO / CUBE REORIENTATION", height=24)
                ui.Label("Pretrained NVIDIA policy | 16 joints | PhysX", height=20)
                ui.Label(
                    "The floating cube shows the target orientation.", word_wrap=True, height=34
                )
                self.status = ui.Label("Starting...", height=70, word_wrap=True)
                with ui.HStack(height=30, spacing=6):
                    ui.Button("Pause / resume", clicked_fn=self.toggle_pause)
                    ui.Button("Reset grasp", clicked_fn=self.request_reset)
                ui.Button("New target orientation", height=30, clicked_fn=self.request_goal)
                ui.Button("Stop demo", height=30, clicked_fn=self.request_stop)
        asyncio.ensure_future(self._dock_panel())

    async def _dock_panel(self):
        import omni.kit.app
        import omni.ui as ui

        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()
        panel = ui.Workspace.get_window(self.window.title)
        properties = ui.Workspace.get_window("Property")
        if panel and properties:
            panel.dock_in(properties, ui.DockPosition.SAME, 1.0)
            panel.focus()

    def toggle_pause(self):
        self.paused = not self.paused

    def request_reset(self):
        self.reset_requested = True

    def request_goal(self):
        self.goal_requested = True

    def request_stop(self):
        self.stop_requested = True

    def update(self, step: int, error: float, metrics: DemoMetrics):
        report = metrics.report()
        self.status.text = (
            f"Step: {step} | Goal error: {math.degrees(error):.1f} deg\n"
            f"Targets reached: {report['goals_reached']} | Drops: {report['drops']}\n"
            f"State: {'paused' if self.paused else 'running'}"
        )


def run(args: argparse.Namespace, digest: str) -> int:
    # Isaac/Omniverse imports must follow application startup.
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=args.headless,
        enable_cameras=args.video,
        device=args.device,
        width=1280,
        height=800,
        kit_args="--/app/vulkan=false --/app/d3d12=true" if os.name == "nt" else "",
    )
    app = launcher.app
    env = None
    writer = None
    metrics = None
    try:
        import numpy as np
        import torch

        from pretrained_policy import OfficialAllegroPolicy

        import isaaclab_tasks  # noqa: F401  # Registers tasks.
        from isaaclab_tasks.direct.inhand_manipulation.inhand_manipulation_env import (
            InHandManipulationEnv,
            rotation_distance,
        )
        from isaaclab_tasks.utils import parse_env_cfg

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run setup.ps1 to install the CUDA-enabled Torch build."
            )

        class MeasuredEnvironment(InHandManipulationEnv):
            """Read physical state before upstream goal changes and episode resets."""

            snapshot = None

            def _get_rewards(self):
                error = rotation_distance(self.object_rot, self.goal_rot)[0]
                distance = torch.linalg.vector_norm(self.object_pos - self.in_hand_pos, dim=-1)[0]
                finite = all(
                    bool(torch.isfinite(value).all().item())
                    for value in (
                        self.object_pos,
                        self.object_rot,
                        self.object_velocities,
                        self.hand_dof_pos,
                        self.hand_dof_vel,
                        self.actions,
                    )
                )
                self.snapshot = {
                    "position": self.object_pos[0].detach().cpu().tolist(),
                    "orientation": self.object_rot[0].detach().cpu().tolist(),
                    "goal_orientation": self.goal_rot[0].detach().cpu().tolist(),
                    "goal_distance": float(distance.item()),
                    "goal_reached": bool(error <= self.cfg.success_tolerance),
                    "dropped": bool(self.reset_terminated[0].item()),
                    "timed_out": bool(self.reset_time_outs[0].item()),
                    "finite": finite,
                }
                return super()._get_rewards()

        cfg = parse_env_cfg(TASK, device=args.device, num_envs=1)
        cfg.seed = args.seed
        cfg.ui_window_class_type = None
        # A single scene needs no Fabric cloning; this avoids Isaac Sim's
        # single-environment clone error without changing contact dynamics.
        cfg.scene.clone_in_fabric = False
        cfg.viewer.eye = (0.65, -0.95, 0.95)
        cfg.viewer.lookat = (-0.04, -0.21, 0.55)
        cfg.viewer.resolution = (1280, 800)
        # Keep the trained task's physics, poses, resets and observations intact.
        env = MeasuredEnvironment(cfg, render_mode="rgb_array" if args.video else None)
        metrics = DemoMetrics(seed=args.seed, checkpoint_sha256=digest, step_dt=env.step_dt)
        policy = OfficialAllegroPolicy(args.checkpoint, args.device)
        observations, _ = env.reset()
        obs = observations["policy"]
        if tuple(obs.shape) != (1, 124):
            raise RuntimeError(f"Checkpoint requires 124 observations, got {tuple(obs.shape)}")
        panel = None if args.headless else DemoPanel()
        if args.video:
            import imageio.v2 as imageio

            writer = imageio.get_writer(
                str(args.output_dir / "preview.mp4"),
                fps=round(1 / env.step_dt),
                codec="libx264",
                quality=8,
                macro_block_size=16,
            )
            # Give render products a chance to initialize before recording.
            for _ in range(8):
                env.sim.render()
                env.render()

        print(f"[DEMO] {TASK}; seed={args.seed}; control_dt={env.step_dt:.5f}s", flush=True)
        step = 0
        while (
            app.is_running()
            and (args.steps == 0 or step < args.steps)
            and (panel is None or not panel.stop_requested)
        ):
            started = time.perf_counter()
            if panel is not None:
                if panel.reset_requested:
                    metrics.end_segment()
                    observations, _ = env.reset()
                    obs = observations["policy"]
                    panel.reset_requested = False
                if panel.goal_requested:
                    env._reset_target_pose(env.hand._ALL_INDICES)
                    obs = env._get_observations()["policy"]
                    panel.goal_requested = False
                if panel.paused:
                    error = float(rotation_distance(env.object_rot, env.goal_rot)[0].item())
                    panel.update(step, error, metrics)
                    app.update()
                    time.sleep(0.01)
                    continue
            with torch.inference_mode():
                actions = policy(obs)
                if not bool(torch.isfinite(actions).all().item()):
                    raise RuntimeError("Policy produced non-finite actions.")
                observations, _, _, _, _ = env.step(actions)
                obs = observations["policy"]
                step += 1
                metrics.record(step=step, **env.snapshot)
                if not env.snapshot["finite"]:
                    raise RuntimeError("Simulation produced a non-finite physical state.")

            if writer is not None:
                frame = env.render()
                writer.append_data(frame)
                if step == 120:
                    imageio.imwrite(args.output_dir / "preview.png", np.asarray(frame))
                if step >= 600:
                    writer.close()
                    writer = None
            if step % 30 == 0:
                report = metrics.report()
                error = float(rotation_distance(env.object_rot, env.goal_rot)[0].item())
                if panel is not None:
                    panel.update(step, error, metrics)
                if step % 300 == 0:
                    print(
                        f"[DEMO] step={step} goals={report['goals_reached']} "
                        f"drops={report['drops']} hold={report['hold_fraction']:.1%}",
                        flush=True,
                    )
                    metrics.write(args.output_dir, expected_steps=args.steps)
            if not args.headless:
                remaining = env.step_dt - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)

        report = metrics.report(expected_steps=args.steps)
        print(f"[DEMO] Finished: {report}", flush=True)
        return 1 if args.smoke_test and not report["smoke_passed"] else 0
    finally:
        if writer is not None:
            writer.close()
        if metrics is not None:
            metrics.write(args.output_dir, expected_steps=args.steps)
        if env is not None:
            env.close()
        app.close()


def main() -> int:
    args = parse_args()
    try:
        return run(args, preflight(args))
    except (RuntimeError, ValueError, FileNotFoundError, ModuleNotFoundError) as exc:
        print(f"[DEMO ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
