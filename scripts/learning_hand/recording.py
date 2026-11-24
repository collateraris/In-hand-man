"""Сохраняем измеренную динамику, чтобы сравнивать изменения параметров."""

import csv
import json
import math
from pathlib import Path

import numpy as np


class LearningLog:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rows = []
        self.episode = 0
        self.pose_resets = 0
        self.anchor_yaw = None
        self.max_rotation = 0.0

    def reset_boundary(self):
        # Перестановку куба при нажатии «Сброс» не считаем физическим поворотом.
        self.episode += 1
        self.pose_resets += 1
        self.anchor_yaw = None

    def record(self, step, position, yaw, target, phase, contact_force, joints, targets, tilt):
        from .kinematics import wrap_angle

        finite = bool(np.isfinite(np.r_[position, yaw, target, contact_force, joints.flat]).all())
        retained = bool(
            finite
            and position[2] > self.cfg.palm_top_z + self.cfg.cube_size / 4
            and np.linalg.norm(position[:2]) < self.cfg.base_radius
            and tilt < math.radians(30)
        )
        if self.anchor_yaw is None:
            self.anchor_yaw = yaw
        if retained:
            self.max_rotation = max(
                self.max_rotation, abs(float(wrap_angle(yaw - self.anchor_yaw)))
            )
        row = dict(
            step=step,
            time_s=step * self.cfg.control_dt,
            episode=self.episode,
            cube_x_m=float(position[0]),
            cube_y_m=float(position[1]),
            cube_z_m=float(position[2]),
            yaw_deg=math.degrees(yaw),
            target_deg=math.degrees(target),
            error_deg=math.degrees(float(wrap_angle(target - yaw))),
            tilt_deg=math.degrees(tilt),
            phase=phase,
            contact_force_n=contact_force,
            retained=retained,
            finite=finite,
        )
        for index, value in enumerate(joints.flat):
            row[f"q{index}_rad"] = float(value)
        for index, value in enumerate(targets.flat):
            row[f"target_q{index}_rad"] = float(value)
        self.rows.append(row)
        return row

    def report(self, expected_steps=0):
        rows = self.rows
        last = rows[-1] if rows else {}
        # Оцениваем не случайное пересечение целевого угла, а удержание цели
        # последние полсекунды. В smoke test цель фиксирована весь прогон.
        tail = rows[-max(1, round(0.5 / self.cfg.control_dt)) :]
        settled = len(tail) >= round(0.5 / self.cfg.control_dt) and all(
            abs(row["error_deg"]) <= 8 and row["retained"] for row in tail
        )
        requirements = dict(
            completed=bool(rows) and len(rows) >= expected_steps,
            finite=bool(rows) and all(row["finite"] for row in rows),
            never_dropped=bool(rows) and all(row["retained"] for row in rows),
            physically_rotated=self.max_rotation >= math.radians(15),
            finger_contacts=any(row["contact_force_n"] > 0.02 for row in rows),
            settled_near_goal=settled,
        )
        return dict(
            steps=len(rows),
            expected_steps=expected_steps,
            simulation_time_s=len(rows) * self.cfg.control_dt,
            final_yaw_deg=last.get("yaw_deg"),
            final_error_deg=last.get("error_deg"),
            max_physical_rotation_deg=math.degrees(self.max_rotation),
            peak_finger_contact_force_n=max((r["contact_force_n"] for r in rows), default=0),
            max_center_drift_m=max(
                (math.hypot(r["cube_x_m"], r["cube_y_m"]) for r in rows), default=0
            ),
            retained_fraction=sum(r["retained"] for r in rows) / len(rows) if rows else 0,
            cube_pose_resets=self.pose_resets,
            requirements=requirements,
            smoke_passed=all(requirements.values()),
        )

    def write(self, directory, expected_steps=0, plot=False):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        report = self.report(expected_steps)
        (directory / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if self.rows:
            with (directory / "telemetry.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.rows[0])
                writer.writeheader()
                writer.writerows(self.rows)
        if plot and self.rows:
            self._plot(directory / "trace.png")

    def _plot(self, path):
        # Agg рисует в файл: отдельное окно matplotlib поверх симулятора не нужно.
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        times = [row["time_s"] for row in self.rows]
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
        axes[0].plot(times, [r["yaw_deg"] for r in self.rows], label="Измеренный угол куба")
        axes[0].plot(times, [r["target_deg"] for r in self.rows], "--", label="Цель")
        axes[0].set_ylabel("Угол, градусы")
        axes[0].legend()
        axes[1].plot(times, [r["contact_force_n"] for r in self.rows], color="tab:orange")
        axes[1].set_ylabel("Контакты пальцев, Н")
        axes[1].set_xlabel("Модельное время, с")
        for axis in axes:
            axis.grid(alpha=0.3)
        fig.savefig(path, dpi=160)
        plt.close(fig)
