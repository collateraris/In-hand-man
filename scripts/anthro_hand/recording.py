"""Проверка захвата: измеряем положение кубика и контакты четырёх пальцев."""

import csv
import json
import math

import numpy as np


class HandLog:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rows = []
        self.resets = 0

    def reset_boundary(self):
        self.resets += 1

    def record(
        self,
        step,
        position,
        yaw,
        tilt,
        goal,
        phase,
        forces,
        joints,
        targets,
        planned_yaw=None,
        thumb_opposition=None,
    ):
        values = np.r_[position, yaw, tilt, forces, joints.ravel(), targets.ravel()]
        if thumb_opposition is not None:
            values = np.r_[values, thumb_opposition]
        finite = bool(np.isfinite(values).all())
        delta = position - np.asarray(self.cfg.cube_initial_position)
        retained = (
            finite
            and position[2] > self.cfg.palm_top_z
            and np.linalg.norm(delta[:2]) < 0.09
        )
        error = (goal - yaw + math.pi) % (2 * math.pi) - math.pi
        row = {
            "step": step,
            "time_s": step * self.cfg.control_dt,
            "phase": phase,
            "cube_x_m": float(position[0]),
            "cube_y_m": float(position[1]),
            "cube_z_m": float(position[2]),
            "yaw_deg": math.degrees(yaw),
            "tilt_deg": math.degrees(tilt),
            "target_deg": math.degrees(goal),
            "planned_yaw_deg": math.degrees(
                goal if planned_yaw is None else planned_yaw
            ),
            "error_deg": math.degrees(error),
            "center_drift_m": float(np.linalg.norm(delta)),
            "finite": finite,
            "retained": retained,
            "thumb_opposition_cos": None
            if thumb_opposition is None
            else float(thumb_opposition),
        }
        for finger, force in zip(self.cfg.fingers, forces):
            row[f"contact_{finger.name}_n"] = float(force)
        for i, finger in enumerate(self.cfg.fingers):
            for j in range(4):
                row[f"{finger.name}_q{j}_rad"] = float(joints[i, j])
                row[f"{finger.name}_target_q{j}_rad"] = float(targets[i, j])
        self.rows.append(row)
        return row

    def report(self, expected_steps=0):
        rows = self.rows
        last = rows[-1] if rows else {}
        count = round(0.5 / self.cfg.control_dt)
        tail = rows[-count:]
        contacted = len(tail) >= count and all(
            r["contact_thumb_n"] > self.cfg.min_contact_force
            and sum(
                r[f"contact_{n}_n"] > self.cfg.min_contact_force
                for n in ("index", "middle", "ring")
            )
            >= 2
            for r in tail
        )
        requirements = {
            "completed": bool(rows) and len(rows) >= expected_steps,
            "finite": bool(rows) and all(r["finite"] for r in rows),
            "retained": bool(rows) and all(r["retained"] for r in rows),
            "opposed_grasp": contacted,
            "thumb_opposition": len(tail) >= count
            and all(
                r["thumb_opposition_cos"] is not None
                and r["thumb_opposition_cos"] > 0.8
                for r in tail
            ),
            "upright": len(tail) >= count and all(r["tilt_deg"] < 15 for r in tail),
            "near_goal": len(tail) >= count
            and all(abs(r["error_deg"]) < 3 for r in tail),
        }
        return {
            "steps": len(rows),
            "expected_steps": expected_steps,
            "simulation_time_s": len(rows) * self.cfg.control_dt,
            "final_yaw_deg": last.get("yaw_deg"),
            "final_error_deg": last.get("error_deg"),
            "final_tilt_deg": last.get("tilt_deg"),
            "final_thumb_opposition_cos": last.get("thumb_opposition_cos"),
            "max_tilt_deg": max((r["tilt_deg"] for r in rows), default=0),
            "final_position_m": [last.get(f"cube_{a}_m") for a in "xyz"],
            "peak_contact_force_n": max(
                (max(r[f"contact_{f.name}_n"] for f in self.cfg.fingers) for r in rows),
                default=0,
            ),
            "max_center_drift_m": max((r["center_drift_m"] for r in rows), default=0),
            "retained_fraction": sum(r["retained"] for r in rows) / len(rows)
            if rows
            else 0,
            "cube_pose_resets": self.resets,
            "final_contact_forces_n": {
                f.name: last.get(f"contact_{f.name}_n") for f in self.cfg.fingers
            },
            "requirements": requirements,
            "smoke_passed": all(requirements.values()),
        }

    def write(self, directory, expected_steps=0, plot=False):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metrics.json").write_text(
            json.dumps(self.report(expected_steps), indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        if not self.rows:
            return
        with (directory / "telemetry.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)
        if plot:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            times = [r["time_s"] for r in self.rows]
            fig, axes = plt.subplots(
                2, 1, figsize=(10, 6), sharex=True, constrained_layout=True
            )
            axes[0].plot(
                times, [r["yaw_deg"] for r in self.rows], label="Измеренный yaw"
            )
            axes[0].plot(
                times, [r["target_deg"] for r in self.rows], "--", label="Цель"
            )
            axes[0].plot(
                times,
                [r["planned_yaw_deg"] for r in self.rows],
                ":",
                label="План движения пальцев",
            )
            axes[0].set_ylabel("Градусы")
            axes[0].legend()
            for f in self.cfg.fingers:
                axes[1].plot(
                    times, [r[f"contact_{f.name}_n"] for r in self.rows], label=f.name
                )
            axes[1].set_ylabel("Нормальная сила, Н")
            axes[1].set_xlabel("Время, с")
            axes[1].legend()
            for ax in axes:
                ax.grid(alpha=0.3)
            fig.savefig(directory / "trace.png", dpi=160)
            plt.close(fig)
