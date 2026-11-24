"""Simulator-independent telemetry and acceptance checks for the in-hand demo.

Orientations use Isaac Lab 2.x's quaternion order: (w, x, y, z). Record the
physical state *before* an environment auto-reset, including its done flags.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def _normalized_quaternion(values: list[float]) -> tuple[float, ...] | None:
    if len(values) != 4:
        raise ValueError("A WXYZ quaternion must have four components.")
    if not all(math.isfinite(value) for value in values):
        return None
    norm = math.hypot(*values)
    if norm < 1e-12:
        return None
    return tuple(value / norm for value in values)


def _rotation_degrees(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    # q and -q describe the same physical orientation.
    dot = abs(sum(a * b for a, b in zip(first, second)))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


class DemoMetrics:
    """Collect one sample per control step and reject misleading smoke passes."""

    def __init__(self, seed: int, checkpoint_sha256: str, step_dt: float):
        if not math.isfinite(step_dt) or step_dt <= 0:
            raise ValueError("step_dt must be finite and positive.")
        self.seed = seed
        self.checkpoint_sha256 = checkpoint_sha256
        self.step_dt = step_dt
        self._samples: list[dict] = []
        self._segment_start: tuple[float, ...] | None = None
        self._max_segment_rotation_deg = 0.0

    def end_segment(self) -> None:
        """Mark a manual reset boundary without inventing a control step."""
        self._segment_start = None

    def record(
        self,
        *,
        step: int,
        position: list[float],
        orientation: list[float],
        goal_orientation: list[float],
        goal_distance: float,
        goal_reached: bool,
        dropped: bool,
        timed_out: bool,
        finite: bool,
    ) -> None:
        if step < 0 or (self._samples and step <= self._samples[-1]["step"]):
            raise ValueError("step must be nonnegative and strictly increasing.")
        if len(position) != 3:
            raise ValueError("position must have three components.")
        quaternion = _normalized_quaternion(orientation)
        goal_quaternion = _normalized_quaternion(goal_orientation)
        valid = bool(
            finite
            and quaternion is not None
            and goal_quaternion is not None
            and all(math.isfinite(value) for value in position)
            and math.isfinite(goal_distance)
        )
        held = valid and not dropped
        rotation = 0.0
        if held:
            if self._segment_start is None:
                self._segment_start = quaternion
            rotation = _rotation_degrees(self._segment_start, quaternion)
            self._max_segment_rotation_deg = max(self._max_segment_rotation_deg, rotation)
        if not held or timed_out:
            # The next observation belongs to a new physical episode. Never
            # interpret the teleport during reset as manipulation by fingers.
            self._segment_start = None

        row = {
            "step": step,
            "simulation_time_s": (len(self._samples) + 1) * self.step_dt,
            "position_x": position[0],
            "position_y": position[1],
            "position_z": position[2],
            "orientation_w": orientation[0],
            "orientation_x": orientation[1],
            "orientation_y": orientation[2],
            "orientation_z": orientation[3],
            "goal_orientation_w": goal_orientation[0],
            "goal_orientation_x": goal_orientation[1],
            "goal_orientation_y": goal_orientation[2],
            "goal_orientation_z": goal_orientation[3],
            "goal_distance_m": goal_distance,
            "goal_error_deg": _rotation_degrees(quaternion, goal_quaternion) if valid else "",
            "segment_rotation_deg": rotation,
            "goal_reached": bool(goal_reached and held),
            "dropped": bool(dropped),
            "timed_out": bool(timed_out),
            "finite": valid,
            "held": held,
        }
        self._samples.append(row)

    def report(self, expected_steps: int = 0) -> dict:
        if expected_steps < 0:
            raise ValueError("expected_steps must be nonnegative.")
        steps = len(self._samples)
        finite = steps > 0 and all(row["finite"] for row in self._samples)
        held_steps = sum(row["held"] for row in self._samples)
        goals = sum(row["goal_reached"] for row in self._samples)
        hold_fraction = held_steps / steps if steps else 0.0
        requirements = {
            "expected_steps_completed": steps > 0 and steps >= expected_steps,
            "all_samples_finite": finite,
            "hold_fraction_at_least_0_80": hold_fraction >= 0.8,
            "held_rotation_at_least_20_deg": self._max_segment_rotation_deg >= 20.0 - 1e-9,
            "at_least_one_goal_reached": goals >= 1,
        }
        return {
            "seed": self.seed,
            "checkpoint_sha256": self.checkpoint_sha256,
            "step_dt": self.step_dt,
            "steps": steps,
            "expected_steps": expected_steps,
            "simulation_time_s": steps * self.step_dt,
            "goals_reached": goals,
            "drops": sum(row["dropped"] for row in self._samples),
            "timeouts": sum(row["timed_out"] for row in self._samples),
            "finite": finite,
            "held_steps": held_steps,
            "hold_fraction": hold_fraction,
            "max_segment_rotation_deg": self._max_segment_rotation_deg,
            "smoke_passed": all(requirements.values()),
            "requirements": requirements,
            "failure_reasons": [name for name, passed in requirements.items() if not passed],
        }

    def write(self, output_dir: Path, expected_steps: int = 0) -> dict:
        """Write reproducible summary JSON and one CSV row per physical step."""
        report = self.report(expected_steps)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        fields = [
            "step",
            "simulation_time_s",
            "position_x",
            "position_y",
            "position_z",
            "orientation_w",
            "orientation_x",
            "orientation_y",
            "orientation_z",
            "goal_orientation_w",
            "goal_orientation_x",
            "goal_orientation_y",
            "goal_orientation_z",
            "goal_distance_m",
            "goal_error_deg",
            "segment_rotation_deg",
            "goal_reached",
            "dropped",
            "timed_out",
            "finite",
            "held",
        ]
        with (output_dir / "telemetry.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self._samples)
        return report
