"""Acceptance checks must measure physical motion, including reset boundaries."""

import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from scripts.demo_metrics import DemoMetrics


def orientation(degrees):
    half_angle = math.radians(degrees) / 2
    return [math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)]


class DemoMetricsTests(unittest.TestCase):
    def setUp(self):
        self.metrics = DemoMetrics(seed=42, checkpoint_sha256="test-checkpoint", step_dt=1 / 30)

    def record(self, step, degrees=0.0, **flags):
        sample = dict(
            step=step,
            position=[0.0, -0.17, 0.52],
            orientation=orientation(degrees),
            goal_orientation=orientation(45.0),
            goal_distance=0.01,
            goal_reached=False,
            dropped=False,
            timed_out=False,
            finite=True,
        )
        sample.update(flags)
        self.metrics.record(**sample)

    def test_goal_and_held_rotation_pass_with_files(self):
        self.record(1)
        self.record(2, 30, goal_reached=True)
        with tempfile.TemporaryDirectory() as directory:
            report = self.metrics.write(Path(directory), expected_steps=2)
            self.assertTrue(report["smoke_passed"])
            self.assertEqual(report, json.loads((Path(directory) / "metrics.json").read_text()))
            with (Path(directory) / "telemetry.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(float(rows[1]["segment_rotation_deg"]), 30)

    def test_reset_teleport_does_not_count_as_rotation(self):
        self.record(1)
        self.record(2, dropped=True, goal_reached=True)
        self.record(3, 150)
        self.record(4, 150, timed_out=True)
        self.record(5, 0)
        self.record(6, 0)
        report = self.metrics.report()
        self.assertAlmostEqual(report["max_segment_rotation_deg"], 0)
        self.assertEqual(report["goals_reached"], 0)
        self.assertEqual(report["drops"], 1)
        self.assertEqual(report["timeouts"], 1)
        self.assertFalse(report["smoke_passed"])

    def test_quaternion_sign_and_scale_do_not_count_as_motion(self):
        self.record(1, 40)
        self.record(2, orientation=[-2 * value for value in orientation(40)])
        self.assertLess(self.metrics.report()["max_segment_rotation_deg"], 1e-5)

    def test_manual_reset_boundary_does_not_add_step_or_rotation(self):
        self.record(1)
        self.metrics.end_segment()
        self.assertEqual(self.metrics.report()["steps"], 1)
        self.record(2, 150)
        self.record(3, 150)
        report = self.metrics.report(expected_steps=3)
        self.assertEqual(report["steps"], 3)
        self.assertEqual(report["timeouts"], 0)
        self.assertAlmostEqual(report["max_segment_rotation_deg"], 0)

    def test_static_hold_even_with_goal_fails(self):
        self.record(1, goal_reached=True)
        self.record(2)
        report = self.metrics.report(expected_steps=2)
        self.assertEqual(report["hold_fraction"], 1.0)
        self.assertFalse(report["smoke_passed"])
        self.assertIn("held_rotation_at_least_20_deg", report["failure_reasons"])

    def test_finite_flag_and_actual_nan_both_fail(self):
        self.record(1)
        self.record(2, 30, goal_reached=True, finite=False)
        self.record(3, position=[float("nan"), 0.0, 0.5])
        report = self.metrics.report()
        self.assertFalse(report["finite"])
        self.assertFalse(report["smoke_passed"])
        self.assertEqual(report["goals_reached"], 0)
        with tempfile.TemporaryDirectory() as directory:
            self.metrics.write(Path(directory))
            json.loads((Path(directory) / "metrics.json").read_text())

    def test_incomplete_run_or_missing_goal_cannot_pass(self):
        self.record(1)
        self.record(2, 45)
        report = self.metrics.report(expected_steps=3)
        self.assertFalse(report["smoke_passed"])
        self.assertIn("expected_steps_completed", report["failure_reasons"])
        self.assertIn("at_least_one_goal_reached", report["failure_reasons"])

    def test_poor_hold_fraction_cannot_pass(self):
        self.record(1)
        self.record(2, 45, goal_reached=True)
        self.record(3, dropped=True)
        report = self.metrics.report()
        self.assertAlmostEqual(report["hold_fraction"], 2 / 3)
        self.assertFalse(report["smoke_passed"])


if __name__ == "__main__":
    unittest.main()
