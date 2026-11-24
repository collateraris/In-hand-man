"""Один лежащий на пальцах куб ещё не подтверждает противопоставленный захват."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from anthro_hand.config import HandConfig
from anthro_hand.recording import HandLog


class AnthroRecordingTests(unittest.TestCase):
    def make_log(self, contacts, yaw=0.0, goal=0.0, opposition=0.99):
        cfg = HandConfig()
        log = HandLog(cfg)
        log.reset_boundary()
        for step in range(1, 61):
            log.record(
                step,
                np.array(cfg.cube_initial_position),
                yaw,
                0.0,
                goal,
                "hold",
                np.array(contacts),
                np.zeros((4, 4)),
                np.zeros((4, 4)),
                thumb_opposition=opposition,
            )
        return log

    def test_contacts_on_both_sides_and_completed_run_pass(self):
        log = self.make_log((0.12, 0.0, 0.11, 0.34))
        self.assertTrue(log.report(60)["smoke_passed"])
        self.assertFalse(log.report(61)["smoke_passed"])

    def test_cube_resting_on_forefingers_without_thumb_fails(self):
        report = self.make_log((0.12, 0.11, 0.12, 0.0)).report(60)
        self.assertTrue(report["requirements"]["retained"])
        self.assertFalse(report["requirements"]["opposed_grasp"])
        self.assertFalse(report["smoke_passed"])

    def test_unreached_angle_or_nonfinite_state_cannot_pass(self):
        # Цель 5° не должна проходить за счёт слишком широкого допуска,
        # если объект всё время неподвижен при yaw=0.
        still = self.make_log((0.12, 0.11, 0.12, 0.34), goal=np.radians(5))
        self.assertFalse(still.report(60)["requirements"]["near_goal"])
        log = self.make_log((0.12, 0.11, 0.12, 0.34), goal=np.radians(10))
        self.assertFalse(log.report(60)["requirements"]["near_goal"])
        log = self.make_log((0.12, 0.11, 0.12, 0.34))
        log.record(
            61,
            np.array((np.nan, 0.1, 0.5)),
            0.0,
            0.0,
            0.0,
            "hold",
            np.ones(4),
            np.zeros((4, 4)),
            np.zeros((4, 4)),
        )
        self.assertFalse(log.report(61)["smoke_passed"])

    def test_contact_without_opposed_pad_orientation_cannot_pass(self):
        # Сфера может сжимать куб любой стороной. Требование направления
        # подушечки отличает функциональное противопоставление от этого случая.
        report = self.make_log((0.12, 0.11, 0.12, 0.34), opposition=-0.4).report(60)
        self.assertTrue(report["requirements"]["opposed_grasp"])
        self.assertFalse(report["requirements"]["thumb_opposition"])
        self.assertFalse(report["smoke_passed"])


if __name__ == "__main__":
    unittest.main()
