"""Ошибки задания ловятся до запуска Isaac Sim и загрузки GPU-плагинов."""

import math
import unittest
from dataclasses import replace

from scripts.anthro_hand.config import HandConfig


class AnthroConfigTests(unittest.TestCase):
    def test_default_and_zero_posture_experiment_are_valid(self):
        HandConfig().validate()
        replace(HandConfig(), posture_stiffness=0.0).validate()

    def test_invalid_posture_stiffness_is_rejected(self):
        for value in (-0.1, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(HandConfig(), posture_stiffness=value).validate()

    def test_nonfinite_or_out_of_range_target_is_rejected(self):
        for value in (math.nan, math.inf, -math.inf, -10.1, 10.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(HandConfig(), target_degrees=value).validate()

    def test_target_respects_configured_limit_in_both_directions(self):
        for value in (-3.0, 3.0):
            replace(HandConfig(), angle_limit_degrees=3.0, target_degrees=value).validate()
        with self.assertRaises(ValueError):
            replace(HandConfig(), angle_limit_degrees=3.0, target_degrees=3.1).validate()


if __name__ == "__main__":
    unittest.main()
