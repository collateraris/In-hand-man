"""Check the real checkpoint against an independent actor evaluation formula."""

from pathlib import Path
import unittest

try:
    import torch
    from torch.nn import functional as F
    from scripts.pretrained_policy import OfficialAllegroPolicy
except ModuleNotFoundError:
    torch = None


CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints/allegro-repose.pth"


@unittest.skipIf(
    torch is None or not CHECKPOINT.is_file(),
    "Requires Torch and the downloaded official checkpoint.",
)
class PretrainedPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["model"]
        cls.policy = OfficialAllegroPolicy(CHECKPOINT, device="cpu")

    @classmethod
    def reference(cls, observations):
        state = cls.state
        # Keep this direct formula separate from the module's registered layers.
        value = observations.clamp(-5.0, 5.0)
        mean = state["running_mean_std.running_mean"].float()
        variance = state["running_mean_std.running_var"].float()
        value = ((value - mean) / (variance + 1e-5).sqrt()).clamp(-5.0, 5.0)
        for index in (0, 2, 4, 6):
            prefix = f"a2c_network.actor_mlp.{index}"
            value = F.elu(F.linear(value, state[prefix + ".weight"], state[prefix + ".bias"]))
        return F.linear(value, state["a2c_network.mu.weight"], state["a2c_network.mu.bias"]).clamp(
            -1.0, 1.0
        )

    def test_real_checkpoint_matches_reference_for_normal_and_extreme_observations(self):
        generator = torch.Generator().manual_seed(912)
        observations = torch.cat(
            (
                torch.zeros(1, 124),
                torch.randn(7, 124, generator=generator),
                torch.full((1, 124), -1e4),
                torch.full((1, 124), 1e4),
                self.state["running_mean_std.running_mean"].float().unsqueeze(0),
            )
        )
        original = observations.clone()
        actions = self.policy(observations)
        torch.testing.assert_close(actions, self.reference(observations), rtol=0, atol=0)
        self.assertEqual(actions.shape, (11, 16))
        self.assertFalse(actions.requires_grad)
        self.assertTrue(torch.isfinite(actions).all())
        self.assertTrue((actions.abs() <= 1).all())
        torch.testing.assert_close(observations, original, rtol=0, atol=0)

    def test_repeat_calls_are_deterministic_and_leave_statistics_frozen(self):
        observations = torch.ones(1, 124)
        mean = self.policy.running_mean.clone()
        variance = self.policy.running_var.clone()
        torch.testing.assert_close(
            self.policy(observations), self.policy(observations), rtol=0, atol=0
        )
        torch.testing.assert_close(self.policy.running_mean, mean, rtol=0, atol=0)
        torch.testing.assert_close(self.policy.running_var, variance, rtol=0, atol=0)

    def test_incorrect_observation_shape_fails(self):
        for shape in ((124,), (1, 123), (1, 1, 124)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                self.policy(torch.zeros(shape))


if __name__ == "__main__":
    unittest.main()
