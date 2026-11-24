"""Deterministic Torch inference for the official Allegro Direct checkpoint.

Matches NVIDIA rl_games commit 6b3534f29568158e9e29ec8bf83cc88fce5f0cae:
``algos_torch/running_mean_std.py`` (epsilon, float conversion, clipping),
``network_builder.py`` (ELU MLP), and ``players.py`` (clipped mean action).
The initial observation clipping matches Isaac Lab 2.3's RL-Games wrapper.
The caller must verify the official checkpoint checksum before loading it.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class OfficialAllegroPolicy(nn.Module):
    """Frozen actor: 124 raw task observations to 16 actions in [-1, 1]."""

    observation_size = 124
    action_size = 16

    def __init__(self, checkpoint_path: Path | str, device: str | torch.device):
        super().__init__()
        # This verified upstream checkpoint includes optimizer state and NumPy
        # metadata; match upstream's explicit weights_only=False loading mode.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["model"]
        self.register_buffer("running_mean", state["running_mean_std.running_mean"].float().clone())
        self.register_buffer("running_var", state["running_mean_std.running_var"].float().clone())
        if self.running_mean.shape != (124,) or self.running_var.shape != (124,):
            raise ValueError(
                "The official Allegro Direct checkpoint requires 124 observation statistics."
            )
        if (
            not torch.isfinite(self.running_mean).all()
            or not torch.isfinite(self.running_var).all()
        ):
            raise ValueError("Checkpoint observation statistics are non-finite.")
        if (self.running_var < 0).any():
            raise ValueError("Checkpoint observation variances must be nonnegative.")

        sizes = (124, 1024, 512, 256, 128)
        layers: list[nn.Module] = []
        for incoming, outgoing in zip(sizes, sizes[1:]):
            layers.extend((nn.Linear(incoming, outgoing), nn.ELU()))
        self.actor_mlp = nn.Sequential(*layers)
        self.mu = nn.Linear(128, 16)
        self.actor_mlp.load_state_dict(
            {
                name.removeprefix("a2c_network.actor_mlp."): value
                for name, value in state.items()
                if name.startswith("a2c_network.actor_mlp.")
            },
            strict=True,
        )
        self.mu.load_state_dict(
            {
                name.removeprefix("a2c_network.mu."): value
                for name, value in state.items()
                if name.startswith("a2c_network.mu.")
            },
            strict=True,
        )
        self.to(device)
        self.requires_grad_(False)
        self.eval()

    @torch.inference_mode()
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim != 2 or observations.shape[1] != self.observation_size:
            raise ValueError(
                f"Expected observations of shape (N, 124), got {tuple(observations.shape)}."
            )
        observations = observations.to(device=self.running_mean.device, dtype=torch.float32)
        observations = torch.clamp(observations, min=-5.0, max=5.0)
        normalized = (observations - self.running_mean) / torch.sqrt(self.running_var + 1e-5)
        normalized = torch.clamp(normalized, min=-5.0, max=5.0)
        return torch.clamp(self.mu(self.actor_mlp(normalized)), min=-1.0, max=1.0)
