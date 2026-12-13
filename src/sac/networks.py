"""Neural networks for Soft Actor-Critic.

Actor
    A squashed Gaussian policy. The network outputs a mean and a log standard deviation for
    each of the action dimensions (17 for Humanoid). An action is drawn with the
    reparameterization trick, ``u = mean + std * eps``, squashed with ``tanh`` into (-1, 1) and
    rescaled to the environment's bounds (+-0.4 for Humanoid). The log-probability is corrected
    for the tanh change of variables (Haarnoja et al., 2018, Appendix C).

TwinQ
    Two independent Q-networks Q1(s, a), Q2(s, a). Using the minimum of the two when building
    targets (clipped double-Q) counters the overestimation bias that a single max/expectation
    over a learned Q-function produces (the same idea as Double DQN).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0  # values from the original SAC implementation
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def mlp(in_dim: int, hidden_sizes: list[int], out_dim: int | None = None) -> nn.Sequential:
    """Fully connected ReLU network. With ``out_dim=None`` the last layer is a hidden layer."""
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden_sizes:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    if out_dim is not None:
        layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Squashed Gaussian policy pi(a|s)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: list[int],
                 action_low, action_high):
        super().__init__()
        self.body = mlp(obs_dim, hidden_sizes)
        self.mean_head = nn.Linear(hidden_sizes[-1], act_dim)
        self.log_std_head = nn.Linear(hidden_sizes[-1], act_dim)
        low = torch.as_tensor(action_low, dtype=torch.float32)
        high = torch.as_tensor(action_high, dtype=torch.float32)
        # Buffers move with .to(device) and are saved in the state_dict.
        self.register_buffer("action_scale", (high - low) / 2.0)
        self.register_buffer("action_bias", (high + low) / 2.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a reparameterized action (differentiable) and its log-probability."""
        mean, log_std = self(obs)
        # Reparameterization trick: u = mean + std * eps, eps ~ N(0, I). Written out by hand
        # (instead of torch.distributions.Normal) because Normal's argument validation forces a
        # GPU->CPU sync, which is not allowed inside a CUDA graph.
        eps = torch.randn_like(mean)
        u = mean + log_std.exp() * eps
        action = torch.tanh(u) * self.action_scale + self.action_bias
        # log N(u; mean, std) = -eps^2/2 - log std - log(2 pi)/2
        gauss_logp = -0.5 * eps.pow(2) - log_std - _HALF_LOG_2PI
        # log pi(a|s) = log N(u) - sum log |da/du|,  da/du = scale * (1 - tanh(u)^2).
        # log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u))  -- numerically stable form.
        log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u)) + torch.log(self.action_scale)
        log_prob = (gauss_logp - log_det).sum(dim=-1)
        return action, log_prob

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Action used to interact with the environment (no gradients).

        Deterministic mode (evaluation) uses the mean of the Gaussian, squashed and scaled.
        """
        if deterministic:
            mean, _ = self(obs)
            return torch.tanh(mean) * self.action_scale + self.action_bias
        action, _ = self.sample(obs)
        return action


class TwinQ(nn.Module):
    """Two Q-networks with identical architecture but independent weights."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: list[int]):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, hidden_sizes, 1)
        self.q2 = mlp(obs_dim + act_dim, hidden_sizes, 1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)
