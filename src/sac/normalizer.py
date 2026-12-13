"""Running mean / standard deviation for observation normalization.

Humanoid's 376 observation values live on very different scales (joint angles of order 1,
contact forces that can reach hundreds). Normalizing each dimension to roughly zero mean and
unit variance can make learning easier. We keep it **optional** (``obs_norm`` in the config)
and run an ablation with and without it, because the original SAC paper does not normalize.

The statistics are updated with every observation collected during training (never during
evaluation) using the parallel variance formula (Chan et al.). Raw observations are stored in
the replay buffer and normalized when a batch is sampled, so old samples always use the
current statistics.
"""

from __future__ import annotations

import numpy as np
import torch


class RunningMeanStd:
    def __init__(self, shape: int | tuple, epsilon: float = 1e-4, clip: float = 10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.clip = clip
        # Device copies of mean/std. They are updated *in place* so that a captured CUDA graph,
        # which remembers tensor addresses, always reads the latest statistics.
        self._dev: tuple[torch.Tensor, torch.Tensor] | None = None
        self._dirty = True

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, *self.mean.shape)
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        self.var = m2 / total
        self.count = total
        self._dirty = True

    def sync(self) -> None:
        """Copy the latest statistics into the device tensors (in place)."""
        if self._dirty and self._dev is not None:
            self._dev[0].copy_(torch.as_tensor(self.mean, dtype=torch.float32))
            self._dev[1].copy_(torch.as_tensor(np.sqrt(self.var + 1e-8), dtype=torch.float32))
            self._dirty = False

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self._dev is None or self._dev[0].device != x.device:
            shape = self.mean.shape
            self._dev = (torch.zeros(shape, device=x.device), torch.ones(shape, device=x.device))
            self._dirty = True
        if not (x.is_cuda and torch.cuda.is_current_stream_capturing()):
            self.sync()
        mean, std = self._dev
        return ((x - mean) / std).clamp(-self.clip, self.clip)

    def normalize_np(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip)

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(),
                "count": self.count, "clip": self.clip}

    def load_state_dict(self, state: dict) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state.get("count", 1.0))
        self.clip = float(state.get("clip", 10.0))
        self._dirty = True
