"""Memory-efficient experience replay buffer for SAC, stored as torch tensors (GPU by default).

Why not the textbook buffer?
    The textbook buffer stores ``(s, a, r, s', done)`` with two full observation arrays. For
    Humanoid (376 float32 values per observation) and 1,000,000 transitions that is about
    **3.0 GB**, which would let only one or two runs fit in RAM or on our 8 GB GPU at a time.

What we do instead
    Consecutive transitions share observations: the next observation of step ``i`` is the
    observation of step ``i + 1``. So each observation is stored **once** (about **1.5 GB**
    for 1M transitions) and every transition keeps an index ``next_idx[i]`` pointing at the row
    that holds its next observation:

    - normal step              -> ``next_idx[i] = i + 1`` (wrapping around the ring)
    - episode **terminated**   -> ``next_idx[i] = i``. The value is never used because the
                                  target is multiplied by ``(1 - done) = 0``.
    - episode **truncated**    -> the true next observation is needed (we still bootstrap at
                                  the 1000-step time limit), so it is written into a small
                                  extra region at the end of the observation tensor and
                                  ``next_idx[i]`` points there.

    The newest transition's next observation is only written on the following ``add``, so it
    is excluded from sampling until then (one transition out of up to a million).

    Keeping the buffer on the GPU also means a sampled batch never has to be copied from the
    CPU, which speeds up the update step.
"""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int, device: torch.device,
                 extra_slots: int | None = None):
        self.capacity = int(capacity)
        self.device = device
        # Truncated episodes need their final observation stored separately. Episodes are only
        # truncated at the time limit (1000 steps for Humanoid, 200 for Pendulum), so the number
        # of truncations inside the buffer is at most capacity / 200; capacity / 50 is safe.
        self.extra_slots = int(extra_slots or max(1000, self.capacity // 50))
        f32 = dict(dtype=torch.float32, device=device)
        self.obs = torch.zeros((self.capacity + self.extra_slots, obs_dim), **f32)
        self.act = torch.zeros((self.capacity, act_dim), **f32)
        self.rew = torch.zeros(self.capacity, **f32)
        self.done = torch.zeros(self.capacity, **f32)
        self.next_idx = torch.zeros(self.capacity, dtype=torch.long, device=device)
        self.ptr = 0
        self.size = 0
        self._extra_ptr = 0
        self._newest_open = False  # newest transition still waiting for its next observation

    def __len__(self) -> int:
        return self.size

    def nbytes(self) -> int:
        tensors = (self.obs, self.act, self.rew, self.done, self.next_idx)
        return sum(t.element_size() * t.nelement() for t in tensors)

    def add(self, obs: np.ndarray, action: np.ndarray, reward: float, next_obs: np.ndarray,
            terminated: bool, truncated: bool) -> None:
        i = self.ptr
        self.obs[i] = torch.as_tensor(obs, dtype=torch.float32)
        self.act[i] = torch.as_tensor(action, dtype=torch.float32)
        self.rew[i] = float(reward)
        self.done[i] = float(terminated)
        if terminated:
            self.next_idx[i] = i
        elif truncated:
            j = self.capacity + self._extra_ptr
            self.obs[j] = torch.as_tensor(next_obs, dtype=torch.float32)
            self.next_idx[i] = j
            self._extra_ptr = (self._extra_ptr + 1) % self.extra_slots
        else:
            self.next_idx[i] = (i + 1) % self.capacity
        self._newest_open = not (terminated or truncated)
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _range(self) -> tuple[int, int]:
        """(index of oldest transition, number of sampleable transitions)."""
        n_valid = self.size - (1 if self._newest_open else 0)
        if n_valid <= 0:
            raise RuntimeError("Replay buffer has no complete transitions yet")
        return (self.ptr - self.size) % self.capacity, n_valid

    def _gather(self, idx: torch.Tensor):
        return (self.obs[idx], self.act[idx], self.rew[idx],
                self.obs[self.next_idx[idx]], self.done[idx])

    def sample(self, batch_size: int):
        """Uniformly sample a batch. Returns ``(obs, act, rew, next_obs, done)`` tensors."""
        oldest, n_valid = self._range()
        offsets = torch.randint(0, n_valid, (batch_size,), device=self.device)
        return self._gather((oldest + offsets) % self.capacity)

    # ---------------------------------------------------------------- CUDA-graph sampling
    # A CUDA graph replays fixed kernels with fixed arguments, so the sampling range cannot be
    # a Python number baked into the graph. Instead it lives in a small device tensor that is
    # refreshed (in place) by ``prepare_graph_sampling`` before every replay.
    def prepare_graph_sampling(self) -> None:
        if not hasattr(self, "_range_t"):
            self._range_t = torch.zeros(2, dtype=torch.long, device=self.device)
        self._range_t.copy_(torch.tensor(self._range(), dtype=torch.long))

    def sample_graph(self, batch_size: int):
        """Same distribution as ``sample`` but safe to capture in a CUDA graph."""
        oldest, n_valid = self._range_t[0], self._range_t[1]
        u = torch.rand(batch_size, device=self.device)
        offsets = torch.minimum((u * n_valid).long(), n_valid - 1)
        return self._gather((oldest + offsets) % self.capacity)
