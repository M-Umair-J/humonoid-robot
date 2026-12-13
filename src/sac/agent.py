"""Soft Actor-Critic agent: update rules, temperature tuning, saving and loading.

Objective (maximum entropy RL)
    J(pi) = sum_t E[ r(s_t, a_t) + alpha * H(pi(.|s_t)) ]
    The entropy bonus keeps the policy stochastic, which drives exploration of Humanoid's
    17-dimensional action space and stops the policy collapsing early.

One update (``SACAgent.update``)
    1. Critic: y = r + gamma * (1 - done) * ( min_i Q_targ_i(s', a') - alpha * log pi(a'|s') ),
       a' ~ pi(.|s').  Loss = MSE(Q1(s,a), y) + MSE(Q2(s,a), y).
    2. Actor:  loss = E[ alpha * log pi(a~|s) - min_i Q_i(s, a~) ],  a~ ~ pi(.|s) (reparameterized).
    3. Temperature (if ``alpha: auto``): loss = -log(alpha) * E[ log pi(a~|s) + H_target ],
       with H_target = -dim(A) = -17. Alpha rises when entropy drops below the target and falls
       when it is above it, so we do not have to hand-tune it for Humanoid.
    4. Target networks: theta_targ <- (1 - tau) * theta_targ + tau * theta   (Polyak averaging).

``done`` is the **terminated** flag only. Hitting the 1000-step time limit (truncation) is not
a real terminal state, so we still bootstrap from s' there.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .networks import Actor, TwinQ
from .normalizer import RunningMeanStd


class SACAgent:
    def __init__(self, obs_dim: int, act_dim: int, action_low, action_high, cfg: dict,
                 device: torch.device):
        self.cfg = cfg
        self.device = device
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        hidden = list(cfg["hidden_sizes"])
        self.gamma = float(cfg["gamma"])
        self.tau = float(cfg["tau"])
        self.grad_clip = cfg.get("grad_clip")

        self.actor = Actor(obs_dim, act_dim, hidden, self.action_low, self.action_high).to(device)
        self.critic = TwinQ(obs_dim, act_dim, hidden).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

        # CUDA graphs need "capturable" optimizers (their step counters live on the GPU).
        self.cuda_graphs = bool(cfg.get("cuda_graphs", False)) and device.type == "cuda"
        adam = dict(fused=True, capturable=self.cuda_graphs) if device.type == "cuda" else {}
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(cfg["actor_lr"]), **adam)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(cfg["critic_lr"]), **adam)

        # Temperature alpha. "auto" = learned (SAC v2); a number = fixed alpha (SAC v1 style).
        self.auto_alpha = cfg["alpha"] == "auto"
        init_alpha = float(cfg.get("init_alpha", 1.0)) if self.auto_alpha else float(cfg["alpha"])
        self.log_alpha = torch.tensor(math.log(init_alpha), device=device,
                                      requires_grad=self.auto_alpha)
        te = cfg.get("target_entropy", "auto")
        self.target_entropy = -float(act_dim) if te == "auto" else float(te)
        self.alpha_opt = (torch.optim.Adam([self.log_alpha], lr=float(cfg["alpha_lr"]),
                                           capturable=self.cuda_graphs)
                          if self.auto_alpha else None)

        self.obs_rms = RunningMeanStd(obs_dim) if cfg.get("obs_norm", False) else None
        self._update_graph = None   # set by capture_graphs()
        self._act_graphs = None

    # ------------------------------------------------------------------ helpers
    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.detach().exp()

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return self.obs_rms.normalize(obs) if self.obs_rms is not None else obs

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Pick an action for one observation (NumPy in, NumPy out)."""
        if self._act_graphs is not None:
            self._static_obs.copy_(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            if self.obs_rms is not None:
                self.obs_rms.sync()
            graph, out = self._act_graphs[bool(deterministic)]
            graph.replay()
            return out[0].cpu().numpy()
        t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.actor.act(self.normalize(t), deterministic)[0].cpu().numpy()

    def learn(self, buffer, batch_size: int) -> dict[str, torch.Tensor]:
        """Sample a batch from ``buffer`` and do one update (replaying the CUDA graph if captured)."""
        if self._update_graph is not None:
            buffer.prepare_graph_sampling()
            if self.obs_rms is not None:
                self.obs_rms.sync()
            self._update_graph.replay()
            return self._graph_metrics
        return self.update(buffer.sample(batch_size))

    # ------------------------------------------------------------------ CUDA graphs
    def capture_graphs(self, buffer, batch_size: int, warmup: int = 3) -> None:
        """Record the update step and the action selection as CUDA graphs.

        Why: on this Windows laptop each tiny GPU kernel launch costs ~44 microseconds and one
        SAC update is several hundred kernels, so the GPU sat idle most of the time (about 20 ms
        per update). A CUDA graph records the whole sequence once and replays it with a single
        launch. The maths is identical; only the launch overhead disappears.

        Must be called once there is data in the buffer. The ``warmup`` updates are real
        updates (PyTorch requires a few eager iterations on a side stream before capture).
        """
        if not self.cuda_graphs:
            return
        buffer.prepare_graph_sampling()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                self.update(buffer.sample_graph(batch_size))
        torch.cuda.current_stream().wait_stream(side)
        self._update_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._update_graph):
            self._graph_metrics = self.update(buffer.sample_graph(batch_size))

        self._static_obs = torch.zeros((1, self.obs_dim), device=self.device)
        self._act_graphs = {}
        for det in (False, True):
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup):
                    self.actor.act(self.normalize(self._static_obs), det)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.actor.act(self.normalize(self._static_obs), det)
            self._act_graphs[det] = (graph, out)
        torch.cuda.synchronize()

    def _step(self, opt: torch.optim.Optimizer, loss: torch.Tensor, params) -> None:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(params, float(self.grad_clip))
        opt.step()

    # ------------------------------------------------------------------ learning
    def update(self, batch) -> dict[str, torch.Tensor]:
        """One gradient step on critic, actor and temperature. Returns detached metrics.

        Metrics stay as GPU tensors; converting them with ``float()`` forces a GPU sync, so the
        training loop only does that once per episode.
        """
        obs, act, rew, next_obs, done = batch
        obs, next_obs = self.normalize(obs), self.normalize(next_obs)
        alpha = self.alpha

        # 1. critic
        with torch.no_grad():
            next_act, next_logp = self.actor.sample(next_obs)
            q1_t, q2_t = self.critic_target(next_obs, next_act)
            target = rew + self.gamma * (1.0 - done) * (torch.min(q1_t, q2_t) - alpha * next_logp)
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self._step(self.critic_opt, critic_loss, self.critic.parameters())

        # 2. actor (critic weights frozen so no gradient is wasted on them)
        self.critic.requires_grad_(False)
        new_act, logp = self.actor.sample(obs)
        q1_pi, q2_pi = self.critic(obs, new_act)
        actor_loss = (alpha * logp - torch.min(q1_pi, q2_pi)).mean()
        self._step(self.actor_opt, actor_loss, self.actor.parameters())
        self.critic.requires_grad_(True)

        # 3. temperature
        logp = logp.detach()
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp + self.target_entropy)).mean()
            self._step(self.alpha_opt, alpha_loss, [self.log_alpha])

        # 4. Polyak averaging of the target critic
        with torch.no_grad():
            torch._foreach_lerp_(list(self.critic_target.parameters()),
                                 list(self.critic.parameters()), self.tau)

        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "alpha": self.alpha,
            "entropy": -logp.mean(),
            "q_mean": torch.min(q1, q2).detach().mean(),
        }

    # ------------------------------------------------------------------ checkpoints
    def checkpoint(self, step: int, include_optimizers: bool = False, extra: dict | None = None) -> dict:
        """Checkpoint dict. Keys follow the interface contract in README.md."""
        ckpt = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "obs_rms": self.obs_rms.state_dict() if self.obs_rms is not None else None,
            "config": dict(self.cfg),
            "step": int(step),
            "meta": {
                "obs_dim": self.obs_dim, "act_dim": self.act_dim,
                "action_low": self.action_low.tolist(), "action_high": self.action_high.tolist(),
                "hidden_sizes": list(self.cfg["hidden_sizes"]), "env_id": self.cfg["env_id"],
            },
        }
        if include_optimizers:
            ckpt["optimizers"] = {
                "actor": self.actor_opt.state_dict(),
                "critic": self.critic_opt.state_dict(),
                "alpha": self.alpha_opt.state_dict() if self.alpha_opt else None,
            }
        if extra:
            ckpt.update(extra)
        return ckpt

    def save(self, path: str | Path, step: int, include_optimizers: bool = False,
             extra: dict | None = None) -> None:
        torch.save(self.checkpoint(step, include_optimizers, extra), path)

    def load(self, ckpt: dict) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        if ckpt.get("obs_rms") is not None and self.obs_rms is not None:
            self.obs_rms.load_state_dict(ckpt["obs_rms"])
        opts = ckpt.get("optimizers")
        if opts:
            self.actor_opt.load_state_dict(opts["actor"])
            self.critic_opt.load_state_dict(opts["critic"])
            if self.alpha_opt and opts.get("alpha"):
                self.alpha_opt.load_state_dict(opts["alpha"])


def load_policy(path: str | Path, device: str = "cpu",
                deterministic: bool = True) -> Callable[[np.ndarray], np.ndarray]:
    """Load a saved SAC checkpoint and return ``policy(obs) -> action``.

    This is the function Member B uses for evaluation, robustness tests and videos. It only
    rebuilds the actor (and the observation normalizer if the run used one), so it works on a
    CPU-only machine::

        from src.sac.agent import load_policy
        policy = load_policy("results/sac_default_seed0/checkpoints/step_1000000.pt")
        action = policy(obs)
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    actor = Actor(meta["obs_dim"], meta["act_dim"], meta["hidden_sizes"],
                  meta["action_low"], meta["action_high"]).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    rms = None
    if ckpt.get("obs_rms") is not None:
        rms = RunningMeanStd(meta["obs_dim"])
        rms.load_state_dict(ckpt["obs_rms"])

    def policy(obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if rms is not None:
            x = rms.normalize_np(x).astype(np.float32)
        t = torch.as_tensor(x, device=device).unsqueeze(0)
        return actor.act(t, deterministic)[0].cpu().numpy()

    return policy
