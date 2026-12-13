"""Shared pieces for the Stable-Baselines3 comparison runs (PPO and reference SAC).

``ContractCallback`` makes SB3 runs write exactly the same files as our own SAC
(``train_log.csv``, ``eval_log.csv``, ``checkpoints/step_N.zip``), so Member B's plotting and
evaluation code can treat every algorithm the same way.

Loss columns are mapped from SB3's logger where an equivalent exists:

=============  =========================  ===============================
contract       SB3 SAC                    SB3 PPO
=============  =========================  ===============================
critic_loss    train/critic_loss          train/value_loss
actor_loss     train/actor_loss           train/policy_gradient_loss
alpha          train/ent_coef             (none, NaN)
entropy        (none, NaN)                -train/entropy_loss
q_mean         (none, NaN)                (none, NaN)
=============  =========================  ===============================
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from src.utils import EVAL_LOG_COLUMNS, TRAIN_LOG_COLUMNS, CSVLogger, make_env

EVAL_SEED_OFFSET = 10_000

LOSS_MAP = {
    "sac": {"critic_loss": ("train/critic_loss", 1.0), "actor_loss": ("train/actor_loss", 1.0),
            "alpha": ("train/ent_coef", 1.0)},
    "ppo": {"critic_loss": ("train/value_loss", 1.0),
            "actor_loss": ("train/policy_gradient_loss", 1.0),
            "entropy": ("train/entropy_loss", -1.0)},
}


class ContractCallback(BaseCallback):
    def __init__(self, cfg: dict, run_dir: Path, verbose: int = 0):
        super().__init__(verbose)
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.loss_map = LOSS_MAP[cfg["algo"].replace("sb3", "").strip("_")]
        self.eval_freq = int(cfg["eval_freq"])
        self.ckpt_freq = int(cfg["checkpoint_freq"])
        self.print_freq = int(cfg.get("print_freq", 10000))

    # ------------------------------------------------------------------ setup
    def _on_training_start(self) -> None:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.train_log = CSVLogger(self.run_dir / "train_log.csv", TRAIN_LOG_COLUMNS)
        self.eval_log = CSVLogger(self.run_dir / "eval_log.csv", EVAL_LOG_COLUMNS)
        n = self.training_env.num_envs
        self.vel_sum = np.zeros(n)
        self.episode = 0
        self.last_losses: dict[str, float] = {}
        self.eval_env = make_env(self.cfg["env_id"], int(self.cfg["seed"]) + EVAL_SEED_OFFSET,
                                 **(self.cfg.get("env_kwargs") or {}))
        self.next_eval, self.next_ckpt, self.next_print = self.eval_freq, self.ckpt_freq, self.print_freq
        self.best_eval = -math.inf
        self.t0 = time.time()
        self.t_print, self.step_print = self.t0, 0

    # ------------------------------------------------------------------ per step
    def _on_step(self) -> bool:
        values = self.model.logger.name_to_value
        for col, (key, sign) in self.loss_map.items():
            if key in values:
                self.last_losses[col] = sign * float(values[key])

        infos, dones = self.locals["infos"], self.locals["dones"]
        for i, info in enumerate(infos):
            self.vel_sum[i] += info.get("x_velocity", 0.0)
            if dones[i] and "episode" in info:  # "episode" is added by SB3's Monitor wrapper
                self.episode += 1
                length = int(info["episode"]["l"])
                self.train_log.log({
                    "global_step": self.num_timesteps, "episode": self.episode,
                    "return": float(info["episode"]["r"]), "length": length,
                    "x_velocity_mean": self.vel_sum[i] / max(length, 1),
                    # Reset noise is 0.01, so the final x position is the distance travelled.
                    "x_distance": info.get("x_position", math.nan),
                    "wall_time": time.time() - self.t0, **self.last_losses,
                })
                self.vel_sum[i] = 0.0

        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_freq
            res = self.evaluate()
            self.eval_log.log({"global_step": self.num_timesteps, **res})
            if res["eval_return_mean"] > self.best_eval:
                self.best_eval = res["eval_return_mean"]
                self.save(self.ckpt_dir / "best")
        if self.num_timesteps >= self.next_ckpt:
            self.next_ckpt += self.ckpt_freq
            self.save(self.ckpt_dir / f"step_{self.num_timesteps}")
        if self.num_timesteps >= self.next_print:
            self.next_print += self.print_freq
            now = time.time()
            sps = (self.num_timesteps - self.step_print) / (now - self.t_print)
            eta = (self.model._total_timesteps - self.num_timesteps) / max(sps, 1e-9) / 3600
            print(f"step {self.num_timesteps:>8d} | episodes {self.episode:>6d} | "
                  f"best eval {self.best_eval:8.1f} | {sps:6.1f} steps/s | ETA {eta:5.2f} h",
                  flush=True)
            self.t_print, self.step_print = now, self.num_timesteps
        return True

    def _on_training_end(self) -> None:
        self.save(self.ckpt_dir / f"step_{self.num_timesteps}")
        self.train_log.close()
        self.eval_log.close()
        self.eval_env.close()

    # ------------------------------------------------------------------ helpers
    def save(self, path: Path) -> None:
        """Save the model (``.zip``) and, for PPO, the VecNormalize statistics next to it."""
        self.model.save(str(path) + ".zip")
        vec_norm = self.model.get_vec_normalize_env()
        if vec_norm is not None:
            vec_norm.save(str(path) + "_vecnormalize.pkl")

    def evaluate(self) -> dict:
        vec_norm = self.model.get_vec_normalize_env()
        returns, lengths, velocities = [], [], []
        for ep in range(int(self.cfg["eval_episodes"])):
            obs, _ = self.eval_env.reset(seed=int(self.cfg["seed"]) + EVAL_SEED_OFFSET + ep)
            done, ep_ret, ep_len, vel = False, 0.0, 0, []
            while not done:
                model_obs = vec_norm.normalize_obs(obs) if vec_norm is not None else obs
                action, _ = self.model.predict(model_obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                ep_ret += reward
                ep_len += 1
                vel.append(info.get("x_velocity", math.nan))
                done = terminated or truncated
            returns.append(ep_ret)
            lengths.append(ep_len)
            velocities.append(float(np.mean(vel)))
        return {"eval_return_mean": float(np.mean(returns)), "eval_return_std": float(np.std(returns)),
                "eval_length_mean": float(np.mean(lengths)),
                "eval_x_velocity_mean": float(np.mean(velocities))}
