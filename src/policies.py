"""One loader for every trained agent, so evaluation code does not care which algorithm made it.

    from src.policies import load_any_policy
    policy = load_any_policy("results/sac_default_seed0/checkpoints/step_1000000.pt")  # our SAC
    policy = load_any_policy("results/ppo_default_seed0/checkpoints/step_2000000.zip")  # SB3 PPO
    action = policy(obs)   # deterministic action for one raw (unnormalized) observation

For SB3 PPO, the observation normalization statistics are read from the
``*_vecnormalize.pkl`` file saved next to the ``.zip``.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable

import numpy as np

from src.sac.agent import load_policy as load_sac_policy


def load_sb3_policy(path: str | Path, device: str = "cpu") -> Callable[[np.ndarray], np.ndarray]:
    from stable_baselines3 import PPO, SAC

    path = Path(path)
    algo_cls = PPO if "ppo" in str(path).lower() else SAC
    # SB3 stores the learning-rate and clip-range schedules as pickled functions, i.e. Python
    # bytecode. Our PPO files were saved with Python 3.13; calling that bytecode on another
    # Python version (e.g. 3.12) crashes the interpreter. Schedules only matter for training,
    # so we replace them with constants and the files load on every version.
    # SAC would also allocate its full, empty replay buffer (~6 GB) on loading: shrink it.
    unused = {"buffer_size": 1, "learning_rate": 0.0, "lr_schedule": lambda _: 0.0,
              "clip_range": lambda _: 0.2}
    model = algo_cls.load(str(path), device=device, custom_objects=unused)
    norm_file = path.with_name(path.stem + "_vecnormalize.pkl")
    vec_norm = None
    if norm_file.exists():
        with open(norm_file, "rb") as f:
            vec_norm = pickle.load(f)  # VecNormalize without its venv: we only need obs_rms

    def policy(obs: np.ndarray) -> np.ndarray:
        if vec_norm is not None:
            obs = vec_norm.normalize_obs(obs)
        action, _ = model.predict(obs, deterministic=True)
        return action

    return policy


def load_any_policy(path: str | Path, device: str = "cpu") -> Callable[[np.ndarray], np.ndarray]:
    path = Path(path)
    if path.suffix == ".pt":
        return load_sac_policy(path, device=device)
    if path.suffix == ".zip":
        return load_sb3_policy(path, device=device)
    raise ValueError(f"Unknown checkpoint type: {path}")
