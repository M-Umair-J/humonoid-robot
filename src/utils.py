"""Shared helpers used by every training script.

Contents
--------
- ``load_config``  : read a YAML config (with optional ``base:`` inheritance) and apply
                     ``key=value`` overrides from the command line.
- ``set_seed``     : seed Python, NumPy and PyTorch so runs are reproducible.
- ``get_device``   : pick ``cuda`` when available (``device: auto``).
- ``make_env``     : create and seed a Gymnasium environment.
- ``CSVLogger``    : append-only CSV writer with the column format documented in README.md
                     and can safely resume a crashed run.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any, Iterable

import gymnasium as gym
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

# Column order documented in README.md ("Log and checkpoint formats").
TRAIN_LOG_COLUMNS = [
    "global_step", "episode", "return", "length", "x_velocity_mean", "x_distance",
    "critic_loss", "actor_loss", "alpha", "entropy", "q_mean", "wall_time",
]
EVAL_LOG_COLUMNS = [
    "global_step", "eval_return_mean", "eval_return_std",
    "eval_length_mean", "eval_x_velocity_mean",
]


# --------------------------------------------------------------------------- config
def _coerce(value: Any) -> Any:
    """PyYAML reads ``1e-4`` as a string (YAML 1.1 quirk). Turn numeric strings into floats."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    """Load a YAML config.

    A config may contain ``base: other.yaml`` (path relative to the config file); the base is
    loaded first and the current file's keys override it. This is how the sweep configs only
    list the one hyperparameter they change.

    ``overrides`` are strings like ``"seed=1"`` or ``"actor_lr=1e-3"`` (values parsed as YAML).
    """
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        merged = load_config(path.parent / base)
        merged.update(cfg)
        cfg = merged
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override '{item}' must look like key=value")
        cfg[key.strip()] = yaml.safe_load(value)
    return {k: _coerce(v) for k, v in cfg.items()}


def run_name_from_config(cfg: dict) -> str:
    """Run naming contract: ``<algo>_<variant>_seed<k>`` (e.g. ``sac_lr1e-3_seed0``)."""
    return f"{cfg['algo']}_{cfg.get('variant', 'default')}_seed{cfg['seed']}"


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# --------------------------------------------------------------------------- runtime
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_env(env_id: str, seed: int | None = None, **kwargs) -> gym.Env:
    """Create a Gymnasium env and seed both its RNG and its action space."""
    env = gym.make(env_id, **kwargs)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def env_start_x(env: gym.Env) -> float:
    """Torso x position right after reset (MuJoCo envs); NaN for envs without ``data.qpos``."""
    data = getattr(env.unwrapped, "data", None)
    return float(data.qpos[0]) if data is not None else math.nan


# --------------------------------------------------------------------------- logging
class CSVLogger:
    """Write rows to a CSV file, flushing after every row so partial runs are never lost.

    With ``resume_step`` set, existing rows with ``global_step > resume_step`` are dropped
    first: those steps were run after the last checkpoint and will be re-run.
    """

    def __init__(self, path: str | Path, columns: list[str], resume_step: int | None = None):
        self.path = Path(path)
        self.columns = columns
        kept: list[dict] = []
        if resume_step is not None and self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as f:
                kept = [r for r in csv.DictReader(f) if float(r["global_step"]) <= resume_step]
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=columns)
        self._writer.writeheader()
        for row in kept:
            self._writer.writerow(row)
        self._file.flush()

    def log(self, row: dict) -> None:
        self._writer.writerow({k: row.get(k, math.nan) for k in self.columns})
        self._file.flush()

    def close(self) -> None:
        self._file.close()
