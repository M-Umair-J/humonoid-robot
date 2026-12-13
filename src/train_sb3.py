"""Train the Stable-Baselines3 comparison agents: PPO (on-policy) and SAC (reference).

Usage (from the project root)::

    python -m src.train_sb3 --config configs/ppo_default.yaml
    python -m src.train_sb3 --config configs/sb3sac_default.yaml

PPO is our on-policy comparison: stable and parallel, but sample-inefficient. SB3-SAC is a
trusted implementation used as a correctness check for our own SAC (same hyperparameters).
Both write the same output files as ``src.train_sac`` (see ``src/sb3_common.py``), plus SB3's
own ``sb3_logs/progress.csv`` and TensorBoard logs.
"""

from __future__ import annotations

import argparse

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from src.sb3_common import ContractCallback
from src.utils import RESULTS_DIR, get_device, load_config, run_name_from_config, save_config, set_seed


def linear_schedule(initial: float):
    """Learning rate that decays linearly from ``initial`` to 0 over training."""
    return lambda progress_remaining: progress_remaining * initial


def build_ppo(cfg: dict, env, log_path: str) -> PPO:
    lr = float(cfg["learning_rate"])
    return PPO(
        "MlpPolicy", env,
        learning_rate=linear_schedule(lr) if cfg.get("lr_schedule") == "linear" else lr,
        n_steps=int(cfg["n_steps"]), batch_size=int(cfg["batch_size"]),
        n_epochs=int(cfg["n_epochs"]), gamma=float(cfg["gamma"]),
        gae_lambda=float(cfg["gae_lambda"]), clip_range=float(cfg["clip_range"]),
        ent_coef=float(cfg["ent_coef"]), vf_coef=float(cfg["vf_coef"]),
        max_grad_norm=float(cfg["max_grad_norm"]),
        policy_kwargs=dict(net_arch=dict(pi=list(cfg["net_arch"]), vf=list(cfg["net_arch"])),
                           activation_fn=torch.nn.ReLU, log_std_init=float(cfg["log_std_init"])),
        seed=int(cfg["seed"]), device=get_device(cfg.get("device", "cpu")), verbose=0,
        tensorboard_log=None,
    )


def build_sac(cfg: dict, env) -> SAC:
    return SAC(
        "MlpPolicy", env,
        learning_rate=float(cfg["learning_rate"]), buffer_size=int(cfg["buffer_size"]),
        learning_starts=int(cfg["learning_starts"]), batch_size=int(cfg["batch_size"]),
        tau=float(cfg["tau"]), gamma=float(cfg["gamma"]),
        train_freq=int(cfg["train_freq"]), gradient_steps=int(cfg["gradient_steps"]),
        ent_coef=cfg["ent_coef"], target_entropy=cfg.get("target_entropy", "auto"),
        policy_kwargs=dict(net_arch=list(cfg["net_arch"])),
        seed=int(cfg["seed"]), device=get_device(cfg.get("device", "auto")), verbose=0,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    cfg = load_config(args.config, args.set)
    run_name = args.run_name or run_name_from_config(cfg)
    run_dir = RESULTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    set_seed(int(cfg["seed"]))
    torch.set_num_threads(int(cfg.get("torch_threads", 1)))

    n_envs = int(cfg.get("n_envs", 1))
    # "dummy" steps all envs in this process (low RAM; a Humanoid step is only ~0.2 ms),
    # "subproc" gives each env its own process (faster, but every worker loads PyTorch).
    vec_cls = SubprocVecEnv if cfg.get("vec_env", "dummy") == "subproc" and n_envs > 1 else DummyVecEnv
    env = make_vec_env(cfg["env_id"], n_envs=n_envs, seed=int(cfg["seed"]),
                       env_kwargs=cfg.get("env_kwargs") or {}, vec_env_cls=vec_cls)
    if cfg.get("vec_normalize", False):
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=float(cfg["gamma"]))

    algo = cfg["algo"]
    model = build_ppo(cfg, env, str(run_dir)) if algo == "ppo" else build_sac(cfg, env)
    model.set_logger(configure(str(run_dir / "sb3_logs"), ["csv", "tensorboard"]))

    print(f"Run {run_name} | {algo} | env {cfg['env_id']} | n_envs {n_envs} | device {model.device}")
    model.learn(total_timesteps=int(cfg["total_timesteps"]),
                callback=ContractCallback(cfg, run_dir), progress_bar=False)
    env.close()
    print(f"Done. Results in {run_dir}")


if __name__ == "__main__":
    main()
