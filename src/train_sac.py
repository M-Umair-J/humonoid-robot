"""Train our own SAC implementation.

Usage (from the project root)::

    python -m src.train_sac --config configs/sac_default.yaml
    python -m src.train_sac --config configs/sac_default.yaml --set seed=1
    python -m src.train_sac --config configs/sweeps/sac_lr1e-3.yaml
    python -m src.train_sac --config configs/sac_default.yaml --resume results/sac_default_seed0/checkpoints/last.pt

Outputs in ``results/<run_name>/`` (run name = ``<algo>_<variant>_seed<k>``):

- ``config.yaml``            the exact config used
- ``train_log.csv``          one row per training episode (columns in README contract)
- ``eval_log.csv``           deterministic evaluation every ``eval_freq`` steps
- ``checkpoints/step_N.pt``  every ``checkpoint_freq`` steps (for Member B: evaluation/videos)
- ``checkpoints/last.pt``    latest checkpoint including optimizer states (for ``--resume``)
- ``checkpoints/best.pt``    checkpoint with the highest evaluation return so far
- ``tb/``                    TensorBoard logs (``tensorboard --logdir results``)
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.sac import ReplayBuffer, SACAgent
from src.utils import (EVAL_LOG_COLUMNS, RESULTS_DIR, TRAIN_LOG_COLUMNS, CSVLogger, env_start_x,
                       get_device, load_config, make_env, run_name_from_config, save_config,
                       set_seed)

EVAL_SEED_OFFSET = 10_000  # evaluation episodes use fixed seeds, separate from training seeds


def evaluate(agent: SACAgent, env, n_episodes: int, seed: int) -> dict:
    """Run the deterministic policy (Gaussian mean) for ``n_episodes`` episodes."""
    returns, lengths, velocities = [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + EVAL_SEED_OFFSET + ep)
        done, ep_ret, ep_len, ep_vel = False, 0.0, 0, []
        while not done:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs, deterministic=True))
            ep_ret += reward
            ep_len += 1
            ep_vel.append(info.get("x_velocity", math.nan))
            done = terminated or truncated
        returns.append(ep_ret)
        lengths.append(ep_len)
        velocities.append(float(np.mean(ep_vel)))
    return {
        "eval_return_mean": float(np.mean(returns)),
        "eval_return_std": float(np.std(returns)),
        "eval_length_mean": float(np.mean(lengths)),
        "eval_x_velocity_mean": float(np.mean(velocities)),
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    p.add_argument("--run-name", default=None, help="override the run name")
    p.add_argument("--resume", default=None, help="path to a last.pt checkpoint to continue from")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.set)
    run_name = args.run_name or run_name_from_config(cfg)
    run_dir = RESULTS_DIR / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seed"])
    set_seed(seed)
    torch.set_num_threads(int(cfg.get("torch_threads", 1)))  # several runs share the CPU
    device = get_device(cfg.get("device", "auto"))

    env_kwargs = cfg.get("env_kwargs") or {}
    # Reward-shaping runs train with modified env_kwargs but are evaluated on the original
    # reward (eval_env_kwargs: {}), so their evaluation returns are comparable to other runs.
    eval_env_kwargs = cfg.get("eval_env_kwargs", env_kwargs) or {}
    env = make_env(cfg["env_id"], seed, **env_kwargs)
    eval_env = make_env(cfg["env_id"], seed + EVAL_SEED_OFFSET, **eval_env_kwargs)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    agent = SACAgent(obs_dim, act_dim, env.action_space.low, env.action_space.high, cfg, device)
    buffer_device = get_device(cfg.get("buffer_device", "auto"))
    buffer = ReplayBuffer(obs_dim, act_dim, int(cfg["buffer_size"]), buffer_device)

    # ---------------------------------------------------------------- resume
    start_step, episode, elapsed_before, best_eval = 0, 0, 0.0, -math.inf
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        agent.load(ckpt)
        start_step = int(ckpt["step"])
        episode = int(ckpt.get("episode", 0))
        elapsed_before = float(ckpt.get("wall_time", 0.0))
        best_eval = float(ckpt.get("best_eval", -math.inf))
        print(f"Resumed from {args.resume} at step {start_step}")
    resume_step = start_step if args.resume else None

    save_config(cfg, run_dir / "config.yaml")
    train_log = CSVLogger(run_dir / "train_log.csv", TRAIN_LOG_COLUMNS, resume_step)
    eval_log = CSVLogger(run_dir / "eval_log.csv", EVAL_LOG_COLUMNS, resume_step)
    writer = None
    if cfg.get("tensorboard", True):
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(run_dir / "tb"))

    total_steps = int(cfg["total_timesteps"])
    learning_starts = int(cfg["learning_starts"])
    # After a resume the replay buffer is empty (1.5 GB is too big to save every checkpoint),
    # so we collect ``learning_starts`` steps with the loaded policy before updating again.
    updates_begin = start_step + learning_starts
    random_until = learning_starts if not args.resume else 0
    batch_size = int(cfg["batch_size"])
    updates_per_step = int(cfg.get("updates_per_step", 1))
    reward_scale = float(cfg.get("reward_scale", 1.0))
    eval_freq, ckpt_freq = int(cfg["eval_freq"]), int(cfg["checkpoint_freq"])
    print_freq = int(cfg.get("print_freq", 5000))

    print(f"Run {run_name} | env {cfg['env_id']} obs={obs_dim} act={act_dim} | device {device} | "
          f"buffer {buffer.nbytes() / 2**30:.2f} GB on {buffer_device}")

    def save_checkpoint(path: Path, step: int, with_opt: bool) -> None:
        agent.save(path, step, include_optimizers=with_opt,
                   extra={"episode": episode, "best_eval": best_eval,
                          "wall_time": elapsed_before + time.time() - t0})

    # ---------------------------------------------------------------- main loop
    obs, _ = env.reset(seed=seed + start_step)
    ep_ret, ep_len, ep_vel_sum, ep_start_x = 0.0, 0, 0.0, env_start_x(env)
    metrics: dict[str, torch.Tensor] = {}
    t0 = time.time()
    t_print, step_print = t0, start_step

    for step in range(start_step + 1, total_steps + 1):
        # -- act
        if step <= random_until:
            action = env.action_space.sample()  # uniform random warm-up
        else:
            action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        buffer.add(obs, action, reward * reward_scale, next_obs, terminated, truncated)
        if agent.obs_rms is not None:
            agent.obs_rms.update(next_obs)

        ep_ret += reward
        ep_len += 1
        ep_vel_sum += info.get("x_velocity", 0.0)
        obs = next_obs

        # -- end of episode: log one row
        if terminated or truncated:
            episode += 1
            row = {
                "global_step": step, "episode": episode, "return": ep_ret, "length": ep_len,
                "x_velocity_mean": ep_vel_sum / ep_len,
                "x_distance": info.get("x_position", math.nan) - ep_start_x,
                "wall_time": elapsed_before + time.time() - t0,
            }
            row.update({k: float(v) for k, v in metrics.items() if k in TRAIN_LOG_COLUMNS})
            train_log.log(row)
            if writer:
                writer.add_scalar("train/episode_return", ep_ret, step)
                writer.add_scalar("train/episode_length", ep_len, step)
                writer.add_scalar("train/x_velocity_mean", row["x_velocity_mean"], step)
                for k, v in metrics.items():
                    writer.add_scalar(f"losses/{k}", float(v), step)
            obs, _ = env.reset()
            ep_ret, ep_len, ep_vel_sum, ep_start_x = 0.0, 0, 0.0, env_start_x(env)

        # -- learn
        if step > updates_begin:
            if step == updates_begin + 1 and agent.cuda_graphs:
                agent.capture_graphs(buffer, batch_size)  # includes 3 real warm-up updates
                print(f"Captured CUDA graphs at step {step}", flush=True)
            for _ in range(updates_per_step):
                metrics = agent.learn(buffer, batch_size)

        # -- evaluate
        if step % eval_freq == 0:
            res = evaluate(agent, eval_env, int(cfg["eval_episodes"]), seed)
            eval_log.log({"global_step": step, **res})
            if writer:
                for k, v in res.items():
                    writer.add_scalar(f"eval/{k}", v, step)
            if res["eval_return_mean"] > best_eval:
                best_eval = res["eval_return_mean"]
                save_checkpoint(ckpt_dir / "best.pt", step, with_opt=False)

        # -- checkpoint
        if step % ckpt_freq == 0 or step == total_steps:
            save_checkpoint(ckpt_dir / f"step_{step}.pt", step, with_opt=False)
            save_checkpoint(ckpt_dir / "last.pt", step, with_opt=True)

        # -- progress line
        if step % print_freq == 0:
            now = time.time()
            sps = (step - step_print) / (now - t_print)
            eta_h = (total_steps - step) / max(sps, 1e-9) / 3600
            alpha = float(metrics["alpha"]) if metrics else float("nan")
            print(f"step {step:>8d}/{total_steps} | episodes {episode:>6d} | "
                  f"best eval {best_eval:8.1f} | alpha {alpha:.4f} | {sps:6.1f} steps/s | "
                  f"ETA {eta_h:5.2f} h", flush=True)
            if writer:
                writer.add_scalar("perf/steps_per_second", sps, step)
            t_print, step_print = now, step

    train_log.close()
    eval_log.close()
    if writer:
        writer.close()
    env.close()
    eval_env.close()
    print(f"Done. Best evaluation return {best_eval:.1f}. Results in {run_dir}")


if __name__ == "__main__":
    main()
