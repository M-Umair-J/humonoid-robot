"""Deterministic evaluation of any saved policy, the final results table, and video/GIF recording.

    # final results table: random, zero-action, PPO, SB3-SAC, our SAC (writes analysis/data/)
    .venv\\Scripts\\python.exe -m src.evaluate --final

    # evaluate one policy
    .venv\\Scripts\\python.exe -m src.evaluate results/sac_default_seed1/policies/step_1000000.pt

    # record one episode (the file extension decides: .mp4 or .gif)
    .venv\\Scripts\\python.exe -m src.evaluate results/sac_default_seed1/policies/best.pt --record videos/sac.mp4

    # all videos used in the slides: random agent, learning progression, PPO, fastest walker
    .venv\\Scripts\\python.exe -m src.evaluate --videos

Protocol for the final table
    * 20 episodes per trained policy, deterministic actions, original Humanoid-v4 reward.
    * Evaluation seeds start at 50,000. Training used seeds 0-12 and the evaluations during
      training used 10,000 + seed, so these initial states are new for every policy.
    * The *last* policy of each run is used. "best" was picked by its evaluation score, so
      reporting it as the main number would be optimistic. It is evaluated for comparison only.
"""

from __future__ import annotations

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import pandas as pd

from src.utils import PROJECT_ROOT, env_start_x, make_env

warnings.filterwarnings("ignore", category=DeprecationWarning)

ENV_ID = "Humanoid-v4"
EVAL_SEED = 50_000
DATA_DIR = PROJECT_ROOT / "analysis" / "data"
VIDEO_DIR = PROJECT_ROOT / "videos"

# label -> policies. Several files under one label = several training seeds of one method.
FINAL_POLICIES = {
    "PPO (SB3, 2M steps)": ["results/ppo_default_seed0/policies/step_2002944.zip"],
    "SAC (SB3 reference)": ["results/sb3sac_default_seed0/policies/step_1000000.zip"],
    "SAC (ours)": [f"results/sac_default_seed{s}/policies/step_1000000.pt" for s in (0, 1, 2)],
    "SAC (ours, forward reward x2)": ["results/sac_fwd2x_seed0/policies/step_1000000.pt"],
}
BEST_POLICIES = {
    label: [str(Path(f).with_name("best" + Path(f).suffix)).replace("\\", "/") for f in files]
    for label, files in FINAL_POLICIES.items()
}

Policy = Callable[[np.ndarray], np.ndarray]


# ------------------------------------------------------------------------------- policies
def get_policy(spec: str, env: gym.Env) -> Policy:
    """``"random"``, ``"zero"``, or the path of a saved policy."""
    if spec == "random":
        return lambda obs: env.action_space.sample()
    if spec == "zero":
        zero = np.zeros(env.action_space.shape)
        return lambda obs: zero
    import torch

    from src.policies import load_any_policy

    torch.set_num_threads(1)  # networks are tiny; we parallelize over processes instead
    path = Path(spec)
    return load_any_policy(path if path.is_absolute() else PROJECT_ROOT / path, device="cpu")


# ------------------------------------------------------------------------------- evaluation
def run_episode(env: gym.Env, policy: Policy, seed: int,
                on_step: Callable[[], None] | None = None) -> dict:
    """Play one episode and return its metrics.

    ``x_velocity`` is the mean of ``info["x_velocity"]`` (centre of mass, as rewarded);
    ``distance`` is how far the torso moved along x.
    """
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    x0 = env_start_x(env)
    ret, length, velocity, done = 0.0, 0, 0.0, False
    reward_parts = {"reward_alive": 0.0, "reward_linvel": 0.0, "reward_quadctrl": 0.0}
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        ret += float(reward)
        length += 1
        velocity += float(info["x_velocity"])
        for key in reward_parts:
            reward_parts[key] += float(info[key])
        done = terminated or truncated
        if on_step is not None:
            on_step()
    return {"seed": seed, "return": ret, "length": length, "fell": int(terminated),
            "x_velocity": velocity / length, "distance": env_start_x(env) - x0, **reward_parts}


def evaluate(spec: str, episodes: int = 20, seed: int = EVAL_SEED,
             env_fn: Callable[[], gym.Env] | None = None) -> pd.DataFrame:
    """Evaluate a policy on ``episodes`` fixed seeds; one row per episode."""
    env = env_fn() if env_fn is not None else make_env(ENV_ID, seed)
    policy = get_policy(spec, env)
    rows = [run_episode(env, policy, seed + i) for i in range(episodes)]
    env.close()
    return pd.DataFrame(rows)


def summarize(episodes: pd.DataFrame, by: str | list[str] = "method") -> pd.DataFrame:
    """Mean and standard deviation over all episodes of each group (kept in original order)."""
    g = episodes.groupby(by, sort=False)
    return pd.DataFrame({
        "episodes": g.size(),
        "return_mean": g["return"].mean(), "return_std": g["return"].std(),
        "length_mean": g["length"].mean(), "fall_rate": g["fell"].mean(),
        "x_velocity_mean": g["x_velocity"].mean(), "x_velocity_std": g["x_velocity"].std(),
        "distance_mean": g["distance"].mean(), "distance_std": g["distance"].std(),
    }).reset_index()


def to_markdown(summary: pd.DataFrame) -> str:
    out = pd.DataFrame({
        "Method": summary["method"],
        "Episodes": summary["episodes"],
        "Return": [f"{m:.0f} ± {s:.0f}" for m, s in zip(summary["return_mean"], summary["return_std"])],
        "Episode length": summary["length_mean"].map("{:.0f}".format),
        "Falls": summary["fall_rate"].map("{:.0%}".format),
        "Velocity (m/s)": summary["x_velocity_mean"].map("{:.2f}".format),
        "Distance (m)": [f"{round(m, 1) + 0.0:.1f} ± {s:.1f}" for m, s in
                         zip(summary["distance_mean"], summary["distance_std"])],
    })
    return out.to_markdown(index=False, disable_numparse=True)


def _job(job: tuple[str, str, int]) -> pd.DataFrame:
    label, spec, episodes = job
    df = evaluate(spec, episodes)
    df.insert(0, "policy", spec)
    df.insert(0, "method", label)
    return df


def final_evaluation(episodes: int = 20, workers: int | None = None) -> None:
    """Evaluate every method and write the results tables to ``analysis/data/``."""
    from src.baselines import load_baselines

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, group in (("final", FINAL_POLICIES), ("best", BEST_POLICIES)):
        jobs = [(label, f, episodes) for label, files in group.items() for f in files]
        with ProcessPoolExecutor(workers or min(len(jobs), os.cpu_count() or 1)) as pool:
            results = pd.concat(pool.map(_job, jobs), ignore_index=True)
        results.to_csv(DATA_DIR / f"{name}_eval_episodes.csv", index=False)
        per_policy = summarize(results, ["method", "policy"])
        per_policy.to_csv(DATA_DIR / f"{name}_eval_per_policy.csv", index=False)
        if name == "final":
            results = pd.concat([load_baselines(), results], ignore_index=True)
        summary = summarize(results)
        summary.to_csv(DATA_DIR / f"{name}_eval_summary.csv", index=False)
        table = to_markdown(summary)
        (DATA_DIR / f"{name}_eval_table.md").write_text(table + "\n", encoding="utf-8")
        print(f"\n== {name} policies ==\n{table}")


# ------------------------------------------------------------------------------- video
def record(spec: str, out: str | Path, seed: int = EVAL_SEED, max_steps: int | None = None,
           width: int = 640, height: int = 480) -> dict:
    """Record one episode to ``.mp4`` (real time, 67 fps) or ``.gif`` (smaller, ~17 fps)."""
    import imageio.v2 as imageio

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = gym.make(ENV_ID, render_mode="rgb_array", camera_name="track", width=width, height=height,
                   **({"max_episode_steps": max_steps} if max_steps else {}))
    policy = get_policy(spec, env)
    gif = out.suffix.lower() == ".gif"
    skip = 4 if gif else 1
    fps = env.metadata["render_fps"]
    frames: list[np.ndarray] = []
    step = 0

    def grab() -> None:
        nonlocal step
        if step % skip == 0:
            frame = env.render()
            frames.append(frame[::2, ::2] if gif else frame)
        step += 1

    metrics = run_episode(env, policy, seed, on_step=grab)
    env.close()
    if gif:
        imageio.mimsave(out, frames, duration=1000 * skip / fps, loop=0)
    else:
        # hold the last frame for 0.5 s so that very short falls can be seen
        imageio.mimsave(out, frames + [frames[-1]] * (fps // 2), fps=fps, macro_block_size=1)
    how = "fell" if metrics["fell"] else "time limit"
    print(f"{out.name}: return {metrics['return']:.0f}, {metrics['length']} steps ({how}), "
          f"{metrics['distance']:.1f} m", flush=True)
    return metrics


SEED1 = "results/sac_default_seed1/policies"
VIDEOS = {  # file stem -> policy; everything the presentation needs
    "0_random": "random",
    "1_sac_100k": f"{SEED1}/step_100000.pt",
    "2_sac_200k": f"{SEED1}/step_200000.pt",
    "3_sac_300k": f"{SEED1}/step_300000.pt",
    "4_sac_500k": f"{SEED1}/step_500000.pt",
    "5_sac_1M": f"{SEED1}/step_1000000.pt",
    "6_ppo_2M": "results/ppo_default_seed0/policies/step_2002944.zip",
    "7_sac_fwd2x_1M": "results/sac_fwd2x_seed0/policies/step_1000000.pt",
}


def record_all() -> None:
    """One full episode per entry as MP4, plus a GIF of (at most) the first 5 s."""
    rows = []
    for stem, spec in VIDEOS.items():
        metrics = record(spec, VIDEO_DIR / f"{stem}.mp4")
        record(spec, VIDEO_DIR / "gifs" / f"{stem}.gif", max_steps=334)
        rows.append({"video": f"{stem}.mp4", "policy": spec, **metrics})
    pd.DataFrame(rows).to_csv(DATA_DIR / "videos.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy", nargs="?", help="path to a .pt / .zip policy, or 'random' / 'zero'")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=EVAL_SEED)
    p.add_argument("--record", metavar="FILE", help="record one episode to FILE (.mp4 or .gif)")
    p.add_argument("--final", action="store_true", help="evaluate all methods, write the results table")
    p.add_argument("--videos", action="store_true", help="record all presentation videos")
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()

    if args.final:
        final_evaluation(args.episodes, args.workers)
    if args.videos:
        record_all()
    if args.policy and args.record:
        record(args.policy, args.record, args.seed)
    elif args.policy:
        df = evaluate(args.policy, args.episodes, args.seed)
        print(to_markdown(summarize(df.assign(method=args.policy))))
    elif not (args.final or args.videos):
        p.error("give a policy, --final or --videos")


if __name__ == "__main__":
    main()
