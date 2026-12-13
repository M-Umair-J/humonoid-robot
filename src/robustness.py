"""Robustness study: how well do the trained policies survive conditions they never saw?

    .venv\\Scripts\\python.exe -m src.robustness            # full study, ~10-20 min on 8 CPU cores
    .venv\\Scripts\\python.exe -m src.robustness --quick    # 2 episodes per condition, to test the code

No retraining: each policy is trained on the standard environment and tested with one property
changed at a time (body mass, friction, gravity, motor strength, observation noise, action noise,
pushes, initial-state noise). All policies see the same episode seeds, noise and pushes.

Policies tested: our SAC (all 3 training seeds), SAC trained with the doubled forward reward, and
PPO; always the last policy of the run, as in the final results table.

Writes ``analysis/data/robustness_episodes.csv`` (one row per episode) and
``analysis/data/robustness_summary.csv``. ``--mass-check`` runs the follow-up experiment that explains
PPO's collapse under changed body mass (``analysis/data/robustness_mass_check.csv``).
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import gymnasium as gym
import numpy as np
import pandas as pd

from src.evaluate import DATA_DIR, ENV_ID, EVAL_SEED, FINAL_POLICIES, evaluate, get_policy, run_episode, summarize
from src.utils import make_env
from src.wrappers import ActionNoise, ActionScale, ObservationNoise, RandomPush, perturb_physics

warnings.filterwarnings("ignore", category=DeprecationWarning)

METHODS = {
    "SAC": FINAL_POLICIES["SAC (ours)"],
    "SAC, forward x2": FINAL_POLICIES["SAC (ours, forward reward x2)"],
    "PPO": FINAL_POLICIES["PPO (SB3, 2M steps)"],
}

# perturbation -> (nominal value, tested values including the nominal one)
PERTURBATIONS: dict[str, tuple[float, list[float]]] = {
    "mass": (1.0, [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]),            # factor on all body masses
    "friction": (1.0, [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]),          # factor on sliding friction
    "gravity": (1.0, [0.8, 0.9, 1.0, 1.1, 1.2]),                   # factor on 9.81 m/s^2
    "motor_strength": (1.0, [0.6, 0.7, 0.8, 0.9, 1.0]),            # factor on all torques
    "obs_noise": (0.0, [0.0, 0.01, 0.05, 0.1, 0.2, 0.4]),          # std, relative to each sensor's std
    "action_noise": (0.0, [0.0, 0.05, 0.1, 0.2, 0.4]),             # std, fraction of the torque limit
    "push": (0.0, [0.0, 50.0, 100.0, 200.0, 300.0, 400.0]),        # force in N, 0.15 s every 3 s
    "init_noise": (0.01, [0.01, 0.05, 0.1, 0.15, 0.2]),            # reset_noise_scale
}

OBS_SCALE_CSV = DATA_DIR / "obs_scale.csv"


def make_perturbed_env(kind: str, value: float, obs_scale: np.ndarray | None = None) -> gym.Env:
    """Humanoid with one property changed. The nominal value gives the standard environment."""
    if kind == "init_noise":
        return make_env(ENV_ID, EVAL_SEED, reset_noise_scale=value)
    env = make_env(ENV_ID, EVAL_SEED)
    if value == PERTURBATIONS[kind][0]:
        return env
    if kind in ("mass", "friction", "gravity"):
        return perturb_physics(env, **{kind: value})
    if kind == "motor_strength":
        return ActionScale(env, value)
    if kind == "obs_noise":
        return ObservationNoise(env, value, obs_scale)
    if kind == "action_noise":
        return ActionNoise(env, value)
    if kind == "push":
        return RandomPush(env, value)
    raise ValueError(f"Unknown perturbation '{kind}'")


def observation_scale(steps_per_policy: int = 2000) -> np.ndarray:
    """Standard deviation of every observation dimension during normal SAC behavior.

    Pooled over the 3 SAC seeds, so the noise level means the same for every tested policy.
    """
    if OBS_SCALE_CSV.exists():
        return pd.read_csv(OBS_SCALE_CSV)["std"].to_numpy()
    observations = []
    for spec in METHODS["SAC"]:
        env = make_env(ENV_ID, EVAL_SEED - 1)
        policy = get_policy(spec, env)
        obs, _ = env.reset(seed=EVAL_SEED - 1)
        for _ in range(steps_per_policy):
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            observations.append(obs)
            if terminated or truncated:
                obs, _ = env.reset()
        env.close()
    std = np.std(observations, axis=0)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"dimension": range(len(std)), "std": std}).to_csv(OBS_SCALE_CSV, index=False)
    return std


def _job(job: tuple) -> pd.DataFrame:
    method, spec, kind, value, episodes, obs_scale = job
    df = evaluate(spec, episodes, env_fn=lambda: make_perturbed_env(kind, value, obs_scale))
    for column, v in (("value", value), ("perturbation", kind), ("policy", spec), ("method", method)):
        df.insert(0, column, v)
    return df


def run_study(episodes: int = 20, workers: int | None = None) -> pd.DataFrame:
    obs_scale = observation_scale()
    jobs = [(method, spec, kind, value, episodes, obs_scale)
            for kind, (_, values) in PERTURBATIONS.items() for value in values
            for method, specs in METHODS.items() for spec in specs]
    frames, start = {}, time.time()
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        futures = {pool.submit(_job, job): i for i, job in enumerate(jobs)}
        for n, future in enumerate(as_completed(futures), 1):
            frames[futures[future]] = future.result()
            if n % 25 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} conditions, {(time.time() - start) / 60:.1f} min", flush=True)
    return pd.concat([frames[i] for i in range(len(jobs))], ignore_index=True)


# Body masses inside the observation: entry 9 of each of the 13 moving bodies' 10 ``cinert``
# values. ``cinert`` starts at 45 (22 positions + 23 velocities); its first 10 values are the world.
MASS_DIMS = np.arange(45 + 10 + 9, 45 + 140, 10)


def mass_check(episodes: int = 20) -> pd.DataFrame:
    """Why does PPO collapse at +-10% body mass? Control experiment.

    Humanoid's observation contains the 13 body masses. They never change during training, so
    PPO's observation normalization divides them by a standard deviation of almost zero, and any
    other mass becomes an extreme input (clipped at +-10). Here PPO is tested with changed masses
    twice: with the true observation, and with the 13 entries reset to their training value. The
    physics is the same in both cases; only the "mass sensors" differ.
    """
    spec = METHODS["PPO"][0]
    nominal = make_env(ENV_ID, EVAL_SEED)
    masses = nominal.unwrapped.model.body_mass[1:].copy()
    rows = []
    for value in PERTURBATIONS["mass"][1]:
        for hidden in (False, True):
            env = make_perturbed_env("mass", value)
            policy = get_policy(spec, env)

            def act(obs, policy=policy, hidden=hidden):
                if hidden:
                    obs = obs.copy()
                    obs[MASS_DIMS] = masses
                return policy(obs)

            df = pd.DataFrame([run_episode(env, act, EVAL_SEED + i) for i in range(episodes)])
            rows.append(df.assign(mass=value, masses_hidden=hidden))
            env.close()
    result = summarize(pd.concat(rows, ignore_index=True), ["mass", "masses_hidden"])
    result.to_csv(DATA_DIR / "robustness_mass_check.csv", index=False)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="2 episodes per condition, nothing is saved")
    p.add_argument("--mass-check", action="store_true", help="only the PPO body-mass control experiment")
    args = p.parse_args()

    if args.mass_check:
        result = mass_check(args.episodes)
        print(result.pivot(index="masses_hidden", columns="mass", values="return_mean").round().to_markdown())
        return
    df = run_study(2 if args.quick else args.episodes, args.workers)
    summary = summarize(df, ["perturbation", "value", "method"])
    if not args.quick:
        df.to_csv(DATA_DIR / "robustness_episodes.csv", index=False)
        summary.to_csv(DATA_DIR / "robustness_summary.csv", index=False)
    for kind in PERTURBATIONS:
        part = summary[summary["perturbation"] == kind]
        print(f"\n{kind}: mean return (fall rate)")
        cells = part.assign(cell=[f"{r:.0f} ({f:.0%})" for r, f in
                                  zip(part["return_mean"], part["fall_rate"])])
        print(cells.pivot(index="method", columns="value", values="cell").loc[list(METHODS)].to_markdown())


if __name__ == "__main__":
    main()
