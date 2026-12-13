"""Non-learning baselines: random actions and zero torques, 100 episodes each.

    .venv\\Scripts\\python.exe -m src.baselines

They show what the return means without any learning:
    random   uniform actions in [-0.4, 0.4]^17, the same as SAC's warm-up phase
    zero     all torques 0: the humanoid collapses passively
Writes ``analysis/data/baselines_episodes.csv``.
"""

from __future__ import annotations

import argparse

import pandas as pd

from src.evaluate import DATA_DIR, evaluate, summarize, to_markdown

BASELINES = {"Random policy": "random", "Zero-action policy": "zero"}
BASELINE_CSV = DATA_DIR / "baselines_episodes.csv"


def run_baselines(episodes: int = 100) -> pd.DataFrame:
    frames = []
    for label, spec in BASELINES.items():
        df = evaluate(spec, episodes)
        df.insert(0, "policy", spec)
        df.insert(0, "method", label)
        frames.append(df)
    result = pd.concat(frames, ignore_index=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(BASELINE_CSV, index=False)
    return result


def load_baselines() -> pd.DataFrame:
    """Read the saved baseline episodes, or run them if they do not exist yet."""
    return pd.read_csv(BASELINE_CSV) if BASELINE_CSV.exists() else run_baselines()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=100)
    print(to_markdown(summarize(run_baselines(p.parse_args().episodes))))
