"""Print a Markdown table summarizing every run in results/ (from eval_log.csv / train_log.csv).

    .venv\\Scripts\\python.exe -m scripts.summarize_results

Columns
    steps        last evaluated step
    final eval   mean evaluation return of the last 5 evaluations (smooths evaluation noise)
    best eval    highest single evaluation return during training
    ep. length   mean evaluation episode length over the last 5 evaluations (1000 = never falls)
    x-velocity   mean forward velocity (m/s) over the last 5 evaluations
    steps to 1000 / 3000 / 5000: first evaluation step whose mean return reached that level
    hours        wall-clock training time
"""

from __future__ import annotations

import pandas as pd

from src.utils import RESULTS_DIR


def first_step_reaching(ev: pd.DataFrame, level: float) -> str:
    hit = ev.loc[ev["eval_return_mean"] >= level, "global_step"]
    return f"{int(hit.iloc[0]) // 1000}k" if len(hit) else "—"


def summarize() -> str:
    rows = []
    for run in sorted(p for p in RESULTS_DIR.iterdir() if (p / "eval_log.csv").exists()):
        ev = pd.read_csv(run / "eval_log.csv")
        tr = pd.read_csv(run / "train_log.csv")
        if ev.empty:
            continue
        last = ev.tail(5)
        rows.append({
            "run": run.name,
            "steps": f"{int(ev['global_step'].iloc[-1]) // 1000}k",
            "final eval (last 5)": f"{last['eval_return_mean'].mean():.0f} ± {last['eval_return_mean'].std():.0f}",
            "best eval": f"{ev['eval_return_mean'].max():.0f}",
            "ep. length": f"{last['eval_length_mean'].mean():.0f}",
            "x-velocity": f"{last['eval_x_velocity_mean'].mean():.2f}",
            "to 1000": first_step_reaching(ev, 1000),
            "to 3000": first_step_reaching(ev, 3000),
            "to 5000": first_step_reaching(ev, 5000),
            "hours": f"{tr['wall_time'].iloc[-1] / 3600:.2f}",
        })
    return pd.DataFrame(rows).to_markdown(index=False)


SWEEP_SEEDS = (0, 1, 12)
SWEEP_VARIANTS = ["sweepbase", "lr1e-4", "lr1e-3", "alpha0.05", "alpha0.2", "bs128", "bs512", "obsnorm"]


def sweep_score(run: str, step: int = 300_000, window: int = 50_000) -> float | None:
    """Mean evaluation return over the last ``window`` steps up to ``step`` (5 evaluations)."""
    path = RESULTS_DIR / run / "eval_log.csv"
    if not path.exists():
        return None
    ev = pd.read_csv(path)
    w = ev[(ev["global_step"] > step - window) & (ev["global_step"] <= step)]
    return float(w["eval_return_mean"].mean()) if len(w) == 5 else None


def summarize_sweeps() -> str:
    """Sensitivity table: each variant over seeds 0, 1, 12 at 300k steps.

    The default ("sweepbase") for seed 1 is the first 300k steps of the main run
    sac_default_seed1 (identical, because training is deterministic).
    """
    base = {}
    rows = []
    for variant in SWEEP_VARIANTS:
        scores = []
        for seed in SWEEP_SEEDS:
            run = f"sac_{variant}_seed{seed}"
            if variant == "sweepbase" and not (RESULTS_DIR / run).exists():
                run = f"sac_default_seed{seed}"
            scores.append(sweep_score(run))
        done = [s for s in scores if s is not None]
        if variant == "sweepbase":
            base = dict(zip(SWEEP_SEEDS, scores))
        paired = [s - base[seed] for seed, s in zip(SWEEP_SEEDS, scores)
                  if s is not None and base.get(seed) is not None]
        rows.append({
            "variant": "default" if variant == "sweepbase" else variant,
            **{f"seed {k}": (f"{s:.0f}" if s is not None else "—") for k, s in zip(SWEEP_SEEDS, scores)},
            "mean ± std": f"{pd.Series(done).mean():.0f} ± {pd.Series(done).std():.0f}" if done else "—",
            "vs default (same seed, mean)": (f"{pd.Series(paired).mean():+.0f}"
                                             if paired and variant != "sweepbase" else "—"),
            "worse on all seeds": ("yes" if paired and len(paired) == len(SWEEP_SEEDS)
                                   and all(d < 0 for d in paired) and variant != "sweepbase" else ""),
        })
    return pd.DataFrame(rows).to_markdown(index=False)


if __name__ == "__main__":
    import sys

    print(summarize_sweeps() if "--sweeps" in sys.argv else summarize())
