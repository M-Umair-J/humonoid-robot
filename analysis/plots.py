"""Generate every figure of the report and the slides from the CSV files.

    .venv\\Scripts\\python.exe -m analysis.plots                 # all figures
    .venv\\Scripts\\python.exe -m analysis.plots robustness bars  # only some (function names)
    .venv\\Scripts\\python.exe -m analysis.plots --report        # print versions for the report

Inputs
    results/<run>/train_log.csv, eval_log.csv    training runs
    analysis/data/*.csv                          src.baselines, src.evaluate --final, src.robustness
    videos/*.mp4                                 src.evaluate --videos (only for the film strip)
Outputs
    analysis/figures/<name>.png (200 dpi)                for the slides
    analysis/figures/report/<name>.svg (with --report)   for the report: vector, serif, drawn at the
                                                         printed width so that 8 pt text prints as 8 pt

Conventions: one color per method in every figure; curves are evaluation returns on the original
reward; shaded bands are mean ± 1 standard deviation over training seeds; text is never colored.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DATA, FIGURES = ROOT / "results", ROOT / "analysis" / "data", ROOT / "analysis" / "figures"

# colorblind-checked: every pair of these hues stays distinguishable
BLUE, ORANGE, AQUA, NAVY = "#257de0", "#f47230", "#00b894", "#0e3d7e"
GRAY, INK, MUTED, GRID = "#9c9c9c", "#191919", "#666666", "#e4e4e4"
MAIN_SEEDS = (0, 1, 2)
STANDING = 5000  # healthy reward 5 x 1000 steps: what standing still would earn

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.fontsize": 8.5,
})

REPORT = False  # set by --report
REPORT_WIDTH = 6.46  # inches: text width of the report page
REPORT_STYLE = {
    "font.family": "serif", "font.serif": ["Cambria", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 8,
    "axes.labelcolor": INK, "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.6, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "xtick.color": "#444444", "ytick.color": "#444444", "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.linewidth": 0.4,
    "lines.linewidth": 1.3, "legend.fontsize": 8, "savefig.pad_inches": 0.02,
}


# ------------------------------------------------------------------------------- helpers
def size(width: float, height: float, report_height: float, report_width: float = REPORT_WIDTH) -> tuple:
    """Figure size in inches: slide version or report version."""
    return (report_width, report_height) if REPORT else (width, height)


def save(fig: plt.Figure, name: str, raster: bool = False) -> None:
    if REPORT:
        path = FIGURES / "report" / f"{name}.{'png' if raster else 'svg'}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, metadata=None if raster else {"Date": None})
        plt.close(fig)
        print(f"saved {path.relative_to(ROOT).as_posix()}")
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"saved analysis/figures/{name}.png")


def eval_log(run: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / run / "eval_log.csv").set_index("global_step")


def seeds_frame(runs: list[str], column: str, smooth: int = 5, max_step: int | None = None) -> pd.DataFrame:
    """One column per run, smoothed with a trailing mean over ``smooth`` evaluations."""
    df = pd.concat({r: eval_log(r)[column] for r in runs}, axis=1)
    if max_step:
        df = df.loc[:max_step]
    return df.rolling(smooth, min_periods=1).mean()


def band(ax: plt.Axes, df: pd.DataFrame, color: str, label: str, top: float = np.inf, **kw) -> None:
    """Mean line with a ± 1 std band over the columns (no band for a single run).

    ``top`` cuts the band at a physical limit (an episode cannot be longer than 1000 steps).
    """
    x, mean = df.index / 1e6, df.mean(axis=1)
    if df.shape[1] > 1:
        std = df.std(axis=1)
        ax.fill_between(x, mean - std, (mean + std).clip(upper=top), color=color, alpha=0.16, linewidth=0)
    ax.plot(x, mean, color=color, label=label, **kw)


def reference(ax: plt.Axes, y: float, text: str, x: float = 1.0, ha: str = "right") -> None:
    ax.axhline(y, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)), zorder=1.5)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, 2),
                textcoords="offset points", ha=ha, va="bottom", fontsize=7.5, color=MUTED)


thousands = FuncFormatter(lambda v, _: f"{v:,.0f}")
million = "Environment steps (millions)"


def sac_runs() -> list[str]:
    return [f"sac_default_seed{s}" for s in MAIN_SEEDS]


# ------------------------------------------------------------------------------- convergence
METHOD_RUNS = [("SAC (ours), 3 seeds", sac_runs(), BLUE), ("SAC (SB3 reference)", ["sb3sac_default_seed0"], AQUA),
               ("PPO (SB3)", ["ppo_default_seed0"], ORANGE)]


def learning_curves() -> None:
    """Main convergence figure: return, episode length and velocity against environment steps."""
    random_return = pd.read_csv(DATA / "baselines_episodes.csv").query("policy == 'random'")["return"].mean()
    fig, axes = plt.subplots(1, 3, figsize=size(10, 3.0, 2.05))
    panels = [("eval_return_mean", "Evaluation return"), ("eval_length_mean", "Episode length (steps)"),
              ("eval_x_velocity_mean", "Forward velocity (m/s)")]
    for ax, (column, title) in zip(axes, panels):
        for label, runs, color in METHOD_RUNS:
            band(ax, seeds_frame(runs, column), color, label,
                 top=1000 if column == "eval_length_mean" else np.inf)
        ax.set(title=title, xlabel=million, xlim=(0, 2))
        ax.yaxis.set_major_formatter(thousands)
    reference(axes[0], STANDING, "standing still" if REPORT else "standing still ≈ 5,000")
    reference(axes[0], random_return, f"random policy {random_return:.0f}")
    axes[0].set_ylim(0, 6200)
    axes[1].set_ylim(0, 1050)
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    axes[2].set_ylim(0, None)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "learning_curves")


def wall_clock() -> None:
    """Return against training time. Seeds shared one GPU, so each ran ~3x slower than alone."""
    fig, ax = plt.subplots(figsize=size(5.2, 3.0, 2.3, 4.2))
    for label, runs, color in METHOD_RUNS:
        for i, run in enumerate(runs):
            ev, tr = eval_log(run), pd.read_csv(RESULTS / run / "train_log.csv")
            hours = np.interp(ev.index, tr["global_step"], tr["wall_time"]) / 3600
            ax.plot(hours, ev["eval_return_mean"].rolling(5, min_periods=1).mean(), color=color,
                    label=label if i == 0 else None, linewidth=1.5)
    ax.set(xlabel="Training time (hours)", title="Evaluation return", xlim=(0, None), ylim=(0, 6200))
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="lower right")
    save(fig, "wall_clock")


def diagnostics() -> None:
    """Training signals of our SAC: losses, temperature, entropy, Q-values, training return."""
    panels = [("return", "Training return"), ("critic_loss", "Critic loss"), ("actor_loss", "Actor loss"),
              ("q_mean", "Mean Q-value"), ("alpha", "Temperature α"), ("entropy", "Policy entropy")]
    fig, axes = plt.subplots(2, 3, figsize=size(10, 4.7, 2.25), sharex=True)
    logs = {r: pd.read_csv(RESULTS / r / "train_log.csv") for r in sac_runs()}
    for ax, (column, title) in zip(axes.flat, panels):
        binned = pd.concat({r: d.groupby((d["global_step"] // 10_000 + 1) * 10_000)[column].mean()
                            for r, d in logs.items()}, axis=1)
        band(ax, binned.rolling(3, min_periods=1).mean(), BLUE, "SAC")
        ax.set(title=title, xlim=(0, 1))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f"{v:,.0f}" if abs(v) >= 10 or v == 0 else f"{v:.2g}"))
    axes[1, 1].set_yscale("log")
    axes[0, 1].set_yscale("log")
    for ax, ticks in ((axes[1, 1], [0.05, 0.1, 0.2, 0.4]), (axes[0, 1], [10, 20, 50, 100])):
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
    reference(axes[1, 2], -17, "target entropy −17")
    for ax in axes[1]:
        ax.set_xlabel(million)
    fig.tight_layout()
    save(fig, "diagnostics")


# ------------------------------------------------------------------------------- reward maximization
SHORT = {"Random policy": ("Random", GRAY), "Zero-action policy": ("Zero action", GRAY),
         "PPO (SB3, 2M steps)": ("PPO (2M)", ORANGE), "SAC (SB3 reference)": ("SAC (SB3)", AQUA),
         "SAC (ours)": ("SAC (ours)", BLUE), "SAC (ours, forward reward x2)": ("SAC (ours)\nforward ×2", NAVY)}


def final_episodes() -> pd.DataFrame:
    return pd.concat([pd.read_csv(DATA / "baselines_episodes.csv"),
                      pd.read_csv(DATA / "final_eval_episodes.csv")], ignore_index=True)


def bars() -> None:
    """Final performance: return and distance, one dot per evaluation episode."""
    df = final_episodes()
    fig, axes = plt.subplots(1, 2, figsize=size(10, 2.9, 2.2))
    rng = np.random.default_rng(0)
    for ax, (column, title, fmt) in zip(axes, [("return", "Return per episode", "{:,.0f}"),
                                               ("distance", "Distance walked (m)", "{:.1f}")]):
        top = df[column].max()
        for i, (method, (label, color)) in enumerate(SHORT.items()):
            values = df.loc[df["method"] == method, column]
            ax.bar(i, values.mean(), width=0.5, color=color, zorder=2)
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(values)), values, s=5, color=INK, alpha=0.35,
                       linewidths=0, zorder=3)
            if REPORT:  # narrow bars: the value goes above the highest dot
                ax.annotate(fmt.format(abs(round(values.mean(), 1))), (i, values.max() + 0.03 * top), ha="center",
                            va="bottom", fontsize=8, fontweight="bold")
                ax.set_ylim(top=1.15 * top)
                continue
            ax.annotate(fmt.format(abs(round(values.mean(), 1))), (i + 0.28, values.mean()), xytext=(1, 0),
                        textcoords="offset points", va="center", fontsize=8, fontweight="semibold", zorder=4,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set_xticks(range(len(SHORT)), [s[0].replace(" ", "\n", 1) if REPORT else s[0] for s in SHORT.values()])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, len(SHORT) - 0.2)
        ax.yaxis.set_major_formatter(thousands)
    axes[1].set_yticks([0, 5, 10, 15])
    reference(axes[0], STANDING, "standing still" if REPORT else "standing still ≈ 5,000", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "final_bars")


def reward_shaping() -> None:
    """Left: forward velocity with the original and the doubled forward reward. Right: where the
    return of the final policies comes from (healthy bonus or forward reward)."""
    fig, (left, ax) = plt.subplots(1, 2, figsize=size(10, 2.8, 2.1), width_ratios=[1, 1.35])
    band(left, seeds_frame(sac_runs(), "eval_x_velocity_mean"), BLUE, "original reward, 3 seeds")
    band(left, seeds_frame(["sac_fwd2x_seed0"], "eval_x_velocity_mean"), NAVY, "forward reward ×2, 1 seed")
    left.set(title="Forward velocity during training (m/s)", xlabel=million, xlim=(0, 1), ylim=(0, 1.2))
    if REPORT:
        left.set_title("Forward velocity during training (m/s)", pad=18)
        left.legend(left.lines, ["original, 3 seeds", "doubled, 1 seed"], loc="lower left", bbox_to_anchor=(-0.03, 0.97), ncol=2,
                    borderaxespad=0.2, handlelength=1.3, columnspacing=1.2)
    else:
        left.legend(loc="upper left")

    df = final_episodes()
    methods = [m for m in SHORT if m not in ("Random policy", "Zero-action policy")]
    means = df.groupby("method")[["reward_alive", "reward_linvel", "reward_quadctrl"]].mean().loc[methods]
    y = np.arange(len(methods))[::-1]
    alive, forward, cost = means["reward_alive"], means["reward_linvel"], means["reward_quadctrl"]
    ax.barh(y, alive, height=0.45, color="#9dc8f7", label="healthy bonus (not falling)")
    ax.barh(y, forward, left=alive + 25, height=0.45, color="#1757ac", label="forward reward")
    for yi, a, f in zip(y, alive, forward):
        ax.text(a + f + 80, yi, f"{f / (a + f):.0%} from moving", va="center", fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_yticks(y, [SHORT[m][0].replace("\n", ", ") for m in methods])
    ax.set_title("Where the return comes from (final policies)", pad=18 if REPORT else 22)
    if REPORT:
        ax.set_xticks(range(0, 8001, 2000))
    ax.set(xlabel="Mean reward per episode" if REPORT else f"Mean reward per episode (control cost, at most {-cost.min():.0f}, not shown)", xlim=(0, 8000))
    ax.xaxis.set_major_formatter(thousands)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.97), ncol=2, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "reward_shaping")


# ------------------------------------------------------------------------------- sensitivity
SWEEP_SEEDS = (0, 1, 12)
LIGHT, MID, DARK = "#84b9f3", "#257de0", "#0e3d7e"  # ordered values: light = small, dark = large


def sweep_runs(variant: str) -> list[str]:
    runs = [f"sac_{variant}_seed{s}" for s in SWEEP_SEEDS]
    # the default for seed 1 is the first 300k steps of the main run (training is deterministic)
    return [r if (RESULTS / r).exists() else r.replace("sweepbase", "default") for r in runs]


SWEEPS = {
    "Learning rate": [("lr1e-4", "1e-4", LIGHT), ("sweepbase", "3e-4 (default)", MID), ("lr1e-3", "1e-3", DARK)],
    "Temperature α": [("alpha0.05", "fixed 0.05", AQUA), ("alpha0.2", "fixed 0.2", ORANGE),
                      ("sweepbase", "learned (default)", BLUE)],
    "Batch size": [("bs128", "128", LIGHT), ("sweepbase", "256 (default)", MID), ("bs512", "512", DARK)],
    "Observation normalization": [("obsnorm", "on", ORANGE), ("sweepbase", "off (default)", BLUE)],
}


def sensitivity() -> None:
    """Learning curves per hyperparameter (top) and score per seed (bottom)."""
    fig, axes = plt.subplots(2, 4, figsize=size(10, 4.7, 3.5), sharey="row", height_ratios=[1.25, 1])
    for j, (name, variants) in enumerate(SWEEPS.items()):
        ax, dots = axes[0, j], axes[1, j]
        for i, (variant, label, color) in enumerate(variants):
            runs = sweep_runs(variant)
            band(ax, seeds_frame(runs, "eval_return_mean", smooth=3, max_step=300_000), color, label)
            scores = seeds_frame(runs, "eval_return_mean", smooth=5, max_step=300_000).iloc[-1]
            dots.hlines(scores.mean(), i - 0.22, i + 0.22, color=color, linewidth=3)
            dots.scatter([i] * 3, scores, s=16 if REPORT else 30, color=color, edgecolor="white", linewidth=1, zorder=3)
            dots.annotate(f"{scores.mean():,.0f}", (i + 0.25, scores.mean()), va="center",
                          fontsize=7 if REPORT else 8)
        ax.set(title=name, xlim=(0, 0.3), xlabel=million, ylim=(0, 4900))
        ax.legend(loc="upper left", fontsize=7 if REPORT else 7.5, handlelength=1.1 if REPORT else 1.3,
                  borderaxespad=0.1)
        if REPORT:
            ax.set_xlabel("Steps (millions)")
            ax.set_xticks([0, 0.1, 0.2, 0.3])
        dots.set_xticks(range(len(variants)), [v[1].replace(" (default)", "*").replace("fixed ", "" if REPORT else "fixed ")
                                                for v in variants])
        dots.set(xlim=(-0.5, len(variants) - (0.1 if REPORT else 0.25)), ylim=(0, 4900))
        dots.grid(axis="x", visible=False)
    axes[0, 0].yaxis.set_major_formatter(thousands)
    axes[1, 0].yaxis.set_major_formatter(thousands)
    axes[0, 0].set_ylabel("Evaluation return")
    axes[1, 0].set_ylabel("Return at 260–300k")
    fig.tight_layout()
    if not REPORT:  # the report says this in the caption
        fig.text(0.5, -0.01, "Bottom row: dots = seeds 0, 1, 12; bar = mean; * = default", ha="center",
                 fontsize=8, color=MUTED)
    save(fig, "sensitivity")


# ------------------------------------------------------------------------------- robustness
ROBUST_STYLE = {"SAC": (BLUE, "o"), "SAC, forward x2": (NAVY, "s"), "PPO": (ORANGE, "^")}
ROBUST_PANELS = [("mass", "Body mass (×)", 1), ("friction", "Ground friction (×)", 1),
                 ("gravity", "Gravity (×)", 1), ("motor_strength", "Motor strength (×)", 1),
                 ("obs_noise", "Observation noise (σ / sensor std)", 0), ("action_noise", "Action noise (σ / torque limit)", 0),
                 ("push", "Push force (N, 0.15 s every 3 s)", 0), ("init_noise", "Initial-state noise (default 0.01)", 0.01)]

REPORT_LABELS = {"motor_strength": "Motor strength (×)", "obs_noise": "Observation noise (σ)",
                 "action_noise": "Action noise (σ)", "push": "Push force (N)", "init_noise": "Initial-state noise"}


def _robustness(column: str, name: str, ylabel: str, ylim: tuple, formatter) -> None:
    df = pd.read_csv(DATA / "robustness_summary.csv")
    fig, axes = plt.subplots(2, 4, figsize=size(10, 4.5, 3.2), sharey=True)
    for ax, (kind, title, nominal) in zip(axes.flat, ROBUST_PANELS):
        part = df[df["perturbation"] == kind]
        ax.axvline(nominal, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)), zorder=1)
        for method, (color, marker) in ROBUST_STYLE.items():
            d = part[part["method"] == method].sort_values("value")
            ax.plot(d["value"], d[column], color=color, marker=marker, markersize=3.8 if REPORT else 5.5,
                    markeredgecolor="white", markeredgewidth=0.4 if REPORT else 0.8, label=method.replace("x2", "reward ×2"))
        ax.set_xlabel(REPORT_LABELS.get(kind, title) if REPORT else title)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_formatter(formatter)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, name)


def robustness() -> None:
    """Return and fall rate against perturbation strength (dashed line = training condition)."""
    _robustness("return_mean", "robustness_return", "Mean return", (0, 6600), thousands)
    _robustness("fall_rate", "robustness_falls", "Episodes ending in a fall", (-0.03, 1.05),
                FuncFormatter(lambda v, _: f"{v:.0%}"))


# ------------------------------------------------------------------------------- illustrations
def pipeline() -> None:
    """Training pipeline diagram (Methodology 3.4 and slide 5)."""
    fig, ax = plt.subplots(figsize=size(10, 3.1, 2.15))
    ax.set(xlim=(0, 100), ylim=(0, 31))
    ax.axis("off")

    def box(x, y, w, h, title, text, face="#eef5fd", edge=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", facecolor=face,
                                    edgecolor=edge, linewidth=1.2))
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="center", fontsize=8.3 if REPORT else 9.5,
                fontweight="bold" if REPORT else "semibold")
        ax.text(x + w / 2, y + (h - 3.4) / 2, text, ha="center", va="center", fontsize=6.6 if REPORT else 8,
                color=INK if REPORT else MUTED,
                linespacing=1.35)

    def arrow(a, b, label="", dx=0.0, dy=1.2, ha="center"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=MUTED, linewidth=1.3,
                                     shrinkA=0, shrinkB=0))
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, label, ha=ha, va="center",
                fontsize=7 if REPORT else 8)

    box(1, 17, 18, 13, "Humanoid-v4", "376 observations\n17 torques\nMuJoCo, CPU")
    box(30, 17, 18, 13, "Replay buffer", "1M transitions\neach observation\nstored once, GPU")
    box(59, 17, 40, 13, "SAC update (one CUDA graph, GPU)",
        "critics $Q_1, Q_2$:  $y = r + \\gamma(1-d)(\\min \\bar{Q}_i - \\alpha \\log\\pi)$\n"
        "actor:  maximize $\\min Q_i - \\alpha\\log\\pi$\n"
        "temperature α:  entropy → −17" + ("" if REPORT else ";  targets: τ = 0.005"))
    box(30, 1, 18, 10, "Actor", "MLP 256-256 → μ, σ\na = 0.4 tanh(μ + σε)")
    box(59, 1, 40, 10, "Every 10k steps: evaluation", "5 deterministic episodes, CSV logs,\n"
        "TensorBoard, checkpoints every 50k", face="#f6f6f6", edge=GRAY)
    arrow((19, 23.5), (30, 23.5), "transition" if REPORT else "(s, a, r, s′, d)")
    arrow((48, 23.5), (59, 23.5), "batch" if REPORT else "batch of 256")
    arrow((67, 17), (48, 8), "new weights", dx=-2, dy=1.2, ha="right")
    arrow((30, 6), (10, 17), "action a", dx=-2, dy=-1.6, ha="right")
    arrow((48, 4), (59, 4), "policy")
    save(fig, "pipeline")


def filmstrip() -> None:
    """Frames from the recorded videos: what the agent does at each stage of training."""
    import imageio.v2 as imageio

    videos = pd.read_csv(DATA / "videos.csv").set_index("video")
    rows = [("0_random.mp4", "Random policy"), ("1_sac_100k.mp4", "SAC, 100k steps"),
            ("3_sac_300k.mp4", "SAC, 300k steps"), ("5_sac_1M.mp4", "SAC, 1M steps"),
            ("7_sac_fwd2x_1M.mp4", "SAC, forward reward ×2")]
    fig, axes = plt.subplots(len(rows), 6, figsize=size(10, 6.9, 4.5))
    for row, (file, label) in zip(axes, rows):
        info = videos.loc[file]
        picks = np.linspace(0, info["length"] - 1, 6).astype(int)
        digits = 2 if info["length"] < 100 else 1
        frames = [f for i, f in enumerate(imageio.get_reader(ROOT / "videos" / file)) if i in set(picks)]
        for ax, frame, step in zip(row, frames, picks):
            h, w = frame.shape[:2]
            ax.imshow(frame[int(h * 0.16):int(h * 0.9), int(w * 0.02):int(w * 0.98)])
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_visible(False)
            ax.set_xlabel(f"{step * 0.015:.{digits}f} s", fontsize=7.5, labelpad=2)
        row[0].text(0, 1.05, f"{label}:  return {info['return']:,.0f},  {info['length']:.0f} steps,  "
                    f"{abs(round(info['distance'], 1)):.1f} m", transform=row[0].transAxes, fontsize=8 if REPORT else 9.5,
                    fontweight="semibold")
    fig.subplots_adjust(left=0, right=1, top=0.97, bottom=0.02, wspace=0.03, hspace=0.36)
    save(fig, "filmstrip", raster=True)


ALL = [learning_curves, wall_clock, diagnostics, bars, reward_shaping, sensitivity, robustness, pipeline, filmstrip]

if __name__ == "__main__":
    REPORT = "--report" in sys.argv
    if REPORT:
        plt.rcParams.update(REPORT_STYLE)
    wanted = [a for a in sys.argv[1:] if a != "--report"]
    unknown = set(wanted) - {f.__name__ for f in ALL}
    if unknown:
        sys.exit(f"Unknown figure(s) {sorted(unknown)}; choose from {[f.__name__ for f in ALL]}")
    for make_figure in ALL:
        if not wanted or make_figure.__name__ in wanted:
            make_figure()
