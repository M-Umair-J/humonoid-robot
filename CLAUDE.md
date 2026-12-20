# CLAUDE.md: context for Claude working in this repo

CS-368 Reinforcement Learning semester project (SEECS NUST, group of 2): solve Gymnasium MuJoCo
**Humanoid-v4** with RL. Main algorithm: our own PyTorch **SAC** (`src/sac/`), compared with
SB3 PPO and SB3 SAC. **Deadline: 2026-12-20, 23:59.** Deliverables: code zip with README, report
PDF (**max 8 pages**), 10-minute slides. Rubric: environment selection, algorithm justification,
implementation (30%), convergence, reward maximization (20%), hyperparameter sensitivity,
robustness.

## Who does what

- **Member A (training lead, GPU): done.** Algorithm code, every training run, sweeps, exported
  policies, Methodology and Challenges drafts, slides 4–7 drafts. Nothing needs retraining.
- **Member B (analysis and reporting lead, CPU only): done** except review, rehearsal and submission. Task list:
  the "Member B" section of [`README.md`](README.md). In short: `src/wrappers.py`,
  `src/baselines.py`, `src/evaluate.py`, `src/robustness.py`, `analysis/plots.py`, final
  evaluation table, robustness study, videos, literature numbers, report Introduction / Results /
  Insights / Conclusion, formatting, slides 1–3 and 8–12.

## Read these first

1. [`docs/HANDOFF_MEMBER_B.md`](docs/HANDOFF_MEMBER_B.md): runs delivered, key results tables,
   report story, how to load policies, robustness hints, analysis caveats.
2. [`docs/PROGRESS.md`](docs/PROGRESS.md): dated log of everything Member A did and why, with all
   numbers. Source material for the report.
3. [`docs/TRAINING.md`](docs/TRAINING.md): code layout, commands, hyperparameters.
4. [`docs/report/`](docs/report/): Member A's drafts (`methodology.md`, `challenges.md`,
   `slides_4-7_member_a.md`). Keep the report's numbers consistent with these and with PROGRESS.md.

## Setup (CPU machine, Windows)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt   # PyPI torch on Windows = CPU build, which is fine
.venv\Scripts\python.exe -m pytest tests -q                   # 19 tests should pass
```
Always run things with `.venv\Scripts\python.exe -m <module>` from the repo root (imports are
`src.…` / `scripts.…`). Humanoid-v4 prints a deprecation warning on every `gym.make`; ignore it.
Do not switch to v5: every run was trained and evaluated on v4.

## Data you have (and don't have)

- `results/<run>/train_log.csv` and `eval_log.csv` for every run, columns fixed by the interface
  contract in README.md. Run names: `<algo>_<variant>_seed<k>`.
- `results/<run>/policies/*.pt|*.zip`: **use these**. Policy-only exports (every 100k steps for
  the 1M SAC runs, final step for sweeps, milestones for PPO / SB3-SAC, plus `best`).
- `results/<run>/checkpoints/` is **not in git** (full checkpoints with critics and optimizers,
  ~400 MB, kept on Member A's machine only). Paths in old examples that say `checkpoints/` mean
  `policies/` here.
- Load any policy with `src.policies.load_any_policy(path)` → `policy(raw_obs) -> action`
  (deterministic; PPO's VecNormalize stats are loaded automatically from the `.pkl` next to it).
- `scripts/summarize_results.py` (results table; `--sweeps` = 3-seed sensitivity table) and
  `scripts/watch_policy.py` (live viewer or `--video out.mp4` with a tracking camera) already exist;
  reuse them rather than rewriting.
- `requirements.txt` is already pinned (Member B's checklist item; only the project README
  setup/reproduction part is left).

## Facts to get right in the report

- **The report's final numbers come from `analysis/data/final_eval_summary.csv`** (20 new episodes per last policy): SAC 5058,
  PPO 2905, SB3-SAC 5020, forward ×2 6226. The numbers below are from the evaluations during training.
- The report uses its own print-size figures: `python -m analysis.plots --report` → `analysis/figures/report/`; the slides
  use `analysis/figures/*.png`.
- Report text is in `docs/report/*.md`; rebuild with `python -m report.build_report` (fails above 8 pages) and
  `python -m report.build_slides`. Do not edit the PDF or PPTX by hand: a rebuild overwrites them.
- Humanoid-v4 has no contact cost (removed in v4, restored in v5).
- Main SAC: 3 seeds × 1M steps, final eval (mean of last 5 evals) 4806 / 5455 / 4372 for
  seeds 0 / 1 / 2, mean 4878; best eval mean 5615. PPO 2M steps: 3076. SB3-SAC 1M: 5043 (inside our seed range, so it validates our
  implementation). Reward-shaping run `sac_fwd2x_seed0` (forward weight 2.5, **evaluated on the
  original reward**): 6023, ~17 m per episode.
- Sweeps are at 300k steps, seeds 0, 1 and **12** (not 2: a launcher bug turned "1,2" into 12;
  documented in PROGRESS.md). Compare variants **paired by seed**, against `sac_sweepbase_*` /
  the default runs, as in `summarize_results --sweeps`.
- Speed: our SAC ~760 steps/s with CUDA graphs vs ~86 steps/s for SB3 SAC on the same laptop.
- Training is deterministic per seed.
- The learned gait is hunched and shuffling; that is normal for Humanoid (the reward only pays for
  forward progress, staying alive and low control cost).

## Conventions

- Keep documenting as you go: add dated entries to `docs/PROGRESS.md` for Member B's work too.
- New figures go to `analysis/figures/` (or similar) and must be produced by `analysis/plots.py`
  from the CSVs, so they can be regenerated.
- Evaluation: deterministic actions, fixed seeds, 20 episodes per method for the final table.
- Don't commit large binaries beyond small MP4s/PNGs; `.gitignore` already excludes checkpoints,
  TensorBoard files and caches.
