# Learning to Walk: Soft Actor-Critic on Humanoid-v4

Semester project for CS-368 Reinforcement Learning, SEECS, NUST

**Group members:** Adeel Tahir (456257), Umair Javed Khawaja (464166)

A simulated 17-joint humanoid (Gymnasium MuJoCo `Humanoid-v4`) learns to balance and walk with our own PyTorch
implementation of Soft Actor-Critic (SAC). It is compared with PPO and SAC from Stable-Baselines3 and with random actions.

## Results

| Method | Episodes | Return | Falls | Velocity (m/s) | Distance (m) |
|--------|---------:|-------:|------:|---------------:|-------------:|
| Random policy | 100 | 121 ± 37 | 100% | 0.07 | 0.0 |
| PPO (SB3, 2M steps) | 20 | 2905 ± 1198 | 100% | 0.49 | 4.1 |
| SAC (SB3 reference, 1M) | 20 | 5020 ± 1183 | 20% | 0.53 | 7.3 |
| **SAC (ours, 1M, 3 seeds)** | 60 | **5058 ± 1157** | 17% | 0.49 | 6.9 |
| **SAC (ours), forward reward ×2** | 20 | **6226 ± 47** | 0% | 1.08 | 16.2 |

![Learning curves](analysis/figures/learning_curves.png)

Report: [`report/report.pdf`](report/report.pdf) · Slides: [`report/Humanoid_Robot_RL_Muhammad_Umair_Adeel_Tahir.pptx`](report/Humanoid_Robot_RL_Muhammad_Umair_Adeel_Tahir.pptx) · Videos: [`videos/`](videos)

## Setup

Windows, PowerShell, Python 3.12 or 3.13. A GPU is only needed for training.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests -q
```
For training on a GPU, install CUDA PyTorch first: [`docs/TRAINING.md`](docs/TRAINING.md).

## Reproduce the results

All commands run from the project root. The trained policies are in `results/`, so training can be skipped.
Times are for an 8-core laptop CPU.

| Step | Command | Output | Time |
|------|---------|--------|-----:|
| Train (GPU) | see [`docs/TRAINING.md`](docs/TRAINING.md) | `results/<run>/` | hours |
| Baselines | `.venv\Scripts\python.exe -m src.baselines` | `analysis/data/` | 10 s |
| Final results table | `.venv\Scripts\python.exe -m src.evaluate --final` | `analysis/data/final_eval_*` | 2 min |
| Robustness study | `.venv\Scripts\python.exe -m src.robustness` | `analysis/data/robustness_*` | 25 min |
| PPO body-mass control experiment | `.venv\Scripts\python.exe -m src.robustness --mass-check` | `analysis/data/robustness_mass_check.csv` | 1 min |
| Videos and GIFs | `.venv\Scripts\python.exe -m src.evaluate --videos` | `videos/` | 10 min |
| All figures | `.venv\Scripts\python.exe -m analysis.plots` | `analysis/figures/` | 1 min |
| Report figures (vector, print size) | `.venv\Scripts\python.exe -m analysis.plots --report` | `analysis/figures/report/` | 1 min |
| Report PDF (needs Chrome or Edge) | `.venv\Scripts\python.exe -m report.build_report` | `report/report.pdf` | 10 s |

**Expect small differences in the scores.** The policies and episode seeds are fixed, so repeated runs on one computer give identical
results. On another computer, tiny floating-point differences grow during an episode and can decide whether the robot falls. For example,
our SAC scored 5058 on the computer used for the report and 5291 on a second one, and the fall rates changed as well. The ranking of the
methods stayed the same.

Evaluate or record a single policy:

```powershell
.venv\Scripts\python.exe -m src.evaluate results/sac_default_seed1/policies/step_1000000.pt
.venv\Scripts\python.exe -m src.evaluate results/sac_fwd2x_seed0/policies/best.pt --record videos/walk.mp4
```

## Code layout

| Path | Content |
|------|---------|
| `src/sac/`, `src/train_sac.py`, `src/train_sb3.py` | our SAC, training loops ([details](docs/TRAINING.md)) |
| `src/wrappers.py` | observation normalization, noise, weak motors, pushes, physics changes |
| `src/baselines.py`, `src/evaluate.py`, `src/robustness.py` | baselines, final evaluation and videos, robustness study |
| `analysis/plots.py` | every figure in the report and slides, from the CSV files |
| `docs/report/` | report text in Markdown, one file per section |
| `report/` | `report.pdf` with its build script, and the slides |
| `docs/PROGRESS.md` | development log: what was done and why |

## Log and checkpoint formats

**Training log, `results/<run_name>/train_log.csv`**, one row per episode:
```
global_step, episode, return, length, x_velocity_mean, x_distance, critic_loss, actor_loss, alpha, entropy, q_mean, wall_time
```

**Evaluation log, `results/<run_name>/eval_log.csv`**, one row every 10k steps:
```
global_step, eval_return_mean, eval_return_std, eval_length_mean, eval_x_velocity_mean
```

**Checkpoints, `results/<run_name>/checkpoints/step_<N>.pt`**, a dict containing:
```python
{"actor": state_dict, "critic": state_dict, "log_alpha": tensor,
 "obs_rms": {"mean": ..., "var": ...} or None, "config": dict, "step": N}
```

**Run naming:** `<algo>_<variant>_seed<k>`, e.g. `sac_default_seed0`, `sac_lr1e-3_seed0`, `ppo_default_seed0`.

**Loading a policy:** `src.policies.load_any_policy(path)` returns a function `policy(obs) -> action` for every saved policy.
