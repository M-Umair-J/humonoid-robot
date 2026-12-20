# Humanoid-v4 RL Project: Team Task Division

**Course:** CS-368 Reinforcement Learning, SEECS NUST
**Environment:** Gymnasium MuJoCo `Humanoid-v4`
**Main algorithm:** Soft Actor-Critic (SAC), our own PyTorch implementation
**Deadline:** Sat, Dec 20, 2026, 11:59 pm

The full technical plan is in [`humanoid_rl_project_plan.md`](humanoid_rl_project_plan.md). This README covers **who does what and when**.

> **Group members:** Adeel Tahir (456257), Umair Javed Khawaja (464166)

## Results

| Method | Episodes | Return | Falls | Velocity (m/s) | Distance (m) |
|--------|---------:|-------:|------:|---------------:|-------------:|
| Random policy | 100 | 121 ± 37 | 100% | 0.07 | 0.0 |
| PPO (SB3, 2M steps) | 20 | 2905 ± 1198 | 100% | 0.49 | 4.1 |
| SAC (SB3 reference, 1M) | 20 | 5020 ± 1183 | 20% | 0.53 | 7.3 |
| **SAC (ours, 1M, 3 seeds)** | 60 | **5058 ± 1157** | 17% | 0.49 | 6.9 |
| **SAC (ours), forward reward ×2** | 20 | **6226 ± 47** | 0% | 1.08 | 16.2 |

![Learning curves](analysis/figures/learning_curves.png)

Report: [`report/report.pdf`](report/report.pdf) · Slides: [`report/presentation.pptx`](report/presentation.pptx) · Videos: [`videos/`](videos)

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
| `report/` | `report.pdf` with its build script, and the slides (`presentation.pptx`) |
| `docs/PROGRESS.md` | dated log of what was done and why |

---

## Team roles

| | **Member A: Training Lead** | **Member B: Analysis & Reporting Lead** |
|---|---|---|
| **Hardware** | Has a GPU, so runs all heavy training | CPU only, so does evaluation, analysis and writing (all CPU-friendly) |
| **Owns** | Algorithm code and every training run | Environment tooling, evaluation, analysis, report and presentation |
| **Core output** | Trained models, training logs, checkpoints, videos | Plots, tables, robustness study, report PDF, slides |
| **Rubric items led** | Algorithm Implementation (30%), Convergence data | Environment Selection, Reward Maximization (20%), Sensitivity and Robustness analysis, report quality |

> **The principle behind the split:** Member A **produces the data** and Member B **turns it into results**. Both roles carry a full share of coding, writing and presenting. Neither member is "only training" or "only writing".

---

## Member A: Training Lead (GPU)

### Code
- [x] `src/sac/networks.py`: actor (Gaussian + tanh squashing, scaled to ±0.4) and twin critic
- [x] `src/sac/replay_buffer.py`: replay buffer stored on the GPU (memory-efficient: each observation stored once)
- [x] `src/sac/agent.py`: SAC update (critic, actor, auto-α), Polyak target updates, CUDA graphs, `load_policy()`
- [x] `src/train_sac.py`: training loop that handles terminated vs truncated correctly, logs to CSV in the agreed format, and checkpoints every 50k steps with resume support
- [x] `src/train_sb3.py` (one script for both PPO and SB3-SAC, via config) + `src/sb3_common.py`: comparison and reference runs
- [x] `configs/`: YAML configs for every run (default plus sweeps)
- [x] Docstrings and comments for all of the above, plus unit tests (`tests/`)

### Experiments (all on the GPU machine)
- [x] Sanity-check our SAC on `Pendulum-v1` or `Hopper-v4` **before** starting Humanoid
- [x] **Main runs:** our SAC, 3 seeds × 1M steps
- [x] Reference SB3-SAC, 1 seed × 1M steps (final eval 5043, within our SAC seed range)
- [x] PPO baseline (SB3 + VecNormalize), 1–2M steps
- [x] **Sensitivity sweeps** (300k steps each): learning rate {1e-4, 3e-4, 1e-3}, α {auto, 0.05, 0.2}, batch size {128, 256, 512}, **3 seeds each**
- [x] Ablation: with vs without observation normalization (300k, 3 seeds)
- [x] Extra: reward-shaping run (forward reward ×2, 1M steps)
- [x] Policies saved every 100k steps for the progression videos (`results/<run>/policies/`)
- [x] Logs and policies committed to the repo (`results/`)

### Writing and presenting
- [ ] Report: **Methodology** section (SAC theory, pseudocode, architecture, training pipeline, hyperparameter table)
- [ ] Report: **Challenges** part of the Discussion (training issues, debugging, compute trade-offs)
- [ ] Slides 4–7: why SAC, architecture and pseudocode, implementation, training process
- [ ] Presents those slides (~5 min)

---

## Member B: Analysis & Reporting Lead (CPU)

### Code
- [x] `src/wrappers.py`: observation normalization wrapper, perturbation wrappers (observation noise, action noise, pushes)
- [x] `src/baselines.py`: random policy and zero-action policy evaluation (100 episodes each, CPU)
- [x] `src/evaluate.py`: deterministic evaluation of any checkpoint (return, episode length, forward velocity, distance) and video and GIF recording
- [x] `src/robustness.py`: change body mass, friction, gravity and initial-state noise; apply pushes; sweep perturbation strength
- [x] `analysis/plots.py`: **every figure** in the report and slides (learning curves with mean ± std over seeds, loss and α curves, SAC vs PPO, baseline bar chart, sensitivity subplots, robustness curves)
- [x] `requirements.txt` with pinned versions, plus the **project README** (setup and reproduction commands)

### Experiments (all CPU-friendly: inference and plotting, no training)
- [x] Measure the random and zero-action baselines (day 1)
- [x] Run robustness tests on the best SAC checkpoint (and PPO, if time allows)
- [x] Final evaluation: 20 deterministic episodes per method → **results table**
- [x] Record videos of the random agent and of each training checkpoint
- [x] Literature comparison: collect benchmark numbers (SAC paper, TD3 paper, PPO paper, rl-baselines3-zoo, CleanRL) with citations

### Writing and presenting
- [x] Report: **Introduction** (background, problem statement, why Humanoid is complex, why SAC and not DQN)
- [x] Report: **Results** section (all plots, tables and their analysis)
- [x] Report: **Insights and Improvements** part of the Discussion, plus the **Conclusion**
- [x] Report: final formatting, references, ≤ 8-page check, PDF export
- [x] Slides 1–3 and 8–12: environment, why it is hard, results, findings, future work, plus the slide design template
- [ ] Presents those slides (~5 min)

---

## Shared tasks (both members, equally)
- [ ] Agree on the **interface contract** below on day 1, so both members can work in parallel
- [ ] Review each other's code (A reviews B's evaluation and plotting code; B reviews A's SAC code)
- [ ] Proofread each other's report sections
- [ ] Write the **member contributions** note in the report together
- [ ] Rehearse the 10-minute presentation together (Dec 19)
- [ ] Final zip of the code, report PDF and slides; submit before Dec 20, 11:59 pm

---

## Interface contract (agree on day 1)

This lets Member B build all evaluation and plotting code **before** training finishes, using dummy data.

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

**Loading a policy for evaluation:** Member A provides `load_policy(path) -> callable(obs) -> action` in `src/sac/agent.py` by **Dec 13**.

---

## Timeline

| Date | Member A (Training) | Member B (Analysis & Reporting) |
|------|---------------------|-------------------|
| **Thu Dec 11** | Set up the environment on the GPU machine; write networks and buffer; **start the SB3-SAC reference run** | Set up the environment; agree on the interface contract; random and zero baselines; start the wrappers |
| **Fri Dec 12** | Finish the SAC agent and training loop; validate on Pendulum or Hopper; start the PPO run | `evaluate.py` and video recording; start `plots.py` using dummy CSVs |
| **Sat Dec 13** | **Start 3 SAC seeds on Humanoid**; deliver `load_policy()` | `robustness.py`; write the Introduction |
| Sun Dec 14 | Monitor runs; queue the sensitivity sweeps | Test the evaluation and robustness code on early checkpoints; literature numbers |
| Mon Dec 15 | Sweeps running; write the Methodology section | Plotting for convergence and sensitivity; draft the Results structure |
| Tue Dec 16 | Finish the sweeps and ablation; hand over all logs and checkpoints | Robustness tests on the best checkpoint; progression videos |
| **Wed Dec 17** | Write the Challenges part; review B's plotting code | Generate all final figures and the results table; write the Results section |
| Thu Dec 18 | Slides 4–7; proofread B's sections | Conclusion, Insights; slides 1–3 and 8–12 |
| Fri Dec 19 | **Rehearse together**; clean code, check the README commands | **Rehearse together**; format the report to ≤ 8 pages, export the PDF |
| **Sat Dec 20** | Buffer → **submit together** | Buffer → **submit together** |

---

## Why this split is fair

| Area | Member A | Member B |
|------|----------|----------|
| Code written | Core RL algorithm (SAC) + training scripts + configs | Wrappers + baselines + evaluation + robustness + all plotting + requirements and README |
| Experiments | All training runs (long, but mostly unattended GPU time) | Baselines, robustness study, final evaluation, videos |
| Report sections | Methodology, Challenges (~3 pages) | Introduction, Results, Insights, Conclusion, formatting (~4–5 pages, but A supplies the data) |
| Presentation | ~5 min (algorithm and implementation) | ~5 min (environment and results) |
| Estimated hours | **~35–40 h** | **~35–40 h** |

- Member A's training runs are long but mostly unattended. To balance that, A also writes the **hardest code**, the SAC algorithm itself, which is the 30% implementation criterion.
- Member B has no GPU, so B takes **more of the writing and analysis**. Those parts decide the Reward Maximization (20%), Sensitivity and Convergence marks.
- Both members write code, write report sections, review each other's work and present half the slides, so each member can explain the whole project if asked in the viva.

### Draft contribution note (for the report)
> **Member A** implemented the SAC algorithm (networks, replay buffer, update rules, training loop), ran all training experiments on GPU (main runs, PPO and SB3 baselines, hyperparameter sweeps, ablation), and wrote the Methodology and Challenges sections.
> **Member B** implemented the environment wrappers, baseline policies, evaluation, robustness-testing and plotting pipeline, conducted the robustness and baseline studies and the literature comparison, and wrote the Introduction, Results, Discussion insights and Conclusion.
> Both members reviewed each other's code, co-wrote the README, and prepared and delivered the presentation equally.
