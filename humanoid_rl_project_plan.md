# CS-368 Semester Project Plan: Humanoid-v4 with Reinforcement Learning

**Course:** CS-368 Reinforcement Learning (Dr. Zuhair Zafar), SEECS NUST
**Group:** 2 students (Member A, Member B)
**Environment:** Gymnasium MuJoCo `Humanoid-v4`
**Main algorithm:** Soft Actor-Critic (SAC), written by us in PyTorch
**Comparison algorithms:** PPO (Stable-Baselines3), random policy, zero-action ("do nothing") policy
**Deadline:** Saturday, December 20, 2026, 11:59 pm. **That leaves 9 days from today (Dec 11), so compute time is the main constraint. Start the long training runs as early as possible.**

---

## 1. What we have to submit

| # | Deliverable | Format | Notes |
|---|-------------|--------|-------|
| 1 | Codebase | Zipped folder | Well documented, with a README that explains how to reproduce our results |
| 2 | Report | PDF, **max 8 pages** (references and appendices not counted) | Introduction, Methodology, Results, Discussion, Conclusion, plus a note on each member's contribution |
| 3 | Presentation | PPT or PDF slides | 10 minutes: environment, algorithm, implementation, results, challenges, future work |

### How the rubric maps to our work

| Rubric item | Report weight | Presentation weight | Where we cover it |
|-------------|------|------|-------------------|
| Environment selection | 10% | 15% | §2 below → Report Introduction |
| Algorithm justification | 15% | 20% | §3 → Report Introduction and Methodology |
| Algorithm implementation | **30%** | 20% | §4 → our own SAC, wrappers, normalization, documentation |
| Convergence analysis | 15% | 15% | §6.1 → learning curves, loss curves, stability across seeds |
| Reward maximization | **20%** | 15% | §6.2 → comparison against baselines, matplotlib plots, results table |
| Hyperparameter sensitivity | 10% | 15% | §6.3 → learning rate, entropy coefficient, batch size sweeps |
| Robustness (required in the brief) | — | — | §6.4 → changes to mass, friction and gravity, noise, pushes |
| Comparison with the literature | — | — | §6.5 → published SAC and PPO results on Humanoid |

Implementation (30%) and reward maximization (20%) carry the most weight in the report. Code quality and clear baseline plots matter most.

---

## 2. Environment: Humanoid-v4, and why we chose it

### Specification

| Property | Value |
|----------|-------|
| Observation space | `Box(376,)`: joint positions (excluding x,y of torso), joint velocities, center-of-mass inertia, center-of-mass velocities, actuator forces, external contact forces |
| Action space | `Box(-0.4, 0.4, (17,))`: torques for 17 joints (abdomen, hips, knees, shoulders, elbows) |
| Reward | `healthy_reward (5.0)` + `forward_reward (1.25 × x-velocity)` − `ctrl_cost (0.1 × Σa²)` − `contact_cost` |
| Termination | Torso height (z) leaves the range [1.0, 2.0], meaning the humanoid has fallen |
| Truncation | 1000 steps |
| Simulation | MuJoCo physics, frame_skip = 5 (dt = 0.015 s) |

### Why it counts as a complex problem (justification for the report)

- **Highest-dimensional standard MuJoCo task:** 376-dimensional state and 17-dimensional continuous action. Compare Hopper (11/3) and HalfCheetah (17/6).
- **Unstable by nature:** a biped falls within about 20–30 steps under random actions. The agent must learn balance before it can learn to move forward. Ant and HalfCheetah cannot fall over in the same way.
- **Under-actuated and contact-rich dynamics:** feet make and break contact with the ground, which makes the dynamics discontinuous.
- **Hard exploration:** a random policy almost never produces useful walking behavior. Early termination cuts episodes short and gives sparse useful signal.
- **A local optimum to avoid:** standing still for 1000 steps already earns ≈ 5 × 1000 = **~5000 return** from the healthy reward alone. A high return does not prove the agent walks, so we also report **forward velocity and distance travelled**. This point makes a good analysis contribution.
- **Expensive:** it needs millions of samples, which forces trade-offs between sample efficiency and wall-clock time. These trade-offs map onto CEP attributes WP-2 and WP-3.

---

## 3. Algorithm choice and justification

### Why not DQN or DDQN?
DQN needs a **discrete** action space. Humanoid has a 17-dimensional **continuous** action space. Discretizing each joint into only 3 bins already gives 3¹⁷ ≈ **129 million** actions, which is intractable. We should state this explicitly in the report, because it shows we considered all the options in the brief.

### Why not REINFORCE?
It has very high gradient variance, it is on-policy and sample-inefficient, and it is known to fail on high-dimensional locomotion within a reasonable budget.

### Why SAC (main algorithm)
| Humanoid challenge | How SAC addresses it |
|--------------------|-----------------------|
| Continuous, 17-D actions | A Gaussian policy with tanh squashing outputs continuous torques directly |
| Expensive samples | **Off-policy** learning with a replay buffer, so every transition is reused many times |
| Hard exploration, falls easily | **Maximum-entropy** objective that keeps the policy stochastic and exploring |
| Overestimated Q-values | **Twin Q-networks** (clipped double-Q, the same idea as Double DQN) |
| Sensitivity to hyperparameters | **Automatic entropy-temperature (α) tuning** with target entropy = −17 |
| Unstable training | Soft (Polyak) target network updates, τ = 0.005 |

SAC is the standard algorithm that reliably solves Humanoid in the original papers (Haarnoja et al., 2018). TD3 and DDPG are known to struggle on Humanoid.

### Why PPO as the comparison
PPO is the most widely used on-policy actor-critic method: stable and parallelizable, but sample-inefficient. Comparing it with SAC gives a clean **on-policy vs off-policy** analysis. That covers the brief's "compare with other solutions" item and gives a convergence-speed comparison.

### Baselines for reward maximization
1. **Random policy:** uniform random actions. Expected return ≈ 100–130, falls in about 25 steps.
2. **Zero-action policy:** all torques = 0. The humanoid collapses and shows a passive fall.
3. **PPO (SB3):** a stronger learned baseline.
4. **SB3 SAC (reference):** a sanity check that our own SAC reaches comparable performance.

---

## 4. Implementation plan

### 4.1 Tech stack
- Python 3.10/3.11
- `gymnasium[mujoco]` (≥ 1.0) and `mujoco` (≥ 3.0)
- `torch` (our own SAC implementation)
- `stable-baselines3` (PPO baseline and reference SAC)
- `tensorboard` and CSV logging, `matplotlib`, `pandas` and `seaborn` for plots
- `moviepy` for recording agent videos (needed for the presentation)

> If `Humanoid-v4` raises errors with the installed MuJoCo version, use `Humanoid-v5` (same task with minor fixes) and note the reason in the report.

### 4.2 Repository structure
```
humanoid-rl/
├── README.md                 # setup, how to train/evaluate/plot, reproduce results
├── requirements.txt          # pinned versions
├── configs/
│   ├── sac_default.yaml
│   ├── ppo_default.yaml
│   └── sweeps/               # hyperparameter sweep configs
├── src/
│   ├── sac/
│   │   ├── networks.py       # Actor (Gaussian + tanh), twin Critic
│   │   ├── replay_buffer.py
│   │   └── agent.py          # SAC update logic, auto-α
│   ├── train_sac.py          # our SAC training loop
│   ├── train_ppo_sb3.py      # PPO baseline
│   ├── train_sac_sb3.py      # reference SAC
│   ├── baselines.py          # random / zero-action evaluation
│   ├── wrappers.py           # obs normalization, robustness perturbation wrappers
│   ├── evaluate.py           # deterministic evaluation, video recording
│   ├── robustness.py         # mass/friction/gravity/noise/push tests
│   └── utils.py              # seeding, logging, checkpointing
├── scripts/
│   ├── run_main.sh           # 3 seeds of SAC
│   └── run_sweeps.sh
├── analysis/
│   └── plots.py              # all figures for report/slides
├── results/                  # CSV logs, checkpoints, figures, videos (gitignored where large)
└── report/
```

### 4.3 Our SAC implementation
- **Actor:** MLP 376 → 256 → 256 → (μ, log σ) for 17 dims. Clamp log σ to [−20, 2]. Use the reparameterization trick, tanh squashing with the log-prob correction, and scale the output to [−0.4, 0.4].
- **Critics:** two Q-networks (s, a) → 256 → 256 → 1, plus target copies.
- **Losses:**
  - Critic: MSE to `r + γ(1−d)(min Q_targ(s′,a′) − α log π(a′|s′))`
  - Actor: `E[α log π(a|s) − min Q(s,a)]`
  - Temperature: `−log α · (log π + target_entropy)`
- **Handling termination and truncation correctly:** only `terminated` (a fall) cuts the bootstrap. `truncated` (the 1000-step limit) must **not** set `d = 1`. Getting this wrong is a common bug. Mention it in the report as part of handling the environment correctly.
- **Warm-up:** 10k steps of random actions before learning starts.
- **Logging:** episodic return and length, forward velocity (`info["x_velocity"]`), distance (`info["x_position"]`), critic loss, actor loss, α, policy entropy, mean Q-value. Log every episode and evaluate every 10k steps.
- **Checkpointing** every 50k steps so we can resume if a run crashes.
- **Verify correctness first** on a cheap environment (e.g., `Pendulum-v1` or `Hopper-v4`) before spending hours on Humanoid.

### 4.4 Environment handling (rubric: "reward shaping, normalization")
- **Observation normalization:** a running mean and std wrapper. Run it as an ablation: SAC with and without normalization. PPO uses `VecNormalize`.
- **Reward scaling:** try scaling rewards (e.g., ×0.1) in one ablation run, or just discuss it.
- **Optional reward shaping experiment:** raise the `forward_reward_weight` or lower the `healthy_reward` to push the agent out of the "stand still" optimum. Only do this if time allows, and evaluate on the **original** reward.
- **Seeding:** fixed seeds for torch, numpy and the env. Run 3 seeds for the main results.

### 4.5 Default hyperparameters (SAC)
| Hyperparameter | Value |
|----------------|-------|
| Learning rate (actor, critic, α) | 3e-4 |
| Discount γ | 0.99 |
| Polyak τ | 0.005 |
| Batch size | 256 |
| Replay buffer | 1,000,000 |
| Hidden layers | [256, 256], ReLU |
| Learning starts | 10,000 |
| Gradient steps per env step | 1 |
| Target entropy | −17 (= −dim(A)) |
| Total timesteps (main) | 1,000,000 (more if time allows) |

PPO: SB3 with `VecNormalize`, 8–16 parallel envs, rl-baselines3-zoo-style hyperparameters, 1–2M timesteps.

---

## 5. Compute budget (most important practical constraint)

Expect roughly **3–8 hours per 1M-step SAC run** on a laptop CPU (faster on a GPU). With 9 days we must parallelize:

| Experiment | Steps | Runs | Where |
|------------|-------|------|-------|
| Our SAC, main | 1M | 3 seeds | Member A's PC and Member B's PC, run in parallel processes |
| SB3 SAC, reference | 1M | 1 seed | Kaggle or Colab |
| SB3 PPO baseline | 1–2M | 1–2 seeds | Any machine (fast with parallel envs) |
| Sensitivity sweeps | **300k** each | ~9 runs | Split between both PCs and Kaggle |
| Ablations (obs norm) | 300k | 1–2 runs | Whoever is free |
| Random and zero baselines | 100 episodes | — | Minutes |

**Rule:** start the main SAC runs by **Dec 13 at the latest**. Everything else fits around them.
Free GPU options: Kaggle (about 30 GPU hours per week, sessions up to 12 h) and Google Colab (sessions time out, so checkpoint often).

---

## 6. Experiments and analysis

### 6.1 Convergence analysis
- **Plots:** evaluation return vs environment steps (mean ± std over 3 seeds), training episodic return (smoothed), episode length vs steps (how long the agent survives), critic and actor loss, α and entropy over time, mean Q-value.
- **Discussion points:**
  - At what step count does the agent stop falling (episode length reaches 1000)?
  - When does forward velocity start to increase?
  - Variance across seeds, which measures stability.
  - Plateaus and dips, and their links to α collapse or Q overestimation.
- Show SAC vs PPO on the same axes (vs env steps **and** vs wall-clock time), which illustrates the sample-efficiency trade-off.

### 6.2 Reward maximization
- **Final results table:** mean ± std return over 20 deterministic evaluation episodes for random, zero-action, PPO, SB3-SAC and our SAC. Also include episode length, average forward velocity and distance travelled.
- **Bar chart** of final returns. **Learning-curve plot** with the baselines drawn as horizontal lines.
- **Videos/GIFs** of the agent at checkpoints (e.g., 50k, 200k, 500k, 1M steps), showing the progression fall → stand → shuffle → walk. These work very well in the presentation.

### 6.3 Hyperparameter sensitivity (300k-step runs, one change at a time from the default)
| Hyperparameter | Values |
|----------------|--------|
| Learning rate | 1e-4, **3e-4**, 1e-3 |
| Entropy coefficient α | **auto**, fixed 0.05, fixed 0.2 |
| Batch size | 128, **256**, 512 |
| (optional) Discount γ | 0.98, **0.99**, 0.995 |
| (optional) Network width | [128,128], **[256,256]**, [512,512] |

Plot learning curves per hyperparameter (one subplot each) plus a summary plot of final return vs value. Discuss which hyperparameters SAC is most sensitive to.

### 6.4 Robustness and generalization
Evaluate the **trained** SAC policy, with no retraining, under changes to the environment:
- **Body mass** scaled by 0.8×, 0.9×, 1.1×, 1.2× (via `env.unwrapped.model.body_mass`)
- **Ground friction** scaled by 0.5× to 1.5× (`model.geom_friction`)
- **Gravity** changed by ±10–20% (`model.opt.gravity`)
- **Observation noise:** Gaussian noise with σ ∈ {0.01, 0.05, 0.1}
- **Action noise or actuator weakness:** multiply actions by 0.8 or add noise
- **External pushes:** apply a random force to the torso mid-episode (`data.xfrc_applied`)
- **Larger initial-state noise** (`reset_noise_scale`)

Plot return (and fall rate) vs perturbation strength. Compare SAC with PPO if time allows.

### 6.5 Comparison with the literature
Compare our numbers with published results (cite the sources):
- Haarnoja et al. (2018), *Soft Actor-Critic*: SAC reaches about 5000–6000+ on Humanoid after a few million steps.
- Fujimoto et al. (2018), *TD3*, and Schulman et al. (2017), *PPO*, for context.
- The rl-baselines3-zoo benchmark tables and CleanRL benchmark reports.
Remember the "standing still ≈ 5000" point: compare velocity and distance as well, not only return.

---

## 7. Report outline (max 8 pages)

1. **Introduction (~1 page):** MuJoCo and Humanoid background, problem statement, why it is a complex problem, why SAC.
2. **Environment (~0.5 page):** state and action spaces, reward terms, termination, challenges.
3. **Methodology (~2 pages):** SAC theory (max-entropy objective), **pseudocode**, network architecture, training pipeline diagram, environment handling (normalization, termination vs truncation), hyperparameter table, baselines, experimental protocol (seeds, evaluation frequency).
4. **Results (~3 pages):** convergence plots, reward maximization table and plots, sensitivity plots, robustness plots, comparison with the literature.
5. **Discussion (~1 page):** challenges (compute, the stand-still optimum, instability), insights, possible improvements (e.g., REDQ or DroQ for higher update-to-data ratios, longer training, curriculum, symmetry).
6. **Conclusion (~0.5 page):** key takeaways and lessons learned.
7. **Member contributions:** a short note for each member (required by the collaboration policy).
8. References and appendix (not counted toward the 8 pages): full hyperparameters and extra plots.

### SAC pseudocode (for the Methodology section)
```
Initialize actor π_φ, critics Q_θ1, Q_θ2, targets θ̄1←θ1, θ̄2←θ2, log α, replay buffer D
for t = 1 … T:
    if t < learning_starts: a ~ Uniform(action space)
    else:                   a ~ π_φ(·|s)
    s', r, terminated, truncated ← env.step(a)
    store (s, a, r, s', terminated) in D
    s ← s' (reset if terminated or truncated)
    if t ≥ learning_starts:
        sample batch B from D
        a' ~ π_φ(·|s');  y = r + γ(1 − terminated)(min_i Q_θ̄i(s',a') − α log π_φ(a'|s'))
        update θi by minimizing (Q_θi(s,a) − y)²       for i = 1,2
        ã ~ π_φ(·|s);    update φ by minimizing α log π_φ(ã|s) − min_i Q_θi(s,ã)
        update α by minimizing −α (log π_φ(ã|s) + H_target)
        θ̄i ← τ θi + (1 − τ) θ̄i
```

---

## 8. Presentation outline (10 minutes, about 10–12 slides)

| Time | Slides | Content |
|------|--------|---------|
| 1 min | 1–2 | Title; Humanoid environment overview with a video of a random agent falling |
| 1.5 min | 3 | Why Humanoid is hard (state and action dimensions, balance, contacts, the stand-still optimum) |
| 2 min | 4–5 | Why SAC (table of challenges vs SAC features, why not DQN), architecture and pseudocode |
| 1 min | 6 | Implementation and training pipeline, environment handling |
| 3 min | 7–10 | Results: learning curves, baseline comparison table, sensitivity, robustness, **video of the trained agent walking** |
| 1 min | 11 | Challenges, key findings, future directions |
| 0.5 min | 12 | Summary and questions |

Both members present, splitting the slides evenly.

---

## 9. Division of work

| Member A | Member B |
|----------|----------|
| Implement our SAC (networks, buffer, agent, training loop) | Set up the environment, wrappers, baselines (random, zero), PPO and SB3-SAC scripts |
| Run the main SAC seeds | Run the PPO baseline and the sensitivity sweeps |
| Convergence analysis and loss plots | Robustness test script and plots |
| Report: Methodology and pseudocode, Discussion | Report: Introduction and environment, Results tables, literature comparison |
| Slides: algorithm and implementation | Slides: environment, results, videos |
| **Shared:** README, `analysis/plots.py`, Conclusion, rehearsal, final zip | |

Use a shared GitHub repo so both members can work on the code at the same time.

---

## 10. Timeline (Dec 11 → Dec 20)

| Date | Member A | Member B | Milestone |
|------|----------|----------|-----------|
| **Thu Dec 11** | Write SAC networks, buffer and agent | Install dependencies, confirm Humanoid-v4 runs and renders; random/zero baselines; **start the SB3-SAC reference run** (safety net) | Environment works, baselines measured |
| **Fri Dec 12** | Finish the training loop and logging; verify on Pendulum or Hopper | PPO script; start the PPO run; sweep configs | SAC verified |
| **Sat Dec 13** | **Start the 3 main SAC seeds on Humanoid** (1M steps) | Start the sensitivity sweeps (300k) on a 2nd PC or Kaggle | All long runs running |
| Sun Dec 14 | Watch runs, fix bugs; write `plots.py` | Watch sweeps; write `robustness.py` | — |
| Mon Dec 15 | Report draft: Methodology and pseudocode | Report draft: Introduction and environment | Report half drafted |
| Tue Dec 16 | Main runs finishing; record checkpoint videos | Run robustness tests on the best checkpoint | All training done |
| **Wed Dec 17** | Convergence plots and analysis | Results table, sensitivity and robustness plots, literature comparison | All figures done |
| Thu Dec 18 | Discussion, Conclusion | Results section; start the slides | Full report draft |
| Fri Dec 19 | Proofread the report (≤ 8 pages); README; clean the code | Finish the slides; embed the videos | **Rehearse the 10-minute talk** |
| **Sat Dec 20** | Buffer for fixes → **submit code zip, report PDF and slides before 11:59 pm** | | Submitted |

---

## 11. Risks and fallbacks

| Risk | Mitigation |
|------|-----------|
| Our SAC has a bug and does not learn | Verify on Pendulum or Hopper first; compare against the SB3-SAC reference run started on day 1 |
| Training is too slow | Cut to 500k steps for seeds 2 and 3; shorter sweeps (200k); use Kaggle; run several processes in parallel |
| The agent learns to stand still (~5000) but not walk | Report it honestly as an analysis point; try the forward-reward-weight shaping ablation; train longer |
| A run crashes partway through | Checkpoint every 50k steps, with resume support |
| `Humanoid-v4` deprecation or version problems | Pin versions in `requirements.txt`; fall back to `Humanoid-v5` and explain why |
| The report goes over 8 pages | Move extra plots and hyperparameter tables to the appendix |

---

## 12. Final submission checklist
- [ ] Code is clean and commented, with docstrings for each module
- [ ] README: installation, exact commands to train, evaluate and plot, expected results, hardware used
- [ ] `requirements.txt` with pinned versions
- [ ] Trained model checkpoints included (or a download link if too large)
- [ ] Report PDF of 8 pages or fewer, containing all 5 required sections, pseudocode, plots, tables and member contributions
- [ ] Every plot has axis labels, units, legends, and seeds or shaded std
- [ ] Baseline comparison table (random, zero, PPO, SAC)
- [ ] Sensitivity and robustness sections both included
- [ ] Slides (PPT/PDF) with agent videos
- [ ] Presentation rehearsed to 10 minutes or less
- [ ] Code zip, report and slides submitted before **Dec 20, 11:59 pm**
