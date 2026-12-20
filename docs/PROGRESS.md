# Progress Log (Member A: Training)

A dated record of what was done, why, and what came out of it. Newest entries at the bottom.
Use it as raw material for the report's Methodology and Discussion (Challenges) sections.

---

## 2026-12-12: Environment setup

**Machine:** Windows 11, NVIDIA RTX 4070 Laptop GPU (8 GB), 16 CPU threads, 15 GB RAM, Python 3.13.

- The system Python had a CPU-only PyTorch and no MuJoCo, so we created a project virtual
  environment (`.venv`) with PyTorch built for CUDA 12.8, `gymnasium[mujoco]`,
  Stable-Baselines3, and logging/plotting/video tools. Exact versions: `requirements.txt`.
- **Design constraint found:** only 15 GB of RAM (often under 3 GB free with other apps open)
  and an 8 GB GPU. A standard 1M-transition SAC replay buffer for Humanoid needs ~3 GB, so
  three parallel seeds would not fit in RAM. This shaped the replay buffer design below.

## 2026-12-12: SAC implementation

Written from scratch in PyTorch (`src/sac/`). Key decisions:

| Decision | Why |
|----------|-----|
| Squashed Gaussian actor with tanh, scaled to ±0.4 | Humanoid's actions are bounded continuous torques; tanh keeps actions in range while the log-prob is corrected for the change of variables |
| Numerically stable tanh correction `2(log2 − u − softplus(−2u))` | The naive `log(1 − tanh²u)` gives `-inf` when tanh saturates |
| Twin Q-networks + target networks (Polyak, τ = 0.005) | Clipped double-Q reduces overestimation; slow targets stabilize bootstrapping |
| Learned temperature α, target entropy −17 | Removes the most sensitive SAC hyperparameter; α adapts as the policy improves |
| Bootstrap mask uses `terminated` only | The 1000-step time limit is not a real terminal state; masking it would teach the critic that the world ends at t = 1000 |
| **Memory-efficient replay buffer on the GPU** | Each observation is stored once and transitions point to their next observation (see `src/sac/replay_buffer.py`). Halves memory: 1.5 GB instead of 3 GB per 1M transitions, so 3 seeds fit on the 8 GB GPU and batches never need a CPU→GPU copy |
| Optional running-mean/std observation normalization | Humanoid's observations mix very different scales; kept as an ablation because the SAC paper does not normalize |
| Metrics kept as GPU tensors, converted once per episode | `.item()` after every update forces a GPU sync and slows training noticeably |
| Fused Adam on CUDA | Fewer kernel launches per optimizer step |

**Training script** `src/train_sac.py`: logs `train_log.csv` (one row per episode) and
`eval_log.csv` (5 deterministic episodes every 10k steps) in the format agreed with Member B,
saves `step_N.pt` every 50k steps, `best.pt`, and `last.pt` (with optimizer states, for
`--resume`), and writes TensorBoard logs.

**Comparison scripts** `src/train_sb3.py`: PPO (8 parallel envs, VecNormalize) and SB3-SAC
(same hyperparameters as ours). A callback (`src/sb3_common.py`) makes them write the same CSV
files and checkpoint names as our SAC.

**Unit tests** `tests/test_sac_components.py`: replay buffer returns the correct next
observation (including across episode ends and ring wrap-around), the squashed-Gaussian
log-probability matches a direct calculation, and the running normalizer matches NumPy.

## 2026-12-12: Verification and the speed problem

**Unit tests:** all 4 pass (`python -m tests.test_sac_components`).

**Pendulum sanity check** (`configs/sac_pendulum.yaml`, 20k steps): evaluation return goes
from −1582 (random) to **−96.6** by 8k steps (around −150 counts as solved). α decays
smoothly from 1.0 to 0.01 as the policy becomes confident. **The algorithm learns correctly.**

**Problem: training was far too slow.** Only **40 steps/s**, so one 1M-step Humanoid run would
take ~7 hours, and 3 seeds + 8 sweeps would not fit before the deadline.

`scripts/benchmark_speed.py` showed where the time went (milliseconds per call):

| Part | GPU (eager) | CPU, 1 thread | CPU, 4 threads | **GPU + CUDA graphs** |
|------|------------:|--------------:|---------------:|----------------------:|
| env.step | 0.36 | 0.36 | 0.36 | 0.21 |
| agent.act | 2.96 | 0.34 | 0.37 | **0.11** |
| buffer.add | 0.22 | 0.04 | 0.03 | 0.10 |
| update (sample + learn) | **19.9** | 27.2 | 19.9 | **0.82** |
| **steps/s (one run)** | **43** | 36 | 49 | **805** |

**Diagnosis:** the GPU itself is fast (7.9 TFLOPS on a large matrix multiply), but launching
one tiny GPU kernel costs **~44 µs** on this Windows laptop (WDDM driver). A SAC update with
256-unit networks is several hundred tiny kernels, so the GPU spent almost all its time waiting
for the CPU to launch work. The networks are too small for the GPU to help, and the CPU
alone is too slow.

**Fix: CUDA graphs** (`SACAgent.capture_graphs`). After warm-up, one complete update (batch
sampling, critic, actor and α steps, target update) and the action selection are recorded once
as CUDA graphs and replayed with a single launch each. Needed changes:
- Optimizers created with `capturable=True` (their step counters live on the GPU).
- Batch sampling inside the graph: the sampling range is held in a device tensor refreshed
  before each replay, since a graph cannot read Python numbers.
- Gaussian sampling written by hand: `torch.distributions.Normal` validates its arguments,
  which forces a GPU→CPU sync that is illegal during capture.
- Observation-normalizer statistics updated in place, so the graph sees new values.

**Result: ~19× faster** (43 → 805 steps/s in the benchmark, ~760 steps/s in real Humanoid
training). Pendulum re-run with graphs: same curve and α trajectory, best return −96.1.
**One 1M-step Humanoid run now takes ~25 minutes instead of ~7 hours.**

For comparison, Stable-Baselines3's SAC (no CUDA graphs) runs at only ~72 steps/s on the same
machine.

**End-to-end Humanoid test** (32k steps): training, evaluation, checkpoints (3.3 MB each),
`--resume` and CPU loading via `load_any_policy` all work. PPO (~2400 steps/s with 8 CPU
envs) and SB3-SAC smoke tests also pass, including their loaders.

> **Report material (Challenges / WP-2 trade-offs):** compute budget vs. number of experiments;
> GPU memory vs. number of parallel seeds (solved with the shared-observation replay buffer);
> kernel-launch overhead vs. small networks (solved with CUDA graphs).

## 2026-12-12: Main training runs started

Our SAC, `configs/sac_default.yaml`, seeds 0, 1 and 2, 1M steps each, running in parallel on
the GPU (`results/sac_default_seed{0,1,2}/`).

## 2026-12-12: Main results: our SAC, 3 seeds × 1M steps (+ PPO baseline)

All three seeds finished without errors in ~1.3 h each (running in parallel on one GPU, so
~260 steps/s each). PPO (2M steps, 8 envs in one CPU process) took 0.7 h.

| Run | Final eval (mean of last 5 evals) | Best eval | Eval episode length | Forward velocity (m/s) | Steps to reach 1000 / 3000 / 5000 |
|-----|------:|------:|------:|------:|------|
| SAC seed 0 | 4806 ± 1173 | 5694 | 859 | 0.53 | 110k / 250k / 320k |
| SAC seed 1 | 5455 ± 173 | 5662 | 1000 | 0.44 | 160k / 260k / 280k |
| SAC seed 2 | 4372 ± 1173 | 5488 | 817 | 0.34 | 150k / 340k / 450k |
| PPO (2M steps) | 3076 ± 322 | 3473 | 558 | 0.51 | 920k / 1940k / never |

Training episodes over the last 100k steps: average return 4900–5440, falls in 1–21% of
episodes, ~5–7 m travelled per 1000-step episode.

**Observations (for the report):**
- **SAC is much more sample-efficient than PPO:** SAC passes 3000 at 250–340k steps; PPO
  needs ~1.94M, i.e. **6–8× more samples**, and still falls in most evaluation episodes after 2M.
- **Stable across seeds:** all 3 seeds reach 5000+ between 280k and 450k steps.
- **The stand-still/shuffle optimum is real:** a return of ~5000 is almost entirely the healthy
  reward (5 per step × 1000 steps). The forward reward is only 1.25 × 0.45 m/s × 1000 ≈ 560.
  The agent learned to **balance robustly and shuffle forward slowly**, not to walk fast.
  This is why we report velocity and distance next to the return.
- The ± 1173 on seeds 0 and 2 comes from an occasional evaluation episode where the humanoid
  falls, which shows the final policy is not perfectly robust even on the training conditions.
- Comparable to published SAC Humanoid results (≈5000–6000 after 1–3M steps in Haarnoja et al., 2018).

Summary table generated with `python -m scripts.summarize_results`.

## 2026-12-13: Hyperparameter sweeps (seed 0) and a reproducibility check

8 runs × 300k steps (`configs/sweeps/`), 4 at a time on the GPU, ~0.45 h each. All finished
without errors.

| Variant | Final eval at 300k (mean of last 5 evals) | Best eval | Eval ep. length |
|---------|------:|------:|------:|
| **default** (auto α, lr 3e-4, batch 256) | **3187** | 4070 | 614 |
| batch size 128 | 2330 | 3336 | 445 |
| batch size 512 | 2023 | 2937 | 385 |
| fixed α = 0.05 | 1794 | 2859 | 349 |
| lr = 1e-4 | 1353 | 1663 | 258 |
| observation normalization on | 1280 | 1623 | 235 |
| lr = 1e-3 | 1059 | 1277 | 202 |
| fixed α = 0.2 | 990 | 1279 | 190 |

**Reproducibility check:** the 300k reference run (`sac_sweepbase_seed0`) and the first 300k
steps of the main run `sac_default_seed0` give **identical evaluation returns at all 30
evaluation points**. Training is fully deterministic for a given seed, even with CUDA graphs and
several runs sharing the GPU. This also means the reference curves for other seeds can be
taken from the main runs.

**Caution: seed noise.** At 300k the three default seeds score 3187, 4053 and **1213** (mean
of evaluations at 260–300k). Most sweep variants fall inside that range, so a single seed cannot
show whether batch size, lr = 1e-4 or observation normalization really hurt. Only **fixed
α = 0.2** and **lr = 1e-3** are clearly below every default seed. → We are running seeds 1 and
2 for every sweep variant (14 more runs) to make the sensitivity analysis statistically
meaningful.

**Early interpretation (to confirm with 3 seeds):**
- *Temperature α:* a fixed α = 0.2 (the SAC v1 value) is far too much entropy for Humanoid's
  per-step reward scale (~5). The policy stays too random to balance. Automatic tuning settles at
  α ≈ 0.05–0.07 by itself, and is still better than a fixed 0.05, because it starts high
  (exploration) and decreases as the policy improves.
- *Learning rate:* 1e-3 makes the critic unstable; 1e-4 learns too slowly within 300k steps.
- *Observation normalization:* did not help (worse at 300k). A likely reason is that the running
  statistics keep shifting the critic's inputs early in training.

## 2026-12-13: Reward-shaping experiment started; SB3-SAC postponed

- **`sac_fwd2x_seed0`** (`configs/sac_fwd2x.yaml`): trains with the forward-reward weight
  doubled (1.25 → 2.5) and is **evaluated on the original reward**. It tests whether the
  stand-and-shuffle optimum can be escaped by shaping. Added the `eval_env_kwargs` config option
  for this.
- **SB3-SAC reference run postponed:** SB3's replay buffer keeps 3 GB in RAM, which together
  with the extra sweep seeds would exceed the laptop's 15 GB. It will run after the sweeps.
- PPO now steps its 8 environments in one process (`vec_env: dummy`). Eight subprocesses would
  each load PyTorch (~2.5 GB RAM in total), and a Humanoid step is only ~0.2 ms.

## 2026-12-13: Reward-shaping result: doubling the forward reward makes the agent walk

`sac_fwd2x_seed0`: 1M steps, forward-reward weight 2.5 instead of 1.25 during training,
**evaluated on the original reward**. Finished in 1.0 h without errors.

| Run | Final eval, original reward (last 5) | Best eval | Eval ep. length | Forward velocity (m/s) | Distance per training episode (last 100k) |
|-----|------:|------:|------:|------:|------:|
| SAC default, seed 0 | 4806 | 5694 | 859 | 0.53 | 6.9 m |
| SAC default, seed 1 | 5455 | 5662 | 1000 | 0.44 | 7.0 m |
| SAC default, seed 2 | 4372 | 5488 | 817 | 0.34 | 5.3 m |
| **SAC forward ×2, seed 0** | **6023** | **6265** | 971 | **1.06** | **14.9 m** |

- **Forward speed roughly doubles** (1.06 vs 0.34–0.53 m/s), and distance per episode doubles.
- Even on the **original** reward it scores higher than every default seed, because faster
  walking earns more forward reward while it still almost never falls (3% of training episodes).
- It reaches 3000 and 5000 about as fast as the defaults (270k / 350k steps), so shaping did
  not slow learning down.
- **Interpretation:** with the default weights, falling costs the 5/step healthy reward for all
  remaining steps, while moving faster earns only 1.25 × velocity per step. So the agent learns
  that cautious shuffling is the safe choice. Doubling the forward weight changes that trade-off
  enough for a real walking gait to pay off. This is a concrete example of reward design
  changing *what* behavior is learned, not just how fast.
- Caveat: one seed only.

## 2026-12-13: Sweep seeds (fixing a launcher bug)

The extra sweep seeds were launched with `-Seeds 1,2`, but `powershell -File` passes `1,2` as a
single string and the `[int[]]` parameter turned it into **seed 12**. Those 7 runs are valid
(just a different seed), so we kept them, added the seed-12 default reference
(`sac_sweepbase_seed12`), and are running seed 1 as well. Final sweep design: **seeds 0, 1
and 12 for every variant**, with defaults from `sac_sweepbase_seed0`, `sac_default_seed1`
(first 300k steps) and `sac_sweepbase_seed12`. `scripts/run_sweeps.ps1` now takes seeds as a
comma-separated string.

## 2026-12-13: Sensitivity analysis, final (3 seeds per variant)

All 22 sweep runs finished without errors. Score = mean evaluation return over the 5
evaluations between 260k and 300k steps (`python -m scripts.summarize_results --sweeps`).
"vs default" compares each variant with the default **on the same seed** (paired), which
removes most of the seed-to-seed noise.

| Variant | Seed 0 | Seed 1 | Seed 12 | Mean ± std | vs default (paired mean) | Worse on all 3 seeds |
|---------|------:|------:|------:|------:|------:|:---:|
| **default** (auto α, lr 3e-4, batch 256) | 3187 | 4053 | 2291 | **3177 ± 881** | — | |
| lr = 1e-4 | 1353 | 1742 | 3258 | 2118 ± 1007 | −1059 | |
| lr = 1e-3 | 1059 | 916 | 622 | 866 ± 223 | −2311 | yes |
| fixed α = 0.05 | 1794 | 1871 | 1519 | 1728 ± 185 | −1448 | yes |
| fixed α = 0.2 | 990 | 562 | 767 | 773 ± 214 | −2404 | yes |
| batch 128 | 2330 | 2618 | 1134 | 2027 ± 787 | −1150 | yes |
| batch 512 | 2023 | 4599 | 1390 | 2671 ± 1700 | −506 | |
| observation normalization | 1280 | 2361 | 1690 | 1777 ± 546 | −1400 | yes |

**Conclusions (for the Hyperparameter Sensitivity section):**
1. **Most sensitive: the entropy temperature α and the learning rate.** A fixed α = 0.2 (the
   SAC v1 default) cuts performance by ~75%, and lr = 1e-3 by ~73%, on every seed.
2. **Automatic α tuning matters.** It beats even a well-chosen fixed α = 0.05 (roughly the
   value auto-tuning ends at) on every seed, because it explores with a high α early and lowers
   it as the policy improves. A fixed α must compromise between the two phases.
3. **lr = 1e-3 is unstable** (the critic's targets move too fast); **lr = 1e-4 is mostly too
   slow** within 300k steps, though one seed (12) did better than its default.
4. **Batch size is the least sensitive:** 512 is within seed noise of 256 (better on seed 1,
   worse on 0 and 12); 128 is consistently a bit worse (noisier gradients).
5. **Observation normalization hurt on every seed**, so it is off in our final configuration.
   Likely cause: the running statistics change quickly early in training, so the critic's
   inputs keep shifting. The SAC paper also trains without it.
6. **Seed variance is large** (default: 2291–4053 at 300k). Single-seed sweeps would have been
   misleading for batch size and lr = 1e-4, which justifies running 3 seeds.

## 2026-12-13: Export for sharing, documentation, report drafts

- **`scripts/export_policies.py`:** full checkpoints add up to ~400 MB (critics and optimizer
  states), too much for git. The script writes policy-only files (actor + normalizer, ~0.7 MB)
  to `results/<run>/policies/`: every 100k steps for 1M runs, the final step for sweeps, and
  milestones for PPO and SB3-SAC. ~95 MB in total, committed. `checkpoints/` stays local
  (`.gitignore`). Checked that exported policies load and run on the CPU.
- **`scripts/summarize_results.py`:** results table for all runs; `--sweeps` gives the 3-seed
  sensitivity table.
- **Handoff for Member B:** `docs/HANDOFF_MEMBER_B.md`.
- **Report drafts (Member A's sections):** `docs/report/methodology.md`,
  `docs/report/challenges.md`, and slide content with speaker notes,
  `docs/report/slides_4-7_member_a.md`.
- SB3-SAC reference run in progress at the time of writing.

## 2026-12-13: SB3-SAC reference finished — Member A's part complete

`sb3sac_default_seed0`, SB3 2.9.2 SAC, same hyperparameters as `sac_default`, 1M steps, 3.2 h
(~86 steps/s on average), no errors (stderr only has the Humanoid-v4 deprecation warning).

| | Final eval (last 5) | Best | Length | Velocity | Steps to 1000 / 3000 / 5000 |
|---|---:|---:|---:|---:|---|
| SB3-SAC, seed 0 | 5043 ± 439 | 5598 | 931 | 0.43 m/s | 140k / 320k / 350k |
| Our SAC, 3 seeds | 4878 (4372–5455) | 5615 | 892 | 0.44 m/s | 110–160k / 250–340k / 280–450k |

- **Conclusion:** our from-scratch SAC learns as well as SB3's implementation. The SB3 run falls
  inside our seed range on every metric, so there is no sign of a bug in our implementation.
- **Speed:** ours ~760 steps/s vs SB3 ~86 steps/s on the same machine, ~9× faster, because of
  the CUDA-graph update and the GPU replay buffer (see the speed entry above).
- Exported to `results/sb3sac_default_seed0/policies/` (250k, 500k, 1M, best; 7.5 MB each because
  SB3's zip files hold the whole model). The 1M policy reloaded on CPU: return 5585, 1000 steps,
  8.8 m forward.
- All Member A training is done. Next: Member B takes over evaluation, robustness, plots and the
  report ([`HANDOFF_MEMBER_B.md`](HANDOFF_MEMBER_B.md)).
- **Viewer:** `scripts/watch_policy.py` shows any exported policy in the MuJoCo 3D viewer or
  records an MP4 (`--video`). Checked: `sac_fwd2x_seed0/policies/best.pt` → 6283, 1000 steps,
  16.9 m forward in the recording.

---

# Member B: Evaluation, analysis and reporting

## 2026-12-14: Evaluation code, final results, robustness, report and slides

**Code.** `src/wrappers.py`, `src/baselines.py`, `src/evaluate.py`, `src/robustness.py`, `analysis/plots.py`,
`report/build_report.py`, `report/build_slides.py`, and 15 new tests (19 in total).

**Protocol.** Last policy of every run (not `best`), 20 deterministic episodes per policy, seeds from 50,000, which neither
training nor the evaluations during training used. Results: `analysis/data/final_eval_table.md`. They differ slightly from
the "mean of the last 5 evaluations" above (SAC 5058 instead of 4878) because the episodes are different.

**Two loading bugs fixed in `src/policies.py`:**
- The PPO files crashed Python 3.12 (access violation, no error message). SB3 stores the learning-rate schedule as Python
  bytecode, and ours was saved with Python 3.13. The schedules are now replaced on loading.
- Loading SB3-SAC allocated its empty 1M replay buffer (~6 GB of RAM). It is now created with size 1.

**Corrections to the Methodology draft:**
- Humanoid-v4 has **no contact-cost term**: it was removed in v4 and restored in v5 (checked in the Gymnasium source).
- "TD3 struggles on Humanoid" holds for the curve in the SAC paper, but CleanRL (5035) and Tianshou (5190) report good TD3
  results. The text now says that results vary between implementations.
- PPO does not discard a batch after *one* update (ours does 10 epochs). Reworded.

**Findings beyond the training logs:**
- `best` checkpoints are not reliably better on new episodes: PPO 2201 (best) vs 2905 (last), SAC seed 1 5217 vs 5598.
- α is not monotonic: 1 → 0.05 at 50–100k steps, up to 0.08 at 380k, back to 0.05 at 1M.
- Only 11% of the default SAC's reward comes from moving, 21% for the shaped agent.
- Robustness (4500 episodes): noise and gravity are harmless; weak motors, pushes of 200 N and very low friction are not.
  The shaped agent is more robust in most tests. Seeds differ a lot (mass ×1.2: 3566 / 5717 / 1526).
- **PPO collapses at ±10% body mass** (2905 → 270). The 13 body masses are constant observation entries, so VecNormalize divides
  them by almost zero and any change is clipped at ±10. Control experiment (`--mass-check`): with those entries reset to
  their training value, PPO reaches 889 (×0.9) and 1274 (×1.1). Normalization explains part of the collapse, not all.

**Literature numbers** were read from the primary sources: CleanRL docs, Tianshou and RL Baselines3 Zoo benchmark files, and
Figure 1 of arXiv:1812.05905 (read off the plot, marked ≈).

## 2026-12-20: Report redesigned

- Formal article layout (`report/report.css`): title block, abstract, one serif family, captioned and numbered tables,
  numbered equations, SAC pseudocode as Algorithm 1, running header.
- Text in `docs/report/` shortened and made more formal; no result changed. The final-performance bar chart and the robustness limits
  table moved to the appendix. Contributions moved after the conclusion, with names instead of "Member A/B".
- `analysis.plots --report` draws the figures as SVG at the printed width, so labels are readable. The slide PNGs are unchanged.
- Final slides: `report/presentation.pptx`. It replaces the generated deck, its build script and the slide drafts.
