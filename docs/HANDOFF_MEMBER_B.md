# Handoff: Member A → Member B

Everything Member B needs to start on evaluation, robustness tests, plots and the report.
- How the training code works and how to rerun anything: [`TRAINING.md`](TRAINING.md)
- What happened and why, with all numbers (material for Methodology and Challenges): [`PROGRESS.md`](PROGRESS.md)

## 1. Setup on a CPU-only machine

```powershell
git pull
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m tests.test_sac_components
.venv\Scripts\python.exe -m scripts.summarize_results
```
No GPU is needed for anything below. All policies load and run on the CPU.

## 2. Runs delivered (`results/`)

| Run folder | What it is | Steps | Use it for |
|------------|------------|------:|------------|
| `sac_default_seed0/1/2` | **Our SAC, main result**, 3 seeds | 1M | convergence plots (mean ± std over seeds), reward maximization, robustness, videos |
| `sac_fwd2x_seed0` | Our SAC, forward reward ×2 during training (evaluated on original reward) | 1M | reward-shaping discussion (walks ~2× faster) |
| `ppo_default_seed0` | PPO baseline (SB3) | 2M | on-policy vs off-policy comparison |
| `sb3sac_default_seed0` | SB3's SAC, same hyperparameters | 1M | check that our SAC matches a trusted implementation |
| `sac_<variant>_seed{0,1,12}` | 7 hyperparameter variants × 3 seeds | 300k | hyperparameter sensitivity |
| `sac_sweepbase_seed0/12` | default settings at 300k (seed 1's is `sac_default_seed1` cut at 300k) | 300k | the reference curve for the sweeps |
| `sac_pendulum_seed0` | sanity check on Pendulum-v1 | 20k | optional (shows the implementation is correct) |

Variants: `lr1e-4`, `lr1e-3`, `alpha0.05`, `alpha0.2`, `bs128`, `bs512`, `obsnorm`
(see `configs/sweeps/README.md`).

Every run folder has:
- `config.yaml`: the exact settings used
- `train_log.csv`: one row per training episode (columns as in the main README contract)
- `eval_log.csv`: 5 deterministic evaluation episodes every 10k steps (20k for PPO)
- `policies/`: small policy files you can load (see below)
- `stdout.log`: console output

Which policies are in `policies/`:
- **1M-step SAC runs:** every 100k steps (`step_100000.pt` … `step_1000000.pt`) plus `best.pt`.
  These are enough for the **progression video** (100k falls → 300k stands → 1M walks).
- **Sweeps:** the final policy (`step_300000.pt`) plus `best.pt`.
- **PPO:** 500k, 1M, 1.5M, final, plus `best.zip`, each with its `_vecnormalize.pkl`.
- **SB3-SAC:** 250k, 500k, 1M, plus `best.zip`.

Full training checkpoints (with critics and optimizer states) are not in git. They are on
Member A's machine if ever needed.

## 3. Key results so far

### Main comparison (final eval = mean of the last 5 evaluations)

| Run | Final eval | Best eval | Eval ep. length | Forward velocity (m/s) | Steps to reach 1000 / 3000 / 5000 | Train time |
|-----|------:|------:|------:|------:|------|------:|
| SAC seed 0 | 4806 ± 1173 | 5694 | 859 | 0.53 | 110k / 250k / 320k | 1.3 h |
| SAC seed 1 | 5455 ± 173 | 5662 | 1000 | 0.44 | 160k / 260k / 280k | 1.3 h |
| SAC seed 2 | 4372 ± 1173 | 5488 | 817 | 0.34 | 150k / 340k / 450k | 1.3 h |
| **SAC mean of 3 seeds** | **4878** | **5615** | 892 | 0.44 | — | — |
| SAC forward ×2 (seed 0) | 6023 ± 397 | 6265 | 971 | 1.06 | 180k / 270k / 350k | 1.0 h |
| PPO (2M steps) | 3076 ± 322 | 3473 | 558 | 0.51 | 920k / 1940k / never | 0.7 h |
| SB3-SAC (seed 0) | 5043 ± 439 | 5598 | 931 | 0.43 | 140k / 320k / 350k | 3.2 h |

**SB3-SAC check:** Stable-Baselines3's SAC with the same hyperparameters reaches 5043 (best
5598). That is inside our 3-seed range (4372–5455) and hits the milestones at similar step
counts, so our implementation learns as well as a trusted one. It was ~9× slower in wall-clock
time (~86 steps/s vs ~760 for ours with CUDA graphs). Exported policy check: return 5585,
1000 steps, 8.8 m.

Wall times: the 3 SAC seeds ran **in parallel on one GPU**, so each took about 3× longer than
it would alone (~25 min alone).

### Hyperparameter sensitivity (eval return at 260k–300k, 3 seeds)

| Variant | Mean ± std | vs default (paired by seed) | Worse on all 3 seeds |
|---------|-----------:|------:|:---:|
| **default** | **3177 ± 881** | — | |
| lr 1e-4 | 2118 ± 1007 | −1059 | |
| lr 1e-3 | 866 ± 223 | −2311 | yes |
| fixed α 0.05 | 1728 ± 185 | −1448 | yes |
| fixed α 0.2 | 773 ± 214 | −2404 | yes |
| batch 128 | 2027 ± 787 | −1150 | yes |
| batch 512 | 2671 ± 1700 | −506 | |
| obs. normalization | 1777 ± 546 | −1400 | yes |

Per-seed numbers and interpretation: `PROGRESS.md`, or run
`python -m scripts.summarize_results --sweeps`.

### Story for the report (short version)
1. **SAC learns Humanoid reliably:** all 3 seeds reach 5000+ by 280k–450k steps and ~5500–5700 best.
2. **SAC is 6–8× more sample-efficient than PPO** (3000 at ~250–340k vs ~1.94M steps).
3. **High return ≠ walking.** ~5000 of the return is the "stay alive" bonus; default SAC
   balances and shuffles forward at ~0.45 m/s. **Doubling the forward reward makes it walk at
   1.06 m/s** and score higher even on the original reward.
4. **Most sensitive hyperparameters: α and learning rate.** Automatic α tuning beats any fixed
   α; observation normalization did not help.
5. **Engineering:** CUDA graphs made our SAC ~19× faster on the laptop (~9× faster than SB3's
   SAC), and a shared-observation replay buffer halved memory. That is what made 3 seeds +
   22 sweep runs possible in the time available.

## 4. Loading and running a policy

```python
from src.policies import load_any_policy
from src.utils import make_env

policy = load_any_policy("results/sac_default_seed0/policies/best.pt")    # our SAC
# policy = load_any_policy("results/ppo_default_seed0/policies/best.zip") # PPO (normalization loaded automatically)

env = make_env("Humanoid-v4", seed=123)            # add render_mode="rgb_array" for videos
obs, _ = env.reset(seed=123)
done, total = False, 0.0
while not done:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    total += reward
    done = terminated or truncated
print(total, info["x_position"])
```
`policy(obs)` takes the **raw** observation and returns the deterministic action (the mean of
the policy). Example results with this code: `sac_default_seed1/policies/step_1000000.pt`
→ return 5671, full 1000 steps, 9.2 m. `sac_fwd2x_seed0/policies/best.pt` → 6292, 17.0 m.

**Watching it / videos:** `scripts/watch_policy.py` opens the MuJoCo 3D viewer, or writes an
MP4 with `--video` (480×480, real-time 67 fps; pass `random` instead of a file for random
actions). Good material for the slides is the learning progression from one run, e.g.
`random` → `sac_default_seed1/policies/step_100000.pt` → `step_300000.pt` → `step_1000000.pt`,
plus `sac_fwd2x_seed0/policies/best.pt` as the fastest walker.

```powershell
.venv\Scripts\python.exe -m scripts.watch_policy results/sac_fwd2x_seed0/policies/best.pt
.venv\Scripts\python.exe -m scripts.watch_policy results/sac_default_seed1/policies/step_100000.pt --episodes 1 --video videos/sac_100k.mp4
```

**Robustness tests:** change the physics through `env.unwrapped.model` after `make_env`, e.g.
`env.unwrapped.model.body_mass[:] *= 1.2`, `env.unwrapped.model.geom_friction[:, 0] *= 0.5`,
`env.unwrapped.model.opt.gravity[2] *= 1.1`; push the torso with
`env.unwrapped.data.xfrc_applied[1, :3] = [force_x, 0, 0]` for a few steps.

## 5. Notes for analysis

- **Always report forward velocity / distance next to the return**, because of point 3 above.
- Loss columns in `train_log.csv` are the latest update's values at the end of each episode.
  For PPO: `critic_loss` = value loss, `actor_loss` = policy-gradient loss, `entropy` = policy
  entropy; `alpha` and `q_mean` are empty. SB3-SAC has no `entropy` or `q_mean`.
- In `sac_fwd2x_seed0/train_log.csv`, `return` is the **shaped** training reward. Use its
  `eval_log.csv` (original reward) when comparing it with other runs.
- Evaluations use 5 episodes with fixed seeds. Their mean is noisy (one fall changes it by
  ~1000), so smooth curves or average several evaluations, as we did.
- The first 10k steps of every SAC run are random actions (warm-up). Those episodes average
  ~100–120 return and ~22 steps, which is a useful check for your random-policy baseline.
- Training is deterministic per seed. Rerunning a config reproduces the exact same numbers.
