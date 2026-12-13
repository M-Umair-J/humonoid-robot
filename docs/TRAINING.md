# Training Guide (Member A)

How the training code is organized, how to run every experiment, and the exact settings used.
The day-by-day record of what happened is in [`PROGRESS.md`](PROGRESS.md).

## 1. Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
CPU-only machines (Member B): skip the first `pip install torch ...` line; `requirements.txt`
installs the normal PyTorch from PyPI, which is enough for evaluation and plotting.

Check that everything works:
```powershell
.venv\Scripts\python.exe -m tests.test_sac_components
```

## 2. Code layout

```
src/
├── utils.py            config loading (YAML + base inheritance + overrides), seeding, env creation, CSV logger
├── sac/
│   ├── networks.py     Actor (squashed Gaussian) and TwinQ critics
│   ├── replay_buffer.py memory-efficient GPU replay buffer
│   ├── normalizer.py   running mean/std observation normalization
│   └── agent.py        SAC update, temperature tuning, checkpoints, load_policy()
├── train_sac.py        training loop for our SAC
├── sb3_common.py       callback that makes SB3 runs log in our format
├── train_sb3.py        PPO and SB3-SAC comparison runs
└── policies.py         load_any_policy(): one loader for .pt (ours) and .zip (SB3)
configs/                one YAML per experiment (sweeps inherit the default and change one value)
scripts/                PowerShell launchers (main runs, sweeps), speed benchmark, results summary
tests/                  unit tests for the SAC components
results/<run_name>/     everything a run produces (see section 5)
```

## 3. Running experiments

All commands are run from the project root.

| Experiment | Command |
|------------|---------|
| Sanity check (Pendulum, ~2 min) | `.venv\Scripts\python.exe -m src.train_sac --config configs/sac_pendulum.yaml` |
| One Humanoid SAC run | `.venv\Scripts\python.exe -m src.train_sac --config configs/sac_default.yaml --set seed=0` |
| Main runs, 3 seeds in parallel | `.\scripts\run_main.ps1` |
| Hyperparameter sweeps, seed 0 | `.\scripts\run_sweeps.ps1 -Parallel 4` |
| Sweeps, more seeds | `.\scripts\run_sweeps.ps1 -Seeds "1,12" -Parallel 2` |
| Reward-shaping run (forward reward ×2) | `.venv\Scripts\python.exe -m src.train_sac --config configs/sac_fwd2x.yaml` |
| PPO baseline | `.venv\Scripts\python.exe -m src.train_sb3 --config configs/ppo_default.yaml` |
| SB3-SAC reference | `.venv\Scripts\python.exe -m src.train_sb3 --config configs/sb3sac_default.yaml` |
| Resume a crashed run | add `--resume results/<run>/checkpoints/last.pt` to the same command |
| Live curves | `.venv\Scripts\tensorboard.exe --logdir results` |
| Results table (all runs) | `.venv\Scripts\python.exe -m scripts.summarize_results` |
| Watch a policy walk (live window or MP4) | `.venv\Scripts\python.exe -m scripts.watch_policy <policy file> [--video out.mp4]` |
| Speed benchmark | `.venv\Scripts\python.exe -m scripts.benchmark_speed --device cuda --graphs` |

**Memory budget on our laptop (15 GB RAM, 8 GB GPU):** each SAC process uses ~1.45 GB RAM
(CUDA libraries) plus its replay buffer on the GPU (1.5 GB for 1M, 0.45 GB for 300k). SB3-SAC
keeps its buffer in RAM (~3 GB more at 1M). We ran at most 4 training processes at a time.

Any config value can be overridden from the command line, for example
`--set total_timesteps=500000 actor_lr=1e-3`.

**Resuming:** the replay buffer (1.5 GB) is not saved in checkpoints. A resumed run reloads the
networks, optimizers and α, then collects `learning_starts` steps with the loaded policy
before updating again.

## 4. Hyperparameters

### Our SAC (`configs/sac_default.yaml`)

| Hyperparameter | Value | Note |
|----------------|-------|------|
| Total steps | 1,000,000 | per seed, 3 seeds |
| Warm-up (random actions) | 10,000 steps | |
| Replay buffer | 1,000,000 | whole run fits |
| Batch size | 256 | |
| Updates per env step | 1 | |
| Discount γ | 0.99 | |
| Target smoothing τ | 0.005 | |
| Learning rates (actor, critic, α) | 3e-4 | Adam |
| Temperature α | learned, init 1.0 | target entropy −17 |
| Networks | 2 × 256 ReLU (actor and each critic) | |
| Observation normalization | off (ablation: on) | |
| Evaluation | 5 deterministic episodes every 10k steps | fixed evaluation seeds |
| CUDA graphs | on | same maths, ~19× faster on this laptop (see PROGRESS.md) |

### Reward shaping (`configs/sac_fwd2x.yaml`)
Same as default, but trains with `env_kwargs: {forward_reward_weight: 2.5}` (default 1.25) and
evaluates with `eval_env_kwargs: {}` (original reward). Its `train_log.csv` return is the
*shaped* reward; compare it with other runs through `eval_log.csv`, velocity and distance.

### Sweeps (300k steps, seed 0): see [`configs/sweeps/README.md`](../configs/sweeps/README.md)

### PPO (`configs/ppo_default.yaml`)
8 envs stepped in one process (`vec_env: dummy`, saves ~2 GB RAM) × 512 steps (4096 samples per update), 10 epochs, minibatch 256, lr 3e-4
decaying linearly, γ 0.99, GAE λ 0.95, clip 0.2, 2 × 256 ReLU networks, initial log std −1,
observation and reward normalization (VecNormalize), 2M steps.

### SB3-SAC (`configs/sb3sac_default.yaml`)
Same values as our SAC.

## 5. Outputs (interface contract with Member B)

`results/<run_name>/`, run name `<algo>_<variant>_seed<k>`:

| File | Content |
|------|---------|
| `config.yaml` | exact config used |
| `train_log.csv` | one row per training episode: `global_step, episode, return, length, x_velocity_mean, x_distance, critic_loss, actor_loss, alpha, entropy, q_mean, wall_time` |
| `eval_log.csv` | `global_step, eval_return_mean, eval_return_std, eval_length_mean, eval_x_velocity_mean` |
| `checkpoints/step_N.pt` / `.zip` | saved policy every 50k (SAC) or 100k (PPO) steps |
| `checkpoints/best.pt` / `.zip` | highest evaluation return |
| `stdout.log` | console output (when started from the scripts) |

Loss values in `train_log.csv` are the latest update's values at the end of that episode.
Columns an algorithm does not have are left empty (NaN), for example `q_mean` for PPO.

Load any checkpoint for evaluation:
```python
from src.policies import load_any_policy
policy = load_any_policy("results/sac_default_seed0/checkpoints/best.pt")
action = policy(obs)
```
