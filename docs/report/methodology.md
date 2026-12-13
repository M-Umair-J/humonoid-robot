# Report draft: Methodology (Member A)

*Target length: about 2 pages in the final PDF. Numbers come from `docs/PROGRESS.md`.
Figures to insert are marked **[FIGURE: …]** (Member B produces them).*

---

## 3. Methodology

### 3.1 Algorithm: Soft Actor-Critic

We solve Humanoid-v4 with Soft Actor-Critic (SAC) [Haarnoja et al., 2018], an off-policy
actor-critic method for continuous actions. SAC maximizes the expected return plus the entropy
of the policy:

$$J(\pi) = \sum_t \mathbb{E}_{(s_t,a_t)\sim\rho_\pi}\big[\, r(s_t,a_t) + \alpha\,\mathcal{H}(\pi(\cdot\mid s_t)) \,\big]$$

The temperature α sets how much the agent values randomness. A high α keeps the policy
exploring Humanoid's 17-dimensional action space; a low α lets it exploit what it has learned.

**Actor.** A squashed Gaussian policy. An MLP outputs a mean μ(s) and a log standard deviation
log σ(s) (clamped to [−20, 2]) for each joint. Actions are sampled with the reparameterization
trick, squashed by tanh and scaled to the torque limits:

$$u = \mu(s) + \sigma(s)\odot\varepsilon,\quad \varepsilon\sim\mathcal{N}(0,I),\qquad a = 0.4\tanh(u)$$

The log-probability is corrected for this change of variables. We use the numerically stable
form log(1 − tanh²u) = 2(log 2 − u − softplus(−2u)), which avoids −∞ when tanh saturates.

**Critics.** Two Q-networks Q₁, Q₂ with slowly updated target copies Q̄₁, Q̄₂. Targets use the
minimum of the two target networks (clipped double-Q), which counters the overestimation
bias that one learned Q-function produces (the same idea as Double DQN):

$$y = r + \gamma\,(1 - d)\Big(\min_{i=1,2}\bar Q_i(s',a') - \alpha\log\pi(a'\mid s')\Big),\quad a'\sim\pi(\cdot\mid s')$$

**Temperature.** α is learned by minimizing
$J(\alpha) = \mathbb{E}\big[-\alpha(\log\pi(a\mid s) + \bar{\mathcal H})\big]$ with target entropy
$\bar{\mathcal H} = -\dim(\mathcal A) = -17$. α rises when the policy becomes less random than
the target and falls otherwise.

**Why SAC for Humanoid** (summary of Section 2):
- DQN and Double DQN need discrete actions; discretizing 17 joints into even 3 levels gives
  3¹⁷ ≈ 1.3 × 10⁸ actions.
- On-policy methods (REINFORCE, PPO) throw away each batch after updating on it, which is costly
  when millions of samples are needed. SAC reuses every transition from a replay buffer.
- The entropy bonus gives structured exploration in a high-dimensional action space.
- Twin critics and automatic α remove two common failure sources. DDPG fails on Humanoid
  [4]; TD3 results vary between implementations (Section 4.3).

### 3.2 Pseudocode

```
Initialize actor π_φ, critics Q_θ1, Q_θ2, targets θ̄i ← θi, log α ← 0, replay buffer D
for t = 1 … T:
    if t ≤ 10,000:  a ~ Uniform([-0.4, 0.4]^17)          # warm-up
    else:           a ~ π_φ(·|s)
    s', r, terminated, truncated ← env.step(a)
    D ← D ∪ {(s, a, r, s', terminated)}
    s ← reset() if terminated or truncated else s'
    if t > 10,000:
        sample batch B = {(s, a, r, s', d)} of 256 from D
        a' ~ π_φ(·|s');  y ← r + γ(1 − d)(min_i Q_θ̄i(s', a') − α log π_φ(a'|s'))
        θi ← θi − λ ∇θi Σ_B (Q_θi(s, a) − y)²                       i = 1, 2
        ã ~ π_φ(·|s);  φ ← φ − λ ∇φ Σ_B (α log π_φ(ã|s) − min_i Q_θi(s, ã))
        log α ← log α − λ ∇ Σ_B −α (log π_φ(ã|s) − 17)
        θ̄i ← (1 − τ) θ̄i + τ θi
    every 10,000 steps: evaluate the deterministic policy a = 0.4 tanh(μ(s)) for 5 episodes
```

### 3.3 Handling the environment

- **Termination vs truncation.** Only a fall (`terminated`) sets d = 1. Reaching the
  1000-step limit (`truncated`) is not a real terminal state, so we still bootstrap from s'
  there. Treating the time limit as terminal would teach the critic that the episode's value
  drops to zero at t = 1000.
- **Observation normalization** (running mean and standard deviation, clipped to ±10) is
  implemented but **off** in our final configuration. An ablation over 3 seeds showed it hurts
  (Section 4.4).
- **Reward.** We train on the standard Humanoid-v4 reward (healthy 5 + 1.25 × forward velocity
  − control cost; unlike v2, v4 has no contact-cost term). As an extra experiment we doubled the forward-reward weight
  during training and **evaluated on the original reward** (Section 4.5).
- **Evaluation protocol.** Every 10k steps: 5 episodes with the deterministic policy, on fixed
  evaluation seeds kept separate from the training seeds. We report the mean of the last 5
  evaluations, because a single evaluation is noisy (one fall changes it by ~1000). Next to the
  return we report forward velocity and distance, because standing still already earns ~5000.

### 3.4 Implementation and training pipeline

Our SAC is written from scratch in PyTorch (`src/sac/`). Stable-Baselines3 is used only for
the PPO baseline and for a reference SAC run.

**[FIGURE: training pipeline diagram: env → replay buffer (GPU) → CUDA-graph update → actor →
env; side outputs: CSV logs, TensorBoard, checkpoints, evaluation every 10k steps]**

Two engineering choices made the experiment budget possible on a single laptop (RTX 4070
Laptop GPU with 8 GB, 15 GB RAM):

1. **Memory-efficient replay buffer on the GPU.** Consecutive transitions share observations,
   so each observation is stored once and each transition keeps an index to its next
   observation. Final observations of truncated episodes go in a small separate region. This
   halves memory (1.5 GB instead of 3 GB for 1M Humanoid transitions), lets three seeds train
   in parallel on one GPU, and removes the CPU→GPU copy of every batch.
2. **CUDA graphs.** With 256-unit networks one SAC update is several hundred tiny GPU kernels,
   and on Windows each kernel launch costs ~44 µs. The GPU was idle most of the time: 20 ms
   per update, 43 steps/s. We record a complete update (batch sampling, critic, actor and α
   steps, target update) and the action selection as CUDA graphs and replay each with a single
   launch. This needed capturable optimizers, a sampling range kept in device memory, and a
   hand-written Gaussian sampler (PyTorch's `Normal` forces a CPU sync). Result: **805
   steps/s, ~19× faster**, with identical learning curves (verified on Pendulum). For
   comparison, SB3's SAC averaged ~86 steps/s on the same machine (3.2 h for 1M steps).

Training is fully deterministic for a given seed. A rerun reproduces every evaluation return
exactly, which we checked over 30 evaluation points.

### 3.5 Hyperparameters

| Hyperparameter | Value |
|----------------|-------|
| Networks (actor, each critic) | 2 hidden layers × 256, ReLU |
| Optimizer | Adam, learning rate 3 × 10⁻⁴ (actor, critics, α) |
| Discount γ / target smoothing τ | 0.99 / 0.005 |
| Batch size / replay buffer | 256 / 10⁶ |
| Updates per environment step | 1 |
| Warm-up (uniform random actions) | 10,000 steps |
| Temperature | learned, initial α = 1, target entropy −17 |
| Training length | 10⁶ steps per seed, 3 seeds (0, 1, 2) |

These are the values of the original SAC paper. Our sensitivity study (Section 4.4) found no
variant that beats them.

### 3.6 Baselines and experiments

| Experiment | Runs |
|------------|------|
| Main result: our SAC | 3 seeds × 1M steps |
| PPO (SB3; 8 envs, 4096-sample rollouts, 10 epochs, GAE λ = 0.95, clip 0.2, VecNormalize) | 1 seed × 2M steps |
| SB3-SAC, identical hyperparameters (implementation check) | 1 seed × 1M steps |
| Random policy (Member B) | 100 episodes |
| Sensitivity: lr {1e-4, 1e-3}, fixed α {0.05, 0.2}, batch {128, 512}, observation normalization | 7 variants × 3 seeds × 300k steps |
| Reward shaping: forward-reward weight 2.5 | 1 seed × 1M steps |

**References:** Haarnoja et al., "Soft Actor-Critic Algorithms and Applications", 2018;
Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" (TD3), 2018;
Schulman et al., "Proximal Policy Optimization Algorithms", 2017; Raffin et al.,
"Stable-Baselines3", JMLR 2021; Towers et al., "Gymnasium", 2024; Todorov et al., "MuJoCo", 2012.
