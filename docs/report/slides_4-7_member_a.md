# Slides 4–7: content draft (Member A presents, ~5 min)

*Member B owns the slide template and design. This file gives the content and speaker notes
for Member A's four slides, so they can be dropped into the deck.*

---

## Slide 4: Why SAC?

**Title:** Why Soft Actor-Critic?

| Humanoid challenge | SAC feature |
|--------------------|-------------|
| 17 continuous joint torques | Gaussian policy outputs torques directly |
| Millions of samples needed | Off-policy: replay buffer reuses every transition |
| Falls in ~20 steps when acting randomly | Entropy bonus gives structured exploration |
| Value overestimation | Twin critics (clipped double-Q) |
| Hyperparameter sensitivity | Temperature α tuned automatically |

Small text: *DQN/DDQN need discrete actions: 3 levels per joint = 3¹⁷ ≈ 129 million actions.*

**Speaker notes (~70 s):** We went through every algorithm family in the brief. Value-based
methods are out because the action space is continuous. Discretizing even coarsely explodes
combinatorially. REINFORCE and PPO are on-policy, so every batch is used once and thrown away.
SAC is off-policy, explores through its entropy bonus, and has two built-in safeguards: twin
critics against overestimation, and automatic temperature tuning so α doesn't need hand-tuning.

---

## Slide 5: How SAC works

**Title:** SAC in one picture

**[FIGURE: diagram — State s → Actor (256-256) → μ, σ → a = 0.4·tanh(μ + σε) → Environment;
transitions → Replay buffer → batch → Twin critics Q1, Q2 (256-256) + target critics;
α updated toward entropy −17]**

Three losses, one update per environment step:
- **Critic:** y = r + γ(1−d)(min Q̄(s′,a′) − α log π(a′|s′))
- **Actor:** maximize min Q(s, a) − α log π(a|s)
- **Temperature:** push the policy entropy toward −17

**Speaker notes (~75 s):** The actor outputs a Gaussian per joint. We sample, squash with tanh,
and scale to the ±0.4 torque limits. The critic target uses the smaller of the two target
networks. Note "(1 − d)": d is 1 only when the robot falls. Hitting the 1000-step time limit is
not a real end, so we keep bootstrapping there. The actor maximizes Q plus entropy, and α adapts
on its own.

---

## Slide 6: Implementation

**Title:** Our implementation (PyTorch, from scratch)

- Own SAC: ~800 lines incl. documentation, unit-tested (replay buffer, log-probability, normalizer)
- Verified on Pendulum first: solved in 8k steps (−97)
- **Problem:** 43 steps/s → 7 h per run. GPU idle: 44 µs per kernel launch × hundreds of
  kernels per update
- **Fix 1, CUDA graphs:** the whole update replayed as one launch → **805 steps/s (19×)**,
  identical learning (SB3's SAC: ~86 steps/s)
- **Fix 2, memory-efficient replay buffer:** each observation stored once → 1.5 GB instead of
  3 GB → 3 seeds in parallel on one 8 GB GPU
- Fully reproducible: same seed → identical results

**Speaker notes (~80 s):** The algorithm was correct on day one, but too slow. The networks are
small, so the GPU finished each operation instantly and then waited for the CPU to launch the
next one. CUDA graphs record the whole update once and replay it in one go. This took a
1M-step run from seven hours to about 25 minutes. That speed-up made the rest of the project
possible: three seeds, 22 sweep runs and the extra experiments.

---

## Slide 7: Training process

**Title:** What we trained

| Experiment | Runs | Steps |
|------------|------|------:|
| Our SAC (main) | 3 seeds | 1M each |
| PPO baseline | 1 | 2M |
| SB3-SAC (implementation check) | 1 | 1M |
| Hyperparameter sweeps: lr, α, batch size, obs. normalization | 7 variants × 3 seeds | 300k each |
| Reward shaping (forward reward ×2) | 1 | 1M |

≈ 14 million environment steps in total, on one laptop GPU.

**[FIGURE: small learning-curve thumbnail, SAC mean ± std over 3 seeds]**

Hand over to results: *"All three seeds pass 5000 by 450k steps. Here is what that looks like…"*

**Speaker notes (~60 s):** Briefly: what we ran and why. The 3 seeds measure reliability, PPO
tests on-policy vs off-policy, SB3-SAC checks our implementation, and the sweeps are the
sensitivity study. The reward-shaping run came from noticing that high return didn't mean fast
walking, which [Member B] will show next.
