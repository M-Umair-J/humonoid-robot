# Report: Introduction and environment (Member B)

---

## 1. Introduction

Teaching a simulated human body to walk is a classic test for reinforcement learning (RL). There
is no labelled data and no simple controller to copy: the agent only receives a reward and has to
discover coordinated torques for the whole body by trial and error. We study this problem in
**Humanoid-v4** from Gymnasium [1], which runs on the MuJoCo physics engine [2].

**Problem statement.** Find a policy π(a | s) that maximizes the expected return of a 17-joint
humanoid, so that it stays upright and moves forward for a full episode (1000 steps, 15 s), using a
budget of about one million environment steps on a single laptop.

**Contributions.** (1) Our own PyTorch implementation of Soft Actor-Critic (SAC) [3, 4], which
matches the Stable-Baselines3 [8] reference in return and trains about 9× faster on our machine. (2) A
comparison with a random policy, a zero-action policy, PPO [6] and published results. (3) A
sensitivity study with three seeds per setting. (4) A robustness study under eight kinds of
unseen conditions. (5) Evidence that a high return on this task does *not* mean walking, and a
simple reward change that makes the agent walk twice as fast.

## 2. Environment and choice of algorithm

### 2.1 Humanoid-v4

| Property | Value |
|----------|-------|
| Observation | 376 real numbers: joint positions and velocities (45), inertia and velocity of each body (224), actuator forces (23), external contact forces (84) |
| Action | 17 joint torques, continuous, each in [−0.4, 0.4] |
| Reward per step | 5 (healthy) + 1.25 × forward velocity − 0.1 × Σa² |
| Episode end | *terminated* when the torso height leaves [1.0, 2.0] m (a fall); *truncated* after 1000 steps |

**Why it is a complex problem.**

- **Size.** It has the largest observation and action spaces of the standard MuJoCo locomotion
  tasks (Hopper: 11 observations and 3 actions; HalfCheetah: 17 and 6).
- **Instability.** The body falls unless it is actively balanced. Random actions last only 24
  steps (0.36 s) on average, and zero torques 40 steps, so early data contains almost no useful behavior.
- **Contacts.** Feet hitting and leaving the ground make the dynamics discontinuous.
- **A misleading optimum.** Standing still for 1000 steps already earns about 5000. An agent can
  look successful without walking, so we always report **velocity and distance next to the return**.

### 2.2 Why SAC

| Algorithm | Fit for Humanoid |
|-----------|------------------|
| DQN, Double DQN | Need discrete actions. Three levels per joint already give 3¹⁷ ≈ 129 million actions, and the max over them is needed at every update |
| REINFORCE | Handles continuous actions, but its gradient has high variance and every sample is used once |
| PPO [6] | Stable and popular, but on-policy: samples are discarded after each update. **Our learned baseline** |
| DDPG / TD3 [5] | Off-policy and continuous, but deterministic. DDPG fails on Humanoid [4]; TD3 results vary between implementations (Section 4.3) |
| **SAC [3, 4]** | Off-policy (reuses every sample), continuous, explores through an entropy bonus, twin critics against overestimation, tunes its own temperature. **Our choice** |

SAC addresses the two main difficulties directly: samples are expensive, so they should be
reused, and good behavior is hard to find, so exploration must last.
