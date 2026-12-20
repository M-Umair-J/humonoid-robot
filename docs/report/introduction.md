# Report: Introduction and environment (Member B)

---

## 1. Introduction

Teaching a simulated human body to walk is a classic benchmark for reinforcement learning (RL). There is no labelled data and no simple controller to imitate: the agent receives only a scalar reward and must discover coordinated torques for the whole body by trial and error. This report studies the problem in Humanoid-v4 from Gymnasium [1], which is simulated by the MuJoCo physics engine [2].

**Problem statement.** The objective is to find a policy $\pi(a \mid s)$ that maximizes the expected return of a 17-joint humanoid, so that it remains upright and moves forward for a full episode of 1000 steps (15 s), within a budget of about one million environment steps on a single laptop.

The contributions of this work are as follows:

1. an implementation of Soft Actor-Critic (SAC) [3, 4] in PyTorch that matches the return of the Stable-Baselines3 reference [8] and trains about nine times faster on the same machine;
2. a comparison with random and zero-action policies, PPO [6] and published results;
3. a hyperparameter sensitivity study with three seeds per setting, and a robustness study under eight kinds of unseen conditions;
4. evidence that a high return on this task does not imply walking, together with a simple change of reward that doubles the walking speed.

## 2. Environment and Algorithm Selection

### 2.1 The Humanoid-v4 environment

Table 1 summarizes the environment. Four properties make it difficult. First, its observation and action spaces are the largest of the standard MuJoCo locomotion tasks; Hopper, for comparison, has 11 observations and 3 actions. Second, the body is unstable: random actions keep it upright for only 24 steps on average, so early data contains almost no useful behavior. Third, foot contacts make the dynamics discontinuous. Fourth, the reward has a misleading optimum, since standing still for 1000 steps already earns about 5000. Velocity and distance are therefore reported next to the return throughout this report.

**Table 1. Specification of Humanoid-v4.**

| Property | Value |
|----------|-------|
| Observation | 376 real numbers: joint positions and velocities (45), body inertias and velocities (224), actuator forces (23), external contact forces (84) |
| Action | 17 continuous joint torques, each in [−0.4, 0.4] |
| Reward per step | 5 (healthy bonus) + 1.25 × forward velocity − 0.1 × ‖*a*‖² |
| Episode end | Terminated when the torso height leaves [1.0, 2.0] m (a fall); truncated after 1000 steps |

### 2.2 Choice of algorithm

Two difficulties dominate this task: samples are expensive and should be reused, and good behavior is hard to find, so exploration must persist. Table 2 compares the candidate algorithms against these requirements. SAC meets both best, by reusing every sample and rewarding exploration explicitly, and was selected as the main algorithm. PPO serves as the learned baseline.

**Table 2. Suitability of candidate algorithms for Humanoid-v4.**

| Algorithm | Assessment |
|-----------|------------------|
| DQN, Double DQN [7] | Require discrete actions; three levels per joint already give $3^{17}$ ≈ 1.3 × 10⁸ actions |
| REINFORCE | Supports continuous actions, but has high gradient variance and uses each sample once |
| PPO [6] | Stable and widely used, but on-policy: samples are discarded after each update |
| DDPG, TD3 [5] | Off-policy and continuous, but deterministic; DDPG fails on Humanoid [4], and reported TD3 results vary between implementations (Section 4.3) |
| SAC [3, 4] | Off-policy and continuous; explores through an entropy bonus, limits overestimation with twin critics, and tunes its own temperature |
