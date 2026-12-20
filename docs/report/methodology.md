# Report: Methodology (Member A)

*Numbers come from `docs/PROGRESS.md`. Figures: `python -m analysis.plots --report`.*

---

## 3. Methodology

### 3.1 Soft Actor-Critic

SAC [3, 4] is an off-policy actor-critic method that maximizes the expected return together with the entropy of the policy:

$$J(\pi) = \sum_t \mathbb{E}_{(s_t,a_t)\sim\rho_\pi}\big[\, r(s_t,a_t) + \alpha\,\mathcal{H}(\pi(\cdot\mid s_t)) \,\big]$$

The temperature $\alpha$ sets the value of randomness. A high $\alpha$ sustains exploration of the 17-dimensional action space, whereas a low $\alpha$ favors exploitation of what has been learned.

**Actor.** The policy is a squashed Gaussian. A multilayer perceptron outputs a mean $\mu(s)$ and a log standard deviation $\log\sigma(s)$, clamped to [−20, 2], for each joint. Actions are sampled with the reparameterization trick, squashed, and scaled to the torque limits:

$$u = \mu(s) + \sigma(s)\odot\varepsilon,\quad \varepsilon\sim\mathcal{N}(0,I),\qquad a = 0.4\tanh(u)$$

The log-probability is corrected for this change of variables in the numerically stable form $\log(1-\tanh^2 u) = 2(\log 2 - u - \mathrm{softplus}(-2u))$, which remains finite when the actions saturate.

**Critics.** Two networks $Q_1, Q_2$ are trained with slowly updated target copies $\bar Q_1, \bar Q_2$. The regression target uses the smaller of the two target values, which counteracts the overestimation bias of a single learned Q-function:

$$y = r + \gamma\,(1 - d)\Big(\min_{i=1,2}\bar Q_i(s',a') - \alpha\log\pi(a'\mid s')\Big),\quad a'\sim\pi(\cdot\mid s')$$

**Temperature.** The temperature is learned by minimizing the following loss with target entropy $\bar{\mathcal{H}} = -\dim(\mathcal{A}) = -17$, so that $\alpha$ rises when the policy becomes less random than the target and falls otherwise:

$$J(\alpha) = \mathbb{E}\big[-\alpha\,(\log\pi(a\mid s) + \bar{\mathcal{H}})\big]$$

```algorithm Soft Actor-Critic as implemented in this work
Initialize actor $\pi_\phi$, critics $Q_{\theta_1}, Q_{\theta_2}$, targets $\bar\theta_i \leftarrow \theta_i$, $\log\alpha \leftarrow 0$, replay buffer $\mathcal{D}$
**for** $t = 1, \dots, T$ **do**
    $a \sim \mathrm{Uniform}([-0.4, 0.4]^{17})$ **if** $t \le 10\,000$ **else** $a \sim \pi_\phi(\cdot\mid s)$
    Execute $a$; store $(s, a, r, s', d)$ in $\mathcal{D}$, where $d = 1$ only after a fall; reset if the episode ended
    **if** $t > 10\,000$ **then**
        Sample a batch $B$ of 256 transitions from $\mathcal{D}$ and compute the targets $y$ with Eq. (3)
        $\theta_i \leftarrow \theta_i - \lambda\nabla_{\theta_i} \mathbb{E}_B\,(Q_{\theta_i}(s,a) - y)^2$ for $i = 1, 2$
        $\phi \leftarrow \phi - \lambda\nabla_\phi \mathbb{E}_B\,[\alpha\log\pi_\phi(\tilde a\mid s) - \min_i Q_{\theta_i}(s,\tilde a)]$, with $\tilde a \sim \pi_\phi(\cdot\mid s)$
        $\log\alpha \leftarrow \log\alpha - \lambda\nabla J(\alpha)$ with Eq. (4)
        $\bar\theta_i \leftarrow (1-\tau)\,\bar\theta_i + \tau\,\theta_i$ for $i = 1, 2$
```

### 3.2 Environment handling and evaluation protocol

**Termination and truncation.** Only a fall sets $d = 1$. The 1000-step limit is not a true terminal state, so the target still bootstraps from $s'$ there; otherwise the critic would learn that the value drops to zero at the end of an episode.

**Evaluation.** Every 10,000 steps, the deterministic policy $a = 0.4\tanh(\mu(s))$ is evaluated for 5 episodes on fixed seeds that are separate from the training seeds. Final results use the last policy of each run and 20 new episodes. All agents are evaluated on the original reward, including the one trained with a modified reward (Section 4.5).

### 3.3 Implementation and training pipeline

SAC is written from scratch in PyTorch; Stable-Baselines3 (SB3) is used only for PPO and for a reference SAC run. Figure 1 shows the pipeline. Two engineering decisions made the experiments feasible on one laptop (RTX 4070 Laptop GPU with 8 GB, 15 GB of RAM).

![Figure 1. Training pipeline. Each transition holds (s, a, r, s′, d), where d = 1 only when the robot falls, not at the 1000-step time limit.](../../analysis/figures/report/pipeline.svg)

**Replay buffer on the GPU.** Consecutive transitions share observations, so each observation is stored once and referenced by index. This halves the memory for one million transitions from 3 GB to 1.5 GB, allows three seeds to train in parallel, and removes the transfer of every batch from CPU to GPU.

**CUDA graphs.** One SAC update consists of several hundred small GPU kernels, each costing about 44 µs to launch under Windows, which limited the first version to 43 steps/s. Recording the complete update and the action selection as CUDA graphs replaces these launches with a single one. Throughput rose to 805 steps/s, a factor of about 19, with identical learning curves in a verification on Pendulum. The SB3 implementation averaged 86 steps/s on the same machine. Training is deterministic for a given seed.

### 3.4 Hyperparameters and experiments

Table 3 lists the hyperparameters, which follow the original SAC paper, and Table 4 the experiments.

**Table 3. Hyperparameters of the main SAC configuration.**

| Hyperparameter | Value | Hyperparameter | Value |
|----------------|-------|----------------|-------|
| Hidden layers (all networks) | 2 × 256, ReLU | Batch size | 256 |
| Optimizer | Adam | Replay buffer capacity | 10⁶ |
| Learning rate (all) | 3 × 10⁻⁴ | Updates per step | 1 |
| Discount $\gamma$ | 0.99 | Random warm-up steps | 10,000 |
| Target smoothing $\tau$ | 0.005 | Temperature $\alpha$ | learned, initially 1 |

**Table 4. Overview of the experiments.**

| Experiment | Runs |
|------------|------|
| Main result: SAC (ours) | 3 seeds × 1M steps |
| PPO (SB3): 8 environments, 4096-sample rollouts, 10 epochs, observation normalization | 1 seed × 2M steps |
| SAC (SB3) with identical hyperparameters, as an implementation check | 1 seed × 1M steps |
| Random and zero-action policies | 100 episodes each |
| Sensitivity (7 variants): learning rate, temperature, batch size, observation normalization | 7 × 3 seeds × 300k steps |
| Reward shaping: forward-reward weight 2.5 instead of 1.25 | 1 seed × 1M steps |
