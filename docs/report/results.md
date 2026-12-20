# Report: Results (Member B)

*Every number comes from `analysis/data/*.csv` or `results/*/eval_log.csv`. Figures:
`python -m analysis.plots --report`.*

---

## 4. Results

### 4.1 Convergence

SAC learns in three phases (Figure 2). Up to about 200k steps, the agent falls progressively later. Between 200k and 450k steps it learns to balance, and the return rises from 1000 to over 4000. Thereafter the episode length is close to its maximum, and the remaining gains come from slowly increasing velocity. The smoothed return passes 5000 at 440k, 410k and 660k steps for seeds 0, 1 and 2. All seeds reach a similar level, but the curves do not become perfectly flat: after 500k steps, 17 of the 150 evaluations remain below 4000, because one early fall in five episodes lowers the mean by about 1000.

![Figure 2. Evaluation during training (mean of 5 episodes, smoothed over 5 evaluations). Bands show ± 1 standard deviation over 3 seeds; PPO and the SB3 reference have one seed each.](../../analysis/figures/report/learning_curves.svg)

The SB3 reference stays close to our curves in all three panels, which supports the correctness of the implementation. PPO reaches a return of 3000 only after 1.94M steps, whereas SAC needs 250k to 340k, that is, six to eight times fewer samples. PPO moves forward early but does not learn to stay upright. Its steps are cheaper, so the gap is smaller in wall-clock time (Figure A1).

![Figure 3. Training signals of SAC (3 seeds, mean ± 1 standard deviation). Critic loss and temperature use logarithmic axes.](../../analysis/figures/report/diagnostics.svg)

Figure 3 shows the internal signals. The entropy reaches its target of −17 within 50k steps and remains there. The temperature required for this is not monotonic: it falls from 1 to 0.05, rises to 0.08 around 380k steps, when the agent learns to balance, and then returns to 0.05. The mean Q-value levels off near 410. An agent that never falls collects about 5.5 per step, a discounted value of about 550, so there is no sign of runaway overestimation.

### 4.2 Reward maximization

Table 5 reports the final policies on initial states that were never used during training or model selection. SAC earns 42 times the return of the random policy and 1.7 times that of PPO with half the samples. Its large standard deviation reflects two distinct outcomes rather than mediocre episodes: 50 of the 60 episodes last the full 15 s and average 5543, while the other 10 end in a fall (Figure A2).

**Table 5. Final performance on the original reward (mean ± standard deviation over episodes).**

| Method | Episodes | Return | Length | Falls | Velocity (m/s) | Distance (m) |
|--------|---------:|-------:|-------:|------:|---------------:|-------------:|
| Random policy | 100 | 121 ± 37 | 24 | 100% | 0.07 | 0.0 ± 0.1 |
| Zero-action policy | 100 | 208 ± 3 | 40 | 100% | 0.13 | 0.0 ± 0.0 |
| PPO (SB3, 2M steps) | 20 | 2905 ± 1198 | 530 | 100% | 0.49 | 4.1 ± 2.2 |
| SAC (SB3 reference) | 20 | 5020 ± 1183 | 910 | 20% | 0.53 | 7.3 ± 1.9 |
| **SAC (ours, 3 seeds)** | 60 | **5058 ± 1157** | 914 | 17% | 0.49 | 6.9 ± 2.3 |
| **SAC (ours), forward reward ×2** | 20 | **6226 ± 47** | 1000 | 0% | 1.08 | 16.2 ± 0.5 |

### 4.3 Comparison with the literature

Our results lie in the range of published results at one million steps (Table 6). The figures are not strictly comparable, because environment versions, numbers of seeds and evaluation protocols differ. Longer training clearly helps, with a return of about 8000 after 10M steps [4]. None of these sources reports velocity, although a return of 5000 alone can mean standing still.

**Table 6. Published returns on Humanoid. Values marked ≈ are read from a plot.**

| Source | Algorithm | Version | Steps | Return |
|--------|-----------|-------------|------:|-------:|
| **This work** (± over 3 seeds) | SAC | v4 | 1M | **5058 ± 587** |
| Haarnoja et al. [4] | SAC | v2 | 1M / 10M | ≈ 5000 / ≈ 8000 |
| CleanRL [9] | SAC | v4 | 1M | 4996 ± 686 |
| Tianshou [10] | SAC | v3 | 1M | 5489 ± 81 |
| RL Baselines3 Zoo [11] | SAC | v3 | 2M | 6232 ± 280 |
| CleanRL [9] / Tianshou [10] | TD3 | v4 / v3 | 1M | 5035 ± 22 / 5190 ± 179 |
| Haarnoja et al. [4] | TD3 | v2 | up to 4M | ≈ 0 |
| Tianshou [10] | DDPG | v3 | 1M | 177 ± 78 |
| **This work** (SB3, 1 seed) | PPO | v4 | 1M / 2M | **≈ 1000 / 2905 ± 1198** |
| Tianshou [10] | PPO | v3 | 1M | 787 ± 194 |

### 4.4 Hyperparameter sensitivity

Figure 4 compares seven variants with the default on the same three seeds. Temperature and learning rate matter most: a fixed $\alpha$ = 0.2 loses 76% of the default return and a learning rate of 10⁻³ loses 73%, on every seed. Learning $\alpha$ is better than fixing it even near its final value, since $\alpha$ = 0.05 is 46% worse; as Figure 3 shows, no single value suits all phases of training. Observation normalization reduces the return by 44%, possibly because its changing statistics shift the inputs of the critic. Batch size matters least: 512 is within seed noise, and 128 is 36% worse.

![Figure 4. Sensitivity to one hyperparameter at a time (3 seeds × 300k steps). Top: mean ± 1 standard deviation. Bottom: one dot per seed; the bar is the mean and * marks the default.](../../analysis/figures/report/sensitivity.svg)

With three seeds, and a default that itself varies from 2291 to 4053, only the large effects are conclusive. These runs measure early learning rather than final performance.

### 4.5 Reward shaping

Only 11% of the reward collected by the default agent comes from moving; the remainder is the bonus for not falling (Figure 5). The incentives explain this. A fall at mid-episode costs 2500, whereas walking 0.5 m/s faster for a whole episode earns only 625, so a careful shuffle is the rational choice.

![Figure 5. Effect of doubling the forward reward during training. Left: evaluation velocity. Right: composition of the return, measured with the original reward (control cost omitted).](../../analysis/figures/report/reward_shaping.svg)

One agent was therefore trained with the forward-reward weight doubled from 1.25 to 2.5 and evaluated on the original reward. It walks 2.2 times faster (1.08 m/s), covers 16.2 m instead of 6.9 m, and did not fall in 20 episodes. Its return of 6226 also exceeds that of every default seed on the very reward for which they were trained, which suggests that the default agents had settled in a local optimum. This result rests on a single seed.

### 4.6 Robustness

The final policies were tested without retraining while one property of the simulation was changed at a time, with 20 episodes per policy and condition and 4500 episodes in total (Figure 6; limits in Table A2).

![Figure 6. Mean return under conditions not seen in training. Dashed lines mark the training condition; SAC is the average of 3 seeds. Fall rates are given in Figure A3.](../../analysis/figures/report/robustness_return.svg)

**Noise is tolerated; lost strength is not.** SAC keeps its return within 10% of nominal under observation noise up to 20% and action noise up to 40%, but loses 79% of it when the motors are reduced to 70% strength and about half when the body is 30% heavier.

**The faster walker is also more robust** in most conditions: with motors at 80% strength it retains a return of 5599, against 2624 for the default agent. Strong observation noise is an exception.

**Seeds differ more in robustness than in return.** At 120% body mass, seeds 0, 1 and 2 score 3566, 5717 and 1526.

**PPO collapses when the body mass changes by 10%** (from 2905 to 270 at 90% mass). Observation normalization is one cause: body masses are constant during training, so their standard deviation is almost zero and any change becomes an extreme input. Hiding only this change from the policy raises the return from 270 to 889, which explains part of the collapse but not all of it.
