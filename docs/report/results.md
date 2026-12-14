# Report: Results (Member B)

*Every number comes from `analysis/data/*.csv` or `results/*/eval_log.csv`. Figures:
`python -m analysis.plots`.*

---

## 4. Results

### 4.1 Convergence

**SAC learns in three phases** (Figure 2). Up to about 200k steps it falls later and later. Between 200k
and 450k it learns to balance and the return jumps from 1000 to over 4000. After that the
episode length is near its maximum, and the remaining gains come from slowly
rising velocity. The first evaluation with no fall in any of its 5 episodes comes at 330k, 280k and
620k steps for seeds 0, 1 and 2. The smoothed return passes 5000 at 440k, 410k and 660k.

**Stability.** All seeds reach the same level, but at different times, which is why the band is wide between
250k and 650k. The curves do not become perfectly flat: after 500k steps, 17 of the 150 evaluations are still
below 4000, because one early fall in five episodes costs about 1000 points of the mean.

![Figure 2. Evaluation during training (mean of 5 episodes, smoothed over 5 evaluations). Band: ± 1 standard deviation over 3 seeds; PPO and the SB3 reference have one seed.](../../analysis/figures/learning_curves.png)

**Our SAC matches the reference.** The SB3 curve stays close to ours in all three panels, which is good evidence
that our implementation is correct.

**On-policy vs off-policy.** PPO reaches 3000 only after 1.94M steps, SAC after 250k–340k: **6–8× fewer
samples**. PPO moves forward early, at about 0.5 m/s, but does not learn to
stay up: it learns to fall forward before it learns to balance. PPO steps are cheaper (2M steps in 0.7 h),
so the gap is smaller in wall-clock time (Figure A1).

![Figure 3. Training signals of our SAC (3 seeds, mean ± 1 std).](../../analysis/figures/diagnostics.png)

**Inside the agent** (Figure 3). The entropy reaches its target of −17 within 50k steps and stays there. The
temperature that achieves this is *not* monotonic: α falls from 1 to 0.05, rises to 0.08 around 380k steps,
just when the agent learns to balance and Q-values grow fastest, then decreases again to 0.05. The critic loss peaks at
the same time and then declines. The mean Q-value levels off near 410. An agent that never falls collects about 5.5
per step, a discounted value of about 5.5 / (1 − 0.99) = 550, so we see no sign of the runaway
overestimation that twin critics are meant to prevent.

### 4.2 Reward maximization

We evaluated the **last** policy of every run for 20 episodes with deterministic actions, on initial states
never used during training or model selection.

| Method | Episodes | Return | Length | Falls | Velocity (m/s) | Distance (m) |
|--------|---------:|-------:|-------:|------:|---------------:|-------------:|
| Random policy | 100 | 121 ± 37 | 24 | 100% | 0.07 | 0.0 ± 0.1 |
| Zero-action policy | 100 | 208 ± 3 | 40 | 100% | 0.13 | 0.0 ± 0.0 |
| PPO (SB3, 2M steps) | 20 | 2905 ± 1198 | 530 | 100% | 0.49 | 4.1 ± 2.2 |
| SAC (SB3 reference) | 20 | 5020 ± 1183 | 910 | 20% | 0.53 | 7.3 ± 1.9 |
| **SAC (ours, 3 seeds)** | 60 | **5058 ± 1157** | 914 | 17% | 0.49 | 6.9 ± 2.3 |
| **SAC (ours), forward reward ×2** | 20 | **6226 ± 47** | 1000 | 0% | 1.08 | 16.2 ± 0.5 |

![Figure 4. Final performance on the original reward. Each dot is one evaluation episode.](../../analysis/figures/final_bars.png)

Our SAC earns **42× the return of the random policy** and 1.7× that of PPO with half the samples. The three
seeds score 5143, 5598 and 4433. The large standard deviation does not mean
mediocre episodes: Figure 4 shows two groups. 50 of 60 episodes last the full 15 s and average 5543;
the other 10 end in a fall. Doing nothing (208) beats acting randomly (121), because a limp body
takes longer to collapse.

### 4.3 Comparison with the literature

| Source | Algorithm | Environment | Steps | Return |
|--------|-----------|-------------|------:|-------:|
| **Ours** | SAC | v4 | 1M | **5058 ± 587** (over 3 seeds) |
| Haarnoja et al. [4], Fig. 1 | SAC, learned α | v2 | 1M / 10M | ≈ 5000 / ≈ 8000 |
| CleanRL [9] | SAC | v4 | 1M | 4996 ± 686 |
| Tianshou [10] | SAC | v3 | 1M | 5489 ± 81 |
| RL Baselines3 Zoo [11] | SAC | v3 | 2M | 6232 ± 280 |
| CleanRL [9] / Tianshou [10] | TD3 | v4 / v3 | 1M | 5035 ± 22 / 5190 ± 179 |
| Haarnoja et al. [4], Fig. 1 | TD3 | v2 | up to 4M | ≈ 0 (no learning) |
| Tianshou [10] | DDPG | v3 | 1M | 177 ± 78 |
| **Ours (SB3)** | PPO | v4 | 1M / 2M | **≈ 1000 / 2905 ± 1198** |
| Tianshou [10] | PPO | v3 | 1M | 787 ± 194 |

Our SAC result is in the range of published 1M-step results, and so is our PPO. The numbers are
not strictly comparable: environment versions, number of seeds and evaluation protocols differ, and values marked
≈ are read from a plot. Longer training clearly helps (≈ 8000 after 10M steps [4]). None of these sources reports
velocity, although 5000 alone can mean standing still.

### 4.4 Hyperparameter sensitivity

Figure 5 compares each variant with the default on the same three seeds.

- **Temperature α and learning rate matter most.** A fixed α = 0.2 loses 76% of the default's return and
  a learning rate of 1e-3 loses 73%, on every seed. With α = 0.2 the entropy bonus
  outweighs what precise balancing earns.
- **Learning α beats fixing it, even near the value it ends at.** Fixed α = 0.05 is 46% worse. Figure 3 suggests why: no
  single value fits all phases of training.
- **Batch size matters least.** 512 is within seed noise; 128 is worse on every seed (−36% on average).
- **Observation normalization hurts SAC** (−44%, every seed). Its statistics keep changing early in training, so
  the critic's inputs shift. Section 4.6 shows a second drawback.

![Figure 5. One hyperparameter changed at a time, 3 seeds × 300k steps. Top: mean ± 1 std. Bottom: one dot per seed, bar = mean, * = default.](../../analysis/figures/sensitivity.png)

With three seeds and a default that itself varies from 2291 to 4053, only the large effects are
conclusive. These runs measure early learning (300k steps), not final performance.

### 4.5 Reward shaping: high return is not walking

![Figure 6. Doubling the forward reward during training. Left: evaluation velocity. Right: composition of the return, measured with the original reward.](../../analysis/figures/reward_shaping.png)

Only **11% of our SAC's reward comes from moving**; the rest is the bonus for not falling (Figure 6). The incentives
explain this: a fall at mid-episode costs 2500, while walking 0.5 m/s faster for a whole episode earns only
625. Shuffling carefully is the rational choice.

We therefore trained one agent with the forward-reward weight doubled (1.25 → 2.5) and evaluated it on the **original**
reward. It walks **2.2× faster** (1.08 m/s), covers 16.2 m instead of 6.9 m, never fell in 20 episodes, and scores higher (6226)
than every default seed *on the reward the others were trained for*. So the default agents were stuck in a local
optimum. This is one seed, but its margin over the best default seed (5598) is several
times larger than the spread between its own episodes.

### 4.6 Robustness

We tested the final policies, without retraining, while changing one property of the simulation at a time: 20 episodes per
policy and condition, 4500 episodes in total. All policies see the same seeds, noise and pushes.

![Figure 7. Return under conditions not seen in training. Dashed line: training condition. SAC: average of 3 seeds. Fall rates are in Figure A2.](../../analysis/figures/robustness_return.png)

| | SAC tolerates (return within 10% of nominal) | SAC breaks down (return below half) |
|---|---|---|
| Physics | mass ×0.7–1.0, friction ×0.5–1.25, gravity ×0.8–1.1 | friction ×0.25 |
| Sensors and motors | observation noise up to 20%, action noise up to 40% | motor strength ×0.7 or less |
| Disturbances | pushes of 50 N, initial noise ×5 | pushes of 200 N, initial noise ×15 |

- **Noise is harmless, lost strength is not.** SAC was trained with a noisy policy, so it is used to
  imperfect actions. Weaker motors or a heavier body (×1.3 halves the return) remove the torque reserve needed to recover.
- **Easier physics helps slightly.** With gravity ×0.8, falls drop from 17% to 2%.
- **The faster walker is also the more robust one** in most conditions: with motors at 80% it keeps 5599, the
  default SAC 2624. The exceptions are strong observation noise, and unusual starting poses, where
  both do equally badly.
- **Robustness differs between seeds more than return does.** At mass ×1.2, seeds 0, 1 and 2 score 3566, 5717 and
  1526, although all look fine under nominal conditions.
- **PPO collapses when the body mass changes by only 10%** (2905 → 270), although 10% more gravity hardly
  affects it. One cause is its observation normalization. The observation contains the 13 body masses. They are
  constant in training, so their standard deviation is almost zero and any other mass becomes an
  extreme input. When we hid only this change from the policy, PPO's return rose from 270 to 889 (mass ×0.9) and from
  261 to 1274 (×1.1). This explains part of the collapse, not all of it.
