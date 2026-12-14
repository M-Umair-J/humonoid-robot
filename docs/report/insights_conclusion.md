# Report: Insights, improvements and conclusion (Member B)

---

### 5.2 Insights

1. **Choose metrics that measure the goal.** Return alone would have told us that Humanoid was solved at 400k steps.
   Velocity and distance showed an agent that mostly stands. One change to the reward did more for walking than any
   hyperparameter we tried.
2. **Evaluate on fresh episodes.** The "best" checkpoint, picked by 5 evaluation episodes during training, is not reliably
   better on new ones: for PPO it scores 2201 against 2905 for the last policy, and for SAC seed 1
   5217 against 5598. Reporting the best training evaluation (5615 on average) would have overstated our
   SAC by about 11%.
3. **Equal return can hide different policies.** Our seeds look similar until the body gets 20%
   heavier. A robustness test is a cheap way to choose between them.
4. **Preprocessing is part of the policy.** Normalization statistics carry assumptions about the training environment, and
   failed us exactly when those assumptions changed.

### 5.3 Limitations and improvements

PPO, the SB3 reference and the shaped agent have one training seed each. The gait is still a hunched shuffle, far from
human walking. With more time we would try, in this order:

- **Repeat the shaping run on more seeds and sweep the weight**, since it gave the largest gain.
- **Train longer.** Published SAC curves keep improving up to 10M steps [4]. Our implementation needs about 25 minutes per
  million steps when it runs alone.
- **Domain randomization.** Vary mass, friction, motor strength and pushes during training, aimed at the
  weaknesses found in Section 4.6.
- **More updates per sample** with ensembles or dropout critics (REDQ [12], DroQ [13]) for better
  sample efficiency, and a symmetry or posture reward for a natural gait.

## 6. Conclusion

We implemented Soft Actor-Critic from scratch and trained a 17-joint humanoid to balance and move forward within one million
steps on a laptop. Over three seeds it reaches a return of 5058, 42 times a random policy, on par with Stable-Baselines3
and published results, and it needs 6–8 times fewer samples than PPO. The learned temperature and the
learning rate are the settings that matter most. The trained policies tolerate noise and moderate changes in physics, but not weak
motors or strong pushes. The main lesson is about objectives: the standard reward pays
mostly for not falling, and the agent did exactly that. Doubling the forward reward gave an
agent that walks twice as fast, falls less and scores higher even on the original reward. Deciding *what* to
reward and *how* to measure it mattered as much as the learning algorithm.

## Member contributions

**Member A** implemented SAC (networks, replay buffer, update rules, training loop), ran all training experiments (main
runs, PPO and SB3 baselines, sweeps, ablation, reward shaping) and wrote Methodology and Challenges. **Member B**
implemented the wrappers, baselines, evaluation, robustness and plotting code, ran the baseline, final-evaluation and
robustness studies and the literature comparison, and wrote Introduction, Results, Insights and
Conclusion. Both members reviewed each other's work and prepared the presentation together.
