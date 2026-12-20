# Report: Insights, improvements and conclusion (Member B)

---

### 5.2 Insights

**Metrics must measure the goal.** Judged by return alone, Humanoid would have appeared solved. Velocity and distance revealed an agent that mostly stands, and one change to the reward did more for walking than any hyperparameter.

**Policies should be judged on fresh episodes.** The best checkpoint during training is not reliably better on new episodes: for PPO it scores 2201, against 2905 for the last policy (Table A1). Reporting the best training evaluation, 5615 on average, would have overstated our SAC result by about 11%.

**Equal returns can hide different policies.** The seeds look similar until the body becomes 20% heavier. A robustness test is an inexpensive way to choose between them.

### 5.3 Limitations and future work

PPO, the SB3 reference and the shaped agent have one training seed each, and the learned gait is still a hunched shuffle. The most promising next steps are, in order: repeating the shaping experiment with more seeds and weights; training for longer, since published curves improve up to 10M steps [4]; randomizing mass, friction and motor strength during training to address the weaknesses found in Section 4.6; and using more updates per sample with REDQ [12] or DroQ [13].

## 6. Conclusion

Soft Actor-Critic was implemented from scratch and trained a 17-joint humanoid to balance and move forward within one million steps on a laptop. Over three seeds it reaches a return of 5058, which is 42 times that of a random policy and on par with Stable-Baselines3 and published results, while needing six to eight times fewer samples than PPO. Temperature and learning rate are the most influential hyperparameters. The policies tolerate noise and moderate changes in physics, but not weak motors or strong pushes. The principal lesson concerns the objective: the standard reward pays mostly for not falling, and the agent learned exactly that. Doubling the forward reward produced an agent that walks twice as fast and scores higher even on the original reward. Deciding what to reward, and how to measure it, mattered as much as the choice of learning algorithm.
