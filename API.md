# Algorithms

This page provides an overview of all policy evaluation algorithms implemented in the `dice_rl_TU_Vienna` repository. The algorithms are grouped by their representation type: **tabular** or **neural**. Each algorithm estimates either the value function or the stationary distribution correction under a target policy, using various objectives from the DICE family of methods or traditional approaches like Monte Carlo and SARSA.

Click on an algorithm name to view detailed documentation, usage, and implementation notes.

---

## 🔢 Tabular Algorithms

These algorithms operate in environments with **discrete state and action spaces** and use exact tabular representations.

- [`OnPE`](Algorithms%3A-1.1.-OnPE): On-policy evaluation using Monte Carlo returns.
- [`IS`](Algorithms%3A-1.2.-IS): Off-policy evaluation using importance sampling.
- [`TabularSarsa`](Algorithms%3A-1.3.-TabularSarsa): Off-policy Expected SARSA using a fixed dataset.
- [`TabularVafe`](Algorithms%3A-1.4.-TabularVafe): Estimates $Q^\pi(s, a)$ via Bellman evaluation.
- [`TabularDice`](Algorithms%3A-1.5.-TabularDice): Estimates the correction ratio $w_{\pi/D}(s, a)$ via modified Bellman equations.
- [`TabularDualDice`](Algorithms%3A-1.6.-TabularDualDice): Uses the primal DualDICE objective to estimate $w_{\pi/D}$.
- [`TabularGradientDice`](Algorithms%3A-1.7.-TabularGradientDice): Optimizes the primal GradientDICE objective for $w_{\pi/D}$.


---

## 🧠 Neural Algorithms

These algorithms generalize DICE-based methods to **continuous or high-dimensional settings** using function approximation (e.g., MLPs) and stochastic optimization.

- [`NeuralDualDice`](Algorithms%3A-2.1.-NeuralDualDice): DualDICE objective with SGD on neural networks.
- [`NeuralGenDice`](Algorithms%3A-2.2.-NeuralGenDice): GenDICE objective using f-divergence-based dual optimization.
- [`NeuralGradientDice`](Algorithms%3A-2.3.-NeuralGradientDice): GradientDICE objective using score-function-based optimization.

---

## 📚 References

- [DualDICE: Behavior-Agnostic Estimation of Discounted Stationary Distribution Corrections (NeurIPS 2019)](https://proceedings.neurips.cc/paper/2019/hash/cf9a242b70f45317ffd281241fa66502-Abstract.html)
- [GradientDICE: Minimizing the Distribution Correction Estimation Bias (ICML 2020)](https://proceedings.mlr.press/v119/zhang20r.html)
- [GenDICE: Generalized Offline Estimation of Stationary Values (Google Research)](https://research.google/pubs/gendice-offline-generalized-stationary-distribution-correction-estimation/)
- [Sutton & Barto (2018) — *Reinforcement Learning: An Introduction* (2nd Edition)](http://incompleteideas.net/book/the-book-2nd.html)

---
