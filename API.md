# Algorithms

This page provides an overview of all policy evaluation algorithms implemented in the `dice_rl_TU_Vienna` repository. The algorithms are grouped by their representation type: **tabular** or **neural**. Each algorithm estimates either the value function or the stationary distribution correction under a target policy, using various objectives from the DICE family of methods or traditional approaches like Monte Carlo and SARSA.

Make sure to always:
- provide the [dataset and policies](Dataset%20and%20Policies) in their proper form,
- be aware of an algorithm's [hyperparameters](Hyperparameters) when using it.

Click on an algorithm name below to view more specific documentation, usage, and implementation notes.

## 🔢 Tabular Algorithms

These algorithms operate in environments with **discrete state and action spaces** using **lookup tables** in the form of **NumPy arrays** and Monte Carlo, stochastic optimization, or models.

- [`OnPE`](Algorithms%3A-1.1.-OnPE): On-policy evaluation using Monte Carlo returns.
- [`IS`](Algorithms%3A-1.2.-IS): Off-policy evaluation using importance sampling.
- [`TabularSarsa`](Algorithms%3A-1.3.-TabularSarsa): Off-policy Expected SARSA using a fixed dataset.
- [`TabularVafe`](Algorithms%3A-1.4.-TabularVafe): Estimates the state-action value function $Q^\pi(s, a)$ via Bellman evaluation.
- [`TabularDice`](Algorithms%3A-1.5.-TabularDice): Estimates the stationary distribution correction $w_{\pi/D}(s, a)$ via backward Bellman equations.
- [`TabularDualDice`](Algorithms%3A-1.6.-TabularDualDice): Optimizes the primal DualDICE objective to estimate $w_{\pi/D}$.
- [`TabularGradientDice`](Algorithms%3A-1.7.-TabularGradientDice): Optimizes the primal GradientDICE objective to estimate $w_{\pi/D}$.

## 🧠 Neural Algorithms

These algorithms operate in environments with **continuous state space** and **discrete action space** using **function approximators** in the form of **neural networks** and stochastic optimization.

- [`NeuralDualDice`](Algorithms%3A-2.1.-NeuralDualDice): Optimizes the dual DualDICE objective via SGDA and neural networks.
- [`NeuralGenDice`](Algorithms%3A-2.2.-NeuralGenDice): Optimizes the dual GenDICE objective via SGDA and neural networks.
- [`NeuralGradientDice`](Algorithms%3A-2.3.-NeuralGradientDice): Optimizes the dual GradientDICE objective via SGDA and neural networks.
