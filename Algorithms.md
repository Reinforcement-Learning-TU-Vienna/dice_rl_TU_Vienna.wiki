# Algorithms

This page provides an overview of all policy evaluation algorithms implemented in the `dice_rl_TU_Vienna` repository. The algorithms are grouped by their representation type: **tabular** or **neural**. Each algorithm estimates either the value function or the stationary distribution correction under a target policy, using various objectives from the DICE family of methods or traditional approaches like Monte Carlo and SARSA.

Make sure to always:
- provide the [dataset and policies](Dataset%20and%20Policies) in their proper form,
- be aware of an algorithm's [hyperparameters](Hyperparameters) when using it.

Click on an algorithm name below to view more specific documentation, usage, and implementation notes.

## 🔢 Tabular Algorithms

These algorithms operate in environments with **discrete state and action spaces** using **lookup tables** in the form of **NumPy arrays** and Monte Carlo, stochastic optimization, or models.

- [`OnPE`](API%201.1.1.%20OnPE): On-policy evaluation using Monte Carlo returns.
- [`IS`](API%201.1.2.%20IS): Off-policy evaluation using importance sampling.
- [`TabularSarsa`](API%201.2.%20TabularSarsa): Off-policy Expected SARSA using a fixed dataset.
- [`TabularVafe`](API%201.3.1.1.%20TabularVafe): Estimates the state-action value function vector $\vec Q^\pi$ with an approximate linear equation system of the forward Bellman equations.
- [`TabularDice`](API%201.3.1.2.%20TabularDice): Estimates the stationary distribution correction vector $\vec w_{\pi / D}$ with an approximate linear equation system of the backward Bellman equations.
- [`TabularDualDice`](API%201.3.2.1.%20TabularDualDice): Solve for the stationary point of the primal objective of DualDICE.
- [`TabularGradientDice`](API%201.3.2.2.%20TabularGradientDice): Solve for the stationary point of the primal objective of GradientDICE.

## 🧠 Neural Algorithms

These algorithms operate in environments with **continuous state space** and **discrete action space** using **function approximators** in the form of **neural networks** and stochastic optimization.

- [`NeuralDualDice`](API%202.1.1.%20NeuralDualDice): Performs SGDA on the dual objective of DualDICE.
- [`NeuralGenDice`](API%202.1.2.%20NeuralGenDice): Performs SGDA on the dual objective of GenDICE.
- [`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice): Performs SGDA on the dual objective of GradientDICE.
