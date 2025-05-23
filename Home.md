## Welcome to the dice_rl_TU_Vienna wiki!

Here we provide documentation for our policy evaluation API.
Since we strongly focus on policy evaluation via _Distribution Correction Estimation (DICE)_, we advise you to check out related literature for the theoretical foundations of these methods (e.g. [Evaluating Reinforcement-Learning-based Sepsis Treatments via Tabular and Continuous Stationary Distribution Correction Estimation](https://youtu.be/xvFZjo5PgG0?si=0irJg4zp9anvM3Kc)).

Note that the policy value is defined as
$\rho^\pi \doteq (1 - \gamma) \mathbb E_\pi \left [ \sum_{t=0}^\infty r_t \gamma^t \right ]$
for $0 < \gamma < 1$ and
$\rho^\pi \doteq \lim_{H \to \infty} \mathbb E_\pi \left [ \frac{1}{H+1} \sum_{t=0}^H r_t \right ]$
for $\gamma = 1$.
Here $\gamma$ is the discount factor, $\pi$ is the evaluation policy, and $r_t$ is the reward at time $t$.
Note that DICE was developed for applications with an infinite episode horizon $H$, therefore you may want to work with _absorbing states_ or loop your environment upon termination.

Classes implementing policy evaluation include:
- `OnPE`: on-policy evaluation via Monte Carlo
- `IS`: off-policy evaluation via importance sampling
- `TabularVafe`: estimate the state-action value function $Q^\pi: S \times A \to R$ using the Bellman equations
- `TabularDice`: estimate the stationary distribution correction $w_{\pi / D}: S \times A \to R_{\geq 0}$ using modified Bellman equations
- `TabularDualDice`: like `TabularDice`, but solving for the stationary point of the primal DualDICE objective
- `TabularGradientDice`: like `TabularDualDice`, using the primal GradientDICE objective
- `NeuralDualDice`: estimate the stationary distribution correction $w_{\pi / D}: S \times A \to R_{\geq 0}$ using Stochastic Gradient Descent and Ascent on the dual DualDICE objective
- `NeuralGenDice`: just like `NeuralDualDice`, but using the dual GenDICE objective
- `NeuralGradientDice`: just like `NeuralGenDice`, but using the dual GradientDICE objective