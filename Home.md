# Home

Welcome to the dice_rl_TU_Vienna wiki! 🥳

Here we provide documentation for our policy evaluation API.
Since we strongly focus on policy evaluation via _Distribution Correction Estimation (DICE)_, we advise you to check out related literature for the theoretical foundations of these methods (e.g. [Evaluating Reinforcement-Learning-based Sepsis Treatments via Tabular and Continuous Stationary Distribution Correction Estimation](https://youtu.be/xvFZjo5PgG0?si=0irJg4zp9anvM3Kc)).

**A technical remark:**
Note that the policy value is defined as
$\rho^\pi \doteq (1 - \gamma) \mathbb E_\pi \left [ \sum_{t=0}^\infty r_t \gamma^t \right ]$
for $0 < \gamma < 1$ and
$\rho^\pi \doteq \lim_{H \to \infty} \mathbb E_\pi \left [ \frac{1}{H+1} \sum_{t=0}^H r_t \right ]$
for $\gamma = 1$.
Here $\gamma$ is the discount factor, $\pi$ is the evaluation policy, and $r_t$ is the reward at time $t$.
Note that DICE was developed for applications with an infinite episode horizon $H$, therefore you may want to work with _absorbing states_ or loop your environment upon termination.