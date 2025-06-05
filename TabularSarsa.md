### `TabularSarsa`

Implements an **off-policy version of Expected SARSA** using experience from a fixed dataset rather than online interactions with an environment. This algorithm, inspired by the formulation in *Sutton & Barto (2018)*, estimates the state-action value function \( Q^\pi(s, a) \) by applying Expected SARSA updates in a **batch, offline** setting. Suitable for tabular domains with discrete state and action spaces.
