# Dataset and Policies

This project expects the dataset to be provided as a **Pandas DataFrame** with the following structure. Each row represents a transition in an episode. Depending on the algorithm you use, different columns will be required. Please refer to the [Algorithms](Algorithms) page for detailed requirements.

## ⌛️ Episode and Time Step

- `id` (*int*): Episode identifier.
- `t` (*int*): Time step index $t$.

## ⚙️ Experience

- `obs_init` (*int* or *NDArray[float]*): Initial observation (state) $s_0$.
- `obs` (*int* or *NDArray[float]*): Current observation (state) $s$.
- `act` (*int*): Action $a$.
- `rew` (*float*): Reward $R(s, a, s')$.
- `obs_next` (*int* or *NDArray[float]*): Next observation (state) $s'$.

## 📊 Policy Probabilities

Rather than providing policies as models (e.g., `tensorflow` or `torch` objects), you must provide **action probability distributions** directly in the dataset. Each of the `probs_*` entries should be an array containing the probability for each action in the discrete action space. Ensure consistency across episodes and transitions, and double-check that all required probabilities are properly normalized, i.e., they sum to one.

### Target Policy

- `probs_init_evaluation` or `probs_init` (*NDArray[float]*): Action probabilities under the target policy at the initial state $\pi(\cdot \mid s_0)$.
- `probs_evaluation` or `probs` (*NDArray[float]*): Action probabilities under the target policy at the current state $\pi(\cdot \mid s)$.
- `probs_next_evaluation` or `probs_next` (*NDArray[float]*): Action probabilities under the target policy at the next state $\pi(\cdot \mid s')$.

### Behavior Policy

- `probs_init_behavior` (*NDArray[float]*): Action probabilities under the behavior policy at the initial state $\pi^D(\cdot \mid s_0)$.
- `probs_behavior` (*NDArray[float]*): Action probabilities under the behavior policy at the current state $\pi^D(\cdot \mid s)$.
- `probs_next_behavior` (*NDArray[float]*): Action probabilities under the behavior policy at the next state $\pi^D(\cdot \mid s')$.
