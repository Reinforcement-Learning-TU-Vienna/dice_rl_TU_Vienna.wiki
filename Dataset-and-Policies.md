# Dataset and Policies

This project expects the dataset to be provided as a **Pandas DataFrame** with the following structure. Each row represents a transition in an episode.

## Experience

* `obs_init` *(scalar or np.array)*: Initial observation of the episode.
* `obs` *(scalar or np.array)*: Current observation.
* `act` *(int)*: Action taken.
* `rew` *(float)*: Reward received.
* `obs_next` *(scalar or np.array)*: Next observation after taking the action.

## Episode and Time Step

* `id` *(int)*: Episode identifier.
* `t` *(int)*: Time step within the episode.


## Policy Probabilities

Rather than providing policies as models (e.g., `TensorFlow` or `PyTorch` objects), you must provide **action probability distributions** directly in the dataset.
Each of the `probs_*` entries should be a NumPy array containing the probability for each action in the discrete action space.
Ensure consistency across episodes and transitions, and double-check that all required probabilities are properly normalized (i.e., they sum to one).

### Evaluation Policy

* `probs_init_evaluation` or `probs_init` *(np.array of floats)*: Action probabilities under the evaluation policy at `obs_init`.
* `probs_evaluation` or `probs` *(np.array of floats)*: Action probabilities under the evaluation policy at `obs`.
* `probs_next_evaluation` or `probs_next` *(np.array of floats)*: Action probabilities under the evaluation policy at `obs_next`.

### Behavior Policy

* `probs_init_behavior` *(np.array of floats)*: Action probabilities under the behavior policy at `obs_init`.
* `probs_behavior` *(np.array of floats)*: Action probabilities under the behavior policy at `obs`.
* `probs_next_behavior` *(np.array of floats)*: Action probabilities under the behavior policy at `obs_next`.

Depending on the algorithm you use, different columns will be required. Please refer to the [Algorithms](Algorithms) page for detailed requirements.
