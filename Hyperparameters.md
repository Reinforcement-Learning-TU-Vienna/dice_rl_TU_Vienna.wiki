# Hyperparameters

## 🫀 Core Evaluation Parameters

### `gamma`

- Type: *float*.
- Description: The most salient hyperparameter is the discount factor $\gamma \in (0, 1]$, which enables the manipulation of the relative importance assigned to rewards accumulated at later stages of a trajectory.
- Algorithms:
[`OnPE`](API%201.1.1.%20OnPE),
[`IS`](API%201.1.2.%20IS),
[`TabularSarsa`](API%201.2.%20TabularSarsa),
[`TabularVafe`](API%201.3.1.1.%20TabularVafe),
[`TabularDice`](API%201.3.1.2.%20TabularDice),
[`TabularDualDice`](API%201.3.2.1.%20TabularDualDice),
[`TabularGradientDice`](API%201.3.2.2.%20TabularGradientDice),
[`NeuralDualDice`](API%202.1.1.%20NeuralDualDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);

### `lamda`

- Type: *float*.
- Description: The primal objectives of GenDICE and GradientDICE also include the norm penalty coefficient $\lambda \geq 0$. This coefficient determines the extent to which the approximate stationary distribution correction $\hat w_{\pi / D}$ should be penalized, when its expected value under the dataset distribution $d^D$ deviates from one.
- Algorithms:
[`TabularGradientDice`](API%201.3.2.2.%20TabularGradientDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);

### `scale`

- Type: *bool*.
- Description: Whether to scale the returns by $1 - \gamma$ if $\gamma < 1$, or by inverse trajectory lengths $1/H$ if $\gamma = 1$.
- Algorithms:
[`OnPE`](API%201.1.1.%20OnPE),
[`IS`](API%201.1.2.%20IS);

### `weighted`

- Type: *bool*.
- Description: This hyperparameter determines, whether to normalize by the sum of weights $\sum_{i=1}^m W_{\pi / D}(\tau_i)$ or $\sum_{i=1}^n \hat w_{\pi / D}(s_i, a_i)$, instead of the number of trajectories $m$ or number of samples $n$.
- Algorithms:
[`IS`](API%201.1.2.%20IS),
[`TabularDice`](API%201.3.1.2.%20TabularDice),
[`TabularDualDice`](API%201.3.2.1.%20TabularDualDice),
[`TabularGradientDice`](API%201.3.2.2.%20TabularGradientDice),
[`NeuralDualDice`](API%202.1.1.%20NeuralDualDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);

### `modified`

- Type: *bool*.
- Description: Depending on this hyperparameter, `TabularDice` will use the standard or modified backward Bellman equations.
- Algorithms:
[`TabularDice`](API%201.3.1.2.%20TabularDice);

### `projected`

- Type: *bool*.
- Description: If set, prior to approximation, all vectors are projected onto the sub-space $R^p \leq R^{|S \times A|}$, matrices are projected onto $R^{p \times p}$. Here, $p$ is the number of all indices whose corresponding state-action pairs are observed in the dataset, i.e., $p = |\text{supp}(d^D)|$. Subsequently, the solution vector is embedded back into the original space $R^{|S \times A|}$.
- Algorithms:
[`TabularVafe`](API%201.3.1.1.%20TabularVafe),
[`TabularDice`](API%201.3.1.2.%20TabularDice),
[`TabularDualDice`](API%201.3.2.1.%20TabularDualDice),
[`TabularGradientDice`](API%201.3.2.2.%20TabularGradientDice);

## 🔁 Learning & Optimization Configuration

### `alpha`

- Type: *float*.
- Description: Learning rate $\alpha$.
- Algorithms:
[`TabularSarsa`](API%201.2.%20TabularSarsa);

### `learning_rate`

- Type: *float* or *tf.keras.optimizers.schedules.LearningRateSchedule*
- Description: Learning rate.
- Algorithms:
[`NeuralDualDice`](API%202.1.1.%20NeuralDualDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);

### `batch_size`

- Type: *int*.
- Description: Number of samples per batch.
- Algorithms:
[`NeuralDualDice`](API%202.1.1.%20NeuralDualDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);

### `n_steps`

- Type: *int*.
- Description: Number of gradient steps.
- Algorithms:
[`TabularSarsa`](API%201.2.%20TabularSarsa),
[`NeuralDualDice`](API%202.1.1.%20NeuralDualDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);

### `n_epochs`

- Type: *int*.
- Description: Number of full-dataset passes.
- Algorithms:
[`TabularSarsa`](API%201.2.%20TabularSarsa);

### `by`

- Type: *str*.
- Description: `"samples"` or `"episodes"` determines the update strategy.
- Algorithms:
[`TabularSarsa`](API%201.2.%20TabularSarsa),
[`NeuralDualDice`](API%202.1.1.%20NeuralDualDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);

### `seed`

- Type: *int*.
- Description: Random seed for reproducibility.
- Algorithms:
[`TabularSarsa`](API%201.2.%20TabularSarsa),
[`NeuralDualDice`](API%202.1.1.%20NeuralDualDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);

### `shuffle`

- Type: *bool*.
- Description: Shuffle dataset after each epoch.
- Algorithms:
[`TabularSarsa`](API%201.2.%20TabularSarsa);

## 🧠 Neural Architecture Settings

### `hidden_dimensions`

- Type: *Tuple[int, ...]*.
- Description: Number of neurons per hidden layer in the neural networks.
- Algorithms:
[`NeuralDualDice`](API%202.1.1.%20NeuralDualDice),
[`NeuralGenDice`](API%202.1.2.%20NeuralGenDice),
[`NeuralGradientDice`](API%202.1.3.%20NeuralGradientDice);
