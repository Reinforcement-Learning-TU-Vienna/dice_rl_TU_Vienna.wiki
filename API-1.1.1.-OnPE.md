# `OnPE` (On-Policy Evaluation Estimator)

The `OnPE` class implements a simple **On-Policy Evaluation** estimator for tabular trajectories. It performs evaluation using **Monte Carlo returns** by averaging discounted rewards observed in logged on-policy data. This class estimates the expected return of a policy based solely on the empirical returns from trajectories collected under the same policy.

## 🏗️ Constructor

```python
def __init__(self, dataset):
```

**Args:**

- `dataset` (*pd.DataFrame*): Dataset with columns:
  - `"id"` (*int*): Trajectory ID.
  - `"t"` (*int*): Timestep $t$ index.
  - `"rew"` (*float*): Reward $R(s, a, s')$.

The dataset setter method is executed.

## 📦 Properties

### `dataset`

```python
@property
def dataset(self):
```

Returns the current dataset.

```python
@OnPE.dataset.setter
def dataset(self, dataset):
```

Sets and sorts the dataset by trajectory and timestep, and precomputes rewards (`r`), timesteps (`t`), number of trajectories (`m`), and trajectory lengths (`H`).

## 🚀 Solve

```python
def solve(self, gamma, **kwargs):
```

Estimates the policy value from the dataset using discounted rewards.

**Args:**

- `gamma` (*float*): Discount factor, between 0 and 1, including 1.

**Keyword Args:**

- `scale` (*bool*, default `True`): Whether to scale the estimate by `(1 - gamma)` if `gamma < 1`, or by inverse trajectory lengths `1/H` if `gamma == 1`.
- `W` (*float* or *np.ndarray*, default `1`): Optional sample weights.
- `m` (*int* or *float*, default number of trajectories): Normalization factor for averaging.

**Returns:**

- `rho_hat` (*float*): Estimated policy value.
- `info` (*dict*): Empty dictionary (reserved for compatibility).

## 🧪 Example Usage

```python
import pandas as pd

# Example dataset with trajectory IDs, timesteps, and rewards
dataset = pd.DataFrame({
    "id": [0,0,1,1,1],
    "t": [0,1,0,1,2],
    "rew": [1.0, 2.0, 0.5, 0.0, 3.0]
})

estimator = OnPE(dataset)
gamma = 0.99

rho_hat, info = estimator.solve(gamma)
print(f"Estimated policy value: {rho_hat}")
```
