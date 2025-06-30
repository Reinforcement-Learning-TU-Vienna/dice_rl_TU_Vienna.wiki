# `IS` (Importance Sampling Estimator)

The `IS` class extends the [`OnPE`](Algorithms:OnPE) (On-Policy Evaluation) estimator by incorporating **importance sampling**. It performs **off-policy evaluation** by reweighting returns observed under a behavior policy using importance ratios. This includes both **per-step** and **per-trajectory** importance weights derived from the target and behavior policy probabilities, allowing for the estimation of expected returns under the target policy.


## 🏗️ Constructor

```python
def __init__(self, dataset):
```

Inherits from `OnPE`, but requires additional dataset columns.

**Args:**

- `dataset` (*pd.DataFrame*): Dataset with columns:
  - `"id"` (*int*): Trajectory ID.
  - `"t"` (*int*): Timestep $t$ index.
  - `"rew"` (*float*): Reward $R(s, a, s')$.
  - `"act"` (*int*): Action $a$.
  - `"probs"` (*np.ndarray*): Dictionary of action probabilities under the target policy $\pi(a \mid s)$.
  - `"probs_behavior"` (*np.ndarray*): Dictionary of action probabilities under the **behavior policy** $\pi^D(a \mid s)$.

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

Additionally to the setter from `OnPE`, it preprocesses the dataset by computing:

- `q`: Per-step importance weights
  $
  q_t = \frac{\pi(a_t | s_t)}{\pi^D(a_t | s_t)}
  $
- `W`: Per-trajectory importance weights
  $
  W = \prod_{t=0}^{H-1} q_t
  $

This enables per-trajectory reweighting in the final estimate.

## 🚀 Solve

```python
def solve(self, gamma, **kwargs):
```

Estimates the policy value using importance weighting. This is done by setting `W` and `m` in the `kwargs` and calling `OnPE.solve`.

**Args:**

- `gamma` (*float*): Discount factor.

**Keyword Args:**

- `weighted` (*bool*): Whether to normalize by the sum of weights (`sum(W)`) instead of number of trajectories `m`.

**Returns:**

- `rho_hat` (*float*): Importance-weighted policy value estimate.
- `info` (*dict*): Reserved for future diagnostics.

## 🧪 Example

```python
estimator = IS(dataset)
gamma = 0.99

rho_hat, info = estimator.solve(gamma, weighted=True)
print(f"Estimated policy value: {rho_hat}")
```

This performs standard IS evaluation using per-trajectory weights, optionally normalized by total weight when `weighted=True`.
