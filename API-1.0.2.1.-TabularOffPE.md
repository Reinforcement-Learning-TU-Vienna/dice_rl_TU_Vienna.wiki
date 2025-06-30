# `TabularOffPE` (Abstract Base Class)

The `TabularOffPE` class defines a unified interface for **tabular off-policy evaluation** (OffPE) algorithms. It includes utilities for handling observation-action indexing and dataset integration. It is meant to be extended by specific tabular OffPE estimators.

## 🏗️ Constructor

```python
def __init__(self, dataset, n_obs, n_act):
```

**Args:**

- `dataset` (*dict*): Dataset with columns:
  - `"obs_init"` (*int*): Initial observation (state) $s_0$.
  - `"obs"` (*int*): Observation (state) $s$.
  - `"act"` (*int*): Action $a$.
  - `"rew"` (*float*): Expected reward $r(s, a)$.
  - `"obs_next"` (*int*): Next observation (state) $s'$.
  - `"probs_next"` (*np.ndarray*): Dictionary of next action probabilities under the target policy $\pi(a \mid s')$.
- `n_obs` (*int*): Number of states.
- `n_act` (*int*): Number of actions.

Initializes an [`Indexer`](Algorithms:Indexer) instance as `self.indexer` to map `(obs, act)` pairs to flattened indices.

## 📦 Properties

```python
@property
@abstractmethod
def __name__(self):
```

Should return the name of the specific estimator class.

```python
@property
def n_obs(self):
```

Number of discrete observations (states) $|S|$.

```python
@property
def n_act(self):
```

Number of discrete actions $|A|$.

```python
@property
def dimension(self):
```

Total size of the tabular space $|S \times A|$.

## 🚀 Solve

```python
def solve(self, gamma, **kwargs):
```

To be implemented by subclasses.

**Args:**

- `gamma` (*float*): Discount factor $\gamma \in (0, 1]$.
- `**kwargs`: Algorithm-specific parameters.

**Returns:**

- `pv_hat` (*float*): Estimated policy value.
- `info_dict` (*dict*): Dictionary of diagnostic or intermediate results.

## ⚙️ Utility

```python
def get_index(self, obs, act):
```

Calls `self.indexer.get_index`.

## 🧪 Example

```python
class MyEstimator(TabularOffPE):
    @property
    def __name__(self):
        return "my_estimator"

    def solve(self, gamma, **kwargs):
        # Your estimation logic here
        return pv_hat, info
```
