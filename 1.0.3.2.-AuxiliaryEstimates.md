# `AuxiliaryEstimates` (Utility Class)

The `AuxiliaryEstimates` class provides empirical estimates over offline data used for model-based tabular OffPE methods. Implement those by using [`ModelBasedTabularOffPE`](Algorithms:ModelBasedTabularOffPE).

## 🏗️ Constructor

```python
def __init__(self, dataset, n_obs, n_act, path=None, verbosity=0):
```

**Args:**

- `dataset` (*dict*): Dataset with columns:
  - `"obs_init"` (*int*): Initial observation (state) $s_0$.
  - `"obs"` (*int*): Observation (state) $s$.
  - `"act"` (*int*): Action $a$.
  - `"rew"` (*float*): Reward $R(s, a, s')$.
  - `"obs_next"` (*int*): Next observation (state) $s'$.
  - `"probs_next"` (*np.ndarray*): Dictionary of next action probabilities under the target policy $\pi(a \mid s')$.
- `n_obs` (*int*): Number of states.
- `n_act` (*int*): Number of actions.
- `path` (*str*, optional): Path to load/save estimates.
- `verbosity` (*int*): Verbosity level for logging.

Estimates are either loaded from disk or computed from the dataset.

## 📦 Properties

```python
@property
def bar(self):
```

Returns the raw (unnormalized) estimates $(\bar{d}_0, \bar{d}^D, \bar{P}, \bar{r}, n)$.

```python
@property
def hat(self):
```

Returns the normalized estimates $(\hat{d}_0, \hat{d}^D, \hat{P}, \hat{r}, n)$, where
$$
\hat{d}_0 = \frac{\bar{d}_0}{n},\quad
\hat{d}^D = \frac{\bar{d}^D}{n},\quad
\hat{P} = \frac{\bar{P}}{\bar{d}^D},\quad
\hat{r} = \frac{\bar{r}}{\bar{d}^D}.
$$

## ⚙️ Utility

```python
def load(self):
```

Loads precomputed `.npy` files from `path`.

```python
def save(self):
```

Saves current estimates to `.npy` files under `path`.

```python
def create(self):
```

Generates empirical estimates from the dataset by iterating over all rows and applying counting/statistical rules to estimate:

- $\bar{d}_0$: (Unnormalized) empirical initial state-action distribution
- $\bar{d}^D$: (Unnormalized) empirical dataset distribution
- $\bar{P}$: (Unnormalized) empirical transition dynamics
- $\bar{r}$: (Unnormalized) empirical reward function
