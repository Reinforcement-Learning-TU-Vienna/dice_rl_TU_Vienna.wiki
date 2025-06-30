# `Indexer` (Utility Class)

The `Indexer` class provides helper functionality to convert `(obs, act)` pairs into flattened indices over the tabular space $|S \times A|$.

## 🏗️ Constructor

```python
def __init__(self, n_obs, n_act):
```

**Args:**

- `n_obs` (*int*): Number of observations (states).
- `n_act` (*int*): Number of actions.

## 📦 Properties

```python
@property
def dimension(self):
```

Returns the size $|S \times A|$ of the state-action space.

## 📐 Methods

```python
def get_index(self, obs, act):
```

Returns a flattened index of a state-action pair via $i = s \times |A| + a$.

**Args:**

- `obs` (*int* or *tensor*): Observation (state).
- `act` (*int* or *tensor*): Action.

**Returns:**

- `index` (*int* or *tensor*): Scalar or tensor index corresponding to the state-action pair `(obs, act)`.

> All tabular arrays for value functions or densities are flattened over the state-action space.

## 🔧 External Supporting Functions

```python
def obs_act_to_index(
    obs, act,
    n_obs=None, n_act=None,
    neighbours="act"):
```

Returns a flattened index for each state-action pair `(obs, act)`.

**Args:**

- `obs` (*int* or *tensor*): Observation (state).
- `act` (*int* or *tensor*): Action.
- `n_obs` (*int*, *optional*): Number of observations (states).
- `n_act` (*int*, *optional*): Number of actions.
- `neighbours` (*str*, *optional*): Whether to place actions (`"act"`) or observations (`"obs"`) as the fast-changing dimension.

> Depending on whether `neighbours` is `"act"` or "`obs`", `n_act` or `n_obs` must be proveded, respectively.

```python
def index_to_obs_act(
    index,
    n_obs=None, n_act=None,
    neighbours="act"):
```

Inverse of `obs_act_to_index`. Recovers `(obs, act)` from a flattened index.

**Args:**

- `index` (*int* or *tensor*): Index to be converted into state-action pair.
- `n_obs` (*int*, *optional*): Number of observations (states).
- `n_act` (*int*, *optional*): Number of actions.
- `neighbours` (*str*, *optional*): Whether to place actions (`"act"`) or observations (`"obs"`) as the fast-changing dimension.

> Depending on whether `neighbours` is `"act"` or "`obs`", `n_act` or `n_obs` must be proveded, respectively.
