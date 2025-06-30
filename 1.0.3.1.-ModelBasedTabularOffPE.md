# `ModelBasedTabularOffPE` (Abstract Base Class)

The `ModelBasedTabularOffPE` class extends [`TabularOffPE`](Algorithms:TabularOffPE) using a model-based approach. It relies on empirical estimates of transition dynamics, initial distributions, and rewards to perform off-policy evaluation in tabular settings, by estimating
- the inital state-action distribution `d0`,
- the state-action dataset distribution `dD`,
- the transition matrix `P`, and
- the rewards `r`.

## 🏗️ Constructor

```python
def __init__(self, dataset, n_obs, n_act, path=None, verbosity=0, auxiliary_estimates=None):
```

**Args:**

- `dataset` (*pd.DataFrame*): Dataset with columns:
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
- `auxiliary_estimates` (*AuxiliaryEstimates*, optional): Precomputed estimates.

If the `auxiliary_estimates` are not provided, a new instance of [`AuxiliaryEstimates`](Algorithms:AuxiliaryEstimates) will be instanciated.

## 🧪 Example Usage

```python
from dice_rl_TU_Vienna.estimators.tabular.model_based import ModelBasedTabularOffPE

mb_solver = ModelBasedTabularOffPE(dataset, n_obs=20, n_act=5, path="./cache", verbosity=1)

# Access precomputed estimates
aux = mb_solver.auxiliary_estimates
d0_bar, dD_bar, P_bar, r_bar, n = aux.bar
d0_hat, dD_hat, P_hat, r_hat = aux.hat
```
