# `AnalyticalSolver` (Abstract Base Class)

The `AnalyticalSolver` class provides a unified interface for solving value functions and computing policy values analytically in **tabular MDPs**. It supports both **primal** (value-function-based) and **dual** (distribution-correction-based) approaches to offline evaluation and includes utilities for diagnostics and error analysis.

## 🏗️ Constructor

```python
def __init__(self, n_obs, n_act):
```

**Args:**

- `n_obs` (*int*): Number of observations (states) $|S|$.
- `n_act` (*int*): Number of discrete actions $|A|$.

Initializes the tabular problem structure and loads model components using the subclass-implemented `get_distributions()` method.

```python
@abstractmethod
def get_distributions(self):
```

**Returns:**

- `distributions` (*tuple*): tuple of distributions:
    - `d0` (*np.ndarray*): Initial state distribution vector $d_0^\pi(s, a)$.
    - `dD` (*np.ndarray*): Dataset visitation distribution vector $d^D(s, a)$.
    - `P` (*np.ndarray*): Transition matrix $P^\pi((s,a),(s',a'))$, a square matrix of dimension $|S \times A|$.
    - `r` (*np.ndarray*): Expected reward vector $r(s, a)$.

> **Note:** You must implement this method in any subclass of `AnalyticalSolver`.

## 🚀 Solve

```python
def solve_avf(self, gamma, **kwargs):
```

Solves the **action value function** (AVF) via **forward [Bellman equations](API%201.0.0.%20Bellman%20Equations)**.

```python
def solve_sdc(self, gamma, **kwargs):
```

Solves for the **stationary distribution correction** (SDC) using **backward [Bellman equations](API%201.0.0.%20Bellman%20Equations)**.

```python
solve_pv_primal(gamma, Q):
```

Computes the policy value from the state-action value function:

$$
\rho^\pi = (1 - \gamma) \cdot E_{d_0^\pi}[Q^\pi]
$$

```python
def solve_pv_dual(sd):
```

Computes the policy value from the state-action distribution:

$$
\rho^\pi = E_{d^\pi}[r]
$$

```python
def solve(self, gamma, **kwargs):
```

**Args:**

- `gamma` (*float*): Discount factor $\gamma$.
- `primal_dual` (*str*, *kwargs*): One of `"dual"`, `"primal"`, or `"both"`.
- `pv_max_duality_gap` (*float*, *kwargs*): Maximum allowed difference when comparing primal vs. dual.
- `projected` (*bool*, *kwargs*): Whether to use a projection in Bellman solves.

**Returns:**

- `rho` (*float*): Estimated policy value $\rho^\pi$
- `info` (*dict*): Extra data such as state-action value function $Q^\pi$ (`Q`), stationary distribution correction $w_{\pi / D}$ (`w`), and stationary distribution $d^\pi$ (`d`)

## 📉 Error Analysis

```python
def errors(
        self,
        gamma,
        pv_approx=None, vf_approx=None, sdc_approx=None,
        vf_approx_network=None, sdc_approx_network=None,
        pv_exact=None, vf_exact=None, sdc_exact=None):
```

Computes error diagnostics between approximated and exact solutions.

**Returns**

- `errors` (*dict*): Dictionary with entries:
    - `pv_error`: Absolute error in policy value.
    - `sdc_L1_error`, `sdc_L2_error`: Error norms for the stationary distribution correction.
    - `bellman_L1_error`, `bellman_L2_error`: Bellman equation residuals.
    - `norm_error`: Deviation of $\sum_{ (s, a) \in S \times A } w_{\pi / D}(s, a) d^D(s, a)$ from $1$.
    - `negativity`: Fraction of mass assigned to negative components in stationary distribution correction.

## 📐 Utility

```python
def get_index(self, obs, act=None):
```

**Args:**

- `obs` (*int* or *tensor*): Observation (state) $s$.
- `act` (*int* or *tensor* or *None*): Action $a$.

**Returns:**

- `index` (*int* or *tensor* or *tuple*): Flattened index (or index slice), depending on whether `act is None`

Note that `d0`, `dD`, `P`, and `r` are vectors (except for `P` which is a matrix) with dimension $|S \times A|$. To get the appropriate index for a state-action pair `(obs, act)`, use this method.

```python
def network_to_vector(self, network):
```

Converts a state-action value network into a flat state-action vector by querying it over the entire tabular space.

## 🧪 Example

```python
solver = MyConcreteSolver(n_obs=10, n_act=4)
gamma = 0.99

rho, info = solver.solve(gamma, primal_dual="both", projected=True)

errors = solver.errors(
    gamma,
    pv_approx=rho,
    sdc_approx=info["w"]
)
```
