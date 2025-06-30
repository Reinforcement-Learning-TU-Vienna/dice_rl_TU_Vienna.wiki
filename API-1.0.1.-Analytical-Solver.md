# `AnalyticalSolver` (Abstract Base Class)

The `AnalyticalSolver` class provides a unified interface for solving value functions and computing policy values analytically in **tabular MDPs**. It supports both **primal** (value-function-based) and **dual** (distribution-correction-based) approaches to offline evaluation and includes utilities for diagnostics and error analysis.

## 🏗️ Constructor

```python
AnalyticalSolver(n_obs, n_act)
```

**Parameters:**

- `n_obs` (*int*): Number of states (observations).
- `n_act` (*int*): Number of discrete actions.

Initializes the tabular problem structure and loads model components using the subclass-implemented `get_distributions()` method.

## 📦 Abstract Method

```python
@abstractmethod
def get_distributions(self)
```

Should return:

- `d0`: Initial state distribution vector $d_0(s, a)$.
- `dD`: Dataset visitation distribution vector $d^D(s, a)$.
- `P`: Transition matrix $P((s,a),(s',a'))$, a square matrix of dimension $|S \times A|$.
- `r`: Expected reward vector $r(s, a)$.

> **Note:** You must implement this method in any subclass of `AnalyticalSolver`.

## 📐 Utility

```python
def get_index(self, obs, act=None)
```

Returns a flattened index (or index slice) into the `(obs, act)` space.

- If `act` is `None`: returns a slice over all actions for a given observation.
- Else: returns a scalar index for the `(obs, act)` pair.

Note that `d0`, `dD`, `P`, and `r` are vectors (except for `P` which is a matrix) with dimension $|S \times A|$. To get the appropriate index for a state-action pair `(obs, act)`, use this method.

## 📊 Solvers

### `solve_avf(gamma, **kwargs)`

Solves the **action value function** (AVF) via forward Bellman equations.

### `solve_sdc(gamma, **kwargs)`

Solves for the **stationary distribution correction** (SDC) using backward Bellman equations.

### `solve_pv_primal(gamma, Q)`

Computes the policy value from Q-values:

$$
\rho = (1 - \gamma) \cdot \mathbb{E}_{d_0}[Q]
$$

### `solve_pv_dual(sd)`

Computes the policy value from the state-action distribution:

$$
\rho = \mathbb{E}_{d}[r]
$$

## 🚀 High-Level Solve

```python
def solve(self, gamma, **kwargs)
```

**Keyword Args:**

- `primal_dual`: One of `"dual"`, `"primal"`, or `"both"` (default: `"dual"`).
- `pv_max_duality_gap`: Maximum allowed difference when comparing primal vs dual (default: `1e-10`).
- `projected`: Whether to use a projection in Bellman solves (boolean).

**Returns:**

- `rho` (*float*): Estimated policy value.
- `info` (*dict*): Extra data such as Q-values (`Q`), SDC weights (`w`), and corrected distributions (`d`).

## 📉 Error Analysis

```python
def errors(
    gamma,
    pv_approx=None, vf_approx=None, sdc_approx=None,
    vf_approx_network=None, sdc_approx_network=None,
    pv_exact=None, vf_exact=None, sdc_exact=None)
```

Computes error diagnostics between approximated and exact solutions.

**Returns a `dict` with:**

- `pv_error`: Absolute error in policy value.
- `sdc_L1_error`, `sdc_L2_error`: Error norms for the SDC vector.
- `bellman_L1_error`, `bellman_L2_error`: Bellman equation residuals.
- `norm_error`: Deviation of \(\sum_s w(s) dD(s)\) from 1.
- `negativity`: Fraction of mass assigned to negative components in SDC.

## 🔄 Neural Network Conversion

```python
def network_to_vector(self, network)
```

Converts a `(state, action)` → value network into a flat `(obs, act)` vector by querying it over the entire tabular space.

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
