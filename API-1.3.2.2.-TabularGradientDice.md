# `TabularGradientDice`

`TabularGradientDice` estimates the **policy value** $\rho^\pi$ by first approximating the **stationary distribution correction** $w_{\pi/D}: S \times A \to R_{\geq 0}$ in the tabular setting. It is a **model-based** estimator that leverages auxiliary statistics derived from logged data. It inherits from [`TabularDice`](Algorithms:TabularDice), but overrides the stationary distribution correction solver `solve_sdc`.

## 🧮 Mathematical Formulation

In order to obtain the stationary distribution correction, it minimizes the **primal objective** of **GradientDICE**, by setting its derivative to zero and solving the resulting system of linear equations.

The primal objective function used in GradientDICE is:
$$
J(w) \doteq \frac{1}{2} \left\| (D^D)^{-1} B_T D^D w - w \right\|_{L_2(d^D)}^2 + \frac{\lambda}{2} \left( \mathbb{E}_{(s, a) \sim d^D}[w(s, a)] - 1 \right)^2.
$$

Note that:
- $D^D$ is the diagonal matrix of $d^D$, the dataset distribution,
- $B_T$ is the **backward Bellman operator**,
- $\lambda$ is a Lagrange multiplier that penalizes deviations of the stationary distribution candidate from 1.

Minimizing this objective with respect to $w$ yields the solution
$$
w_{\pi / D} = w^* \doteq \arg \min J(w).
$$.

> Similar to `TabularGradientDice`, [`TabularDualDice`](Algorithms:TabularDualDice) also solves for the stationary distribution correction by minimizing a primal objective, albeit the one from **DualDICE**.

For further details, refer to
- the [Bellman Equations](https://github.com/your_project/wiki/Bellman-Equations) wiki page,
- the original paper [**GradientDICE: Rethinking State Distribution Correction for Off-Policy Evaluation**](https://arxiv.org/abs/2004.12999).

## 🚀 Solve

```python
def solve_sdc(self, gamma, **kwargs):
```

Solves for the stationary distribution correction $w_{\pi / D}$, by minimizing the primal objective of GradientDICE.

**Args:**

- `gamma` (*float*): Discount factor $\gamma$.
- `projected` (*bool*, *kwargs*): Whether to solve the version of the Bellman equations projected onto the support of the dataset distribution $d^D$.
- `lamda` (*float*, *kwargs*): Regularization coefficient for the normalization constraint $\lambda$.

**Returns:**

- `w_hat` (*np.ndarray*): Approximated stationary distribution correction $w_{\pi / D}$.
- `info` (*dict*): Contains additional metadata from the solver.

> $\lambda$ is passed as `lamda` in the Python code due to the reserved keyword `lambda` in Python.

```python
def solve_pv(self, w_hat, weighted):
```

Estimates the policy value $\rho^\pi$ from the approximated stationary distribution correction $\hat w_{\pi / D}$.

**Args:**

- `gamma` (*float*): Discount factor $\gamma$.
- `w_hat` (*np.ndarray*): Approximated stationary distribution correction $\hat w_{\pi / D}$.
- `weighted` (*bool*): If `True`, divides by $\sum_{(s, a) \in S \times A} w(s, a) d^D(s, a)$ instead of the number of samples.

**Returns:**

- `rho_hat` (*float*): Estimated policy value $\hat \rho^\pi$.

```python
def solve(self, gamma, **kwargs):
```

Runs the full evaluation pipeline: estimates $w_{\pi / D}$ via `solve_sdc` and computes $\rho^\pi$ via `solve_pv`.

## 🧪 Example

```python
estimator = TabularGradientDice(dataset, n_obs, n_act)
gamma = 0.99

rho_hat, info = estimator.solve(gamma, projected=True, weighted=True, lamda=1.0)
```
