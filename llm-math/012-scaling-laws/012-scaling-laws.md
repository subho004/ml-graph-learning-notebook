# llm-math 12

# **Scaling Laws**

Loss falls predictably as a power law in parameters, data and compute. *Refs: Kaplan 2020, Hoffmann 2022 (Chinchilla).*

---

## **12.1 Kaplan power law in model size**

$$
L(N)=\Big(\frac{N_c}{N}\Big)^{\alpha_N},\quad \alpha_N\approx0.076
$$

On a log-log plot this is a straight line. Each 10× in parameters multiplies loss by $10^{-0.076}\approx0.84$.

## **12.2 Training compute**

$$
C\approx6\,N\,D\ \text{FLOPs}
$$

$N$ params, $D$ tokens: 2 FLOPs/param/token forward + 4 backward.

## **12.3 Chinchilla loss surface**

$$
L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}
$$

$E$ = irreducible loss (entropy of text). The two terms are the penalties for a model too small and data too little. Fitted $\alpha\approx0.34,\ \beta\approx0.28$.

## **12.4 Compute-optimal allocation**

Minimizing $L$ subject to $6ND=C$ gives $N_{opt}\propto C^{a}$, $D_{opt}\propto C^{b}$ with $a\approx b\approx0.5$. Grow model and data **together**. Rule of thumb: $D\approx20N$ tokens.

Example: 70B params → about 1.4T tokens. (Models meant for heavy inference are often trained far beyond this, since a smaller model is cheaper to serve.)

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 12.1 Power law | Predicting loss of a bigger run from small runs. |
| 12.2 $C=6ND$ | Budgeting GPU-hours for a training run. |
| 12.3 Loss surface | Deciding whether you are model-limited or data-limited. |
| 12.4 Optimal split | Choosing parameters vs tokens for a given compute budget. |

## **Code (NumPy)**

```python
import numpy as np

# 12.1 each 10x in params multiplies loss by 10^-alpha
alpha = 0.076
assert np.isclose(10 ** -alpha, 0.839, atol=1e-3)

# 12.2 training compute
C = lambda N, D: 6 * N * D
print(f"70B x 1.4T tokens = {C(70e9, 1.4e12):.2e} FLOPs")

# 12.3 Chinchilla form (published fit: E=1.69, A=406.4, B=410.7, a=0.34, b=0.28)
E_, A, B, a, b = 1.69, 406.4, 410.7, 0.34, 0.28
L = lambda N, D: E_ + A / N ** a + B / D ** b
assert L(70e9, 1.4e12) < L(70e9, 1.4e11) and L(70e9, 1.4e12) > E_   # more data helps, never below E

# 12.4 numerically find the best N for fixed compute and compare with D ~ 20 N
def best_split(C_budget):
    Ns = np.logspace(8, 12, 4000)
    Ds = C_budget / (6 * Ns)
    i = np.argmin(L(Ns, Ds)); return Ns[i], Ds[i]
for budget in (1e21, 1e23, 1e25):
    N, D = best_split(budget)
    print(f"C={budget:.0e}: N={N:.2e}, D={D:.2e}, D/N={D / N:.0f}")
```

**Note:** minimizing the fitted surface above numerically gives $D/N\approx50$ at these budgets, higher than the quoted rule of thumb of 20. The paper's three estimation methods disagree somewhat, and the often-quoted 20 comes from its first two. Treat the ratio as "tens of tokens per parameter", not an exact constant.

## **Sources**
- Kaplan et al. 2020, *Scaling Laws for Neural Language Models* (arXiv 2001.08361)
- Hoffmann et al. 2022, *Training Compute-Optimal Large Language Models* (arXiv 2203.15556)
