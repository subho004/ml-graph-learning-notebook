# llm-math 19

# **Mixture of Experts (MoE)**

Replace the FFN with many FFNs ("experts") and route each token to only a few. *Refs: Shazeer 2017, Fedus 2021 (Switch).*

---

## **19.1 Top-k gating**

$$
g=\text{softmax}\big(\text{TopK}(xW_g,\,k)\big),\qquad y=\sum_{i\in\text{TopK}}g_i\,E_i(x)
$$

Router scores all $E$ experts, keeps the best $k$ (often 1 or 2), mixes their outputs by the gate weights.

## **19.2 Load-balancing loss (Switch Transformer)**

$$
\mathcal L_{aux}=\alpha\,E\sum_{i=1}^{E}f_i\,P_i
$$

$f_i$ = fraction of tokens sent to expert $i$, $P_i$ = mean router probability for it. Minimized when both are uniform ($1/E$), which stops a few experts taking all the traffic.

## **19.3 Total vs active parameters**

$$
N_{\text{total}}=N_{\text{shared}}+E\cdot N_{\text{expert}},\qquad N_{\text{active}}=N_{\text{shared}}+k\cdot N_{\text{expert}}
$$

Compute per token follows $N_{\text{active}}$, memory follows $N_{\text{total}}$. You get big-model capacity at small-model FLOPs, but all experts must still sit in memory.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 19.1 Top-k gate | Mixtral (top-2 of 8), DeepSeek and Switch-style layers. |
| 19.2 Balance loss | Added to the training loss so experts share the load. |
| 19.3 Active vs total | Why an MoE is fast like a small model but needs the memory of a big one. |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)
d, E_, k, n = 8, 4, 2, 64

def softmax(z): z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

x = rng.normal(size=(n, d))
Wg = rng.normal(size=(d, E_))
experts = [rng.normal(size=(d, d)) for _ in range(E_)]

scores = x @ Wg
top = np.argsort(scores, axis=-1)[:, -k:]                     # 19.1 chosen experts per token
gates = softmax(np.take_along_axis(scores, top, -1))          # renormalise over the chosen k
y = np.zeros_like(x)
for i in range(n):
    for g, e in zip(gates[i], top[i]):
        y[i] += g * (x[i] @ experts[e])
assert np.allclose(gates.sum(-1), 1)

# 19.2 Switch-style balance loss (top-1 assignment for f_i)
probs = softmax(scores)
f = np.bincount(scores.argmax(-1), minlength=E_) / n
P = probs.mean(0)
aux = E_ * np.sum(f * P)
assert aux >= 0.99                                            # equals 1 when perfectly balanced, larger otherwise
perfect = E_ * np.sum(np.full(E_, 1 / E_) * np.full(E_, 1 / E_)); assert np.isclose(perfect, 1.0)

# 19.3 total vs active
shared, per_expert, E8, k2 = 1.5e9, 5.6e9, 8, 2   # illustrative sizes, Mixtral-like
print("total", (shared + E8 * per_expert) / 1e9, "B  active", (shared + k2 * per_expert) / 1e9, "B")
```

## **Sources**
- Shazeer et al. 2017, *Outrageously Large Neural Networks* (arXiv 1701.06538)
- Fedus et al. 2021, *Switch Transformers* (arXiv 2101.03961)
- Jiang et al. 2024, *Mixtral of Experts* (arXiv 2401.04088)
