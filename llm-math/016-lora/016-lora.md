# llm-math 16

# **LoRA Fine-Tuning**

*Ref: Hu et al. 2021.*

---

## **16.1 Low-rank update**

Freeze $W_0\in\mathbb R^{d\times k}$ and learn only a low-rank correction:

$$
W=W_0+\frac{\alpha}{r}BA,\quad B\in\mathbb R^{d\times r},\ A\in\mathbb R^{r\times k},\ r\ll\min(d,k)
$$

$B$ starts at zero so training begins exactly at the base model. After training, $BA$ can be merged into $W_0$ at no inference cost.

## **16.2 Trainable parameter count**

$$
r(d+k)\quad\text{instead of}\quad dk
$$

Example: $d=k=4096$, $r=8$ → 65,536 vs 16.8M, i.e. 0.4%. Optimizer state shrinks the same way, which is the real memory saving. $\alpha/r$ is the scaling knob.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 16.1 Low-rank update | Parameter-efficient fine-tuning of attention (and often MLP) projections. |
| 16.2 Param count | Estimating adapter size and optimizer memory. |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)
d, k, r, alpha = 64, 64, 4, 8

W0 = rng.normal(size=(d, k))
A = rng.normal(size=(r, k)) * 0.01
B = np.zeros((d, r))                                  # B starts at zero
x = rng.normal(size=(5, k))

lora = lambda x: x @ W0.T + (alpha / r) * (x @ A.T) @ B.T
assert np.allclose(lora(x), x @ W0.T)                 # identical to the base model at init

B = rng.normal(size=(d, r)) * 0.1                     # pretend training updated B
merged = W0 + (alpha / r) * B @ A                     # merge for zero-cost inference
assert np.allclose(lora(x), x @ merged.T)
assert np.linalg.matrix_rank(merged - W0) <= r

full, lora_params = d * k, r * (d + k)
print(f"{lora_params} vs {full} ({100 * lora_params / full:.1f}%)")
big = 4096 * 4096; assert 8 * (4096 + 4096) == 65_536 and abs(65_536 / big - 0.0039) < 1e-4
```

## **Sources**
- Hu et al. 2021, *LoRA: Low-Rank Adaptation of Large Language Models* (arXiv 2106.09685)
- Dettmers et al. 2023, *QLoRA* (arXiv 2305.14314)
