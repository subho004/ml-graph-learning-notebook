# llm-math 20

# **Speculative Decoding**

A small draft model proposes tokens, the big model checks them all in one pass. Output distribution is identical to the big model alone. *Refs: Leviathan 2023, Chen 2023.*

---

## **20.1 Acceptance rule**

Draft proposes $x\sim q$. Target has probability $p(x)$. Accept with probability

$$
\min\Big(1,\frac{p(x)}{q(x)}\Big)
$$

On rejection, resample from the leftover distribution

$$
p'(x)\propto\max\big(0,\ p(x)-q(x)\big)
$$

This correction makes the final samples exactly follow $p$.

## **20.2 Expected tokens per target call**

With per-token acceptance rate $\alpha$ and $\gamma$ drafted tokens:

$$
\mathbb E[\text{tokens}]=\frac{1-\alpha^{\gamma+1}}{1-\alpha}
$$

Example: $\alpha=0.8,\ \gamma=4$ → $(1-0.8^5)/0.2\approx3.36$ tokens per big-model pass instead of 1. Works because decoding is memory-bound (13.4): verifying several tokens costs about the same as one.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 20.1 Acceptance rule | Exact-distribution speculative sampling in inference servers. |
| 20.2 Expected tokens | Choosing the number of draft tokens $\gamma$ and judging the speed-up. |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)

def speculative_sample(p, q):
    """One token. q = draft distribution, p = target distribution."""
    x = rng.choice(len(q), p=q)
    if rng.random() < min(1.0, p[x] / q[x]):
        return x
    resid = np.maximum(0, p - q); resid /= resid.sum()
    return rng.choice(len(p), p=resid)

p = np.array([0.6, 0.3, 0.1]); q = np.array([0.2, 0.5, 0.3])
samples = np.array([speculative_sample(p, q) for _ in range(60000)])
freq = np.bincount(samples, minlength=3) / len(samples)
assert np.allclose(freq, p, atol=0.01)                  # output follows the TARGET exactly

# acceptance rate alpha = sum_x min(p, q)
alpha = np.minimum(p, q).sum()
assert np.isclose(alpha, 0.2 + 0.3 + 0.1)

exp_tokens = lambda a, g: (1 - a ** (g + 1)) / (1 - a)   # 20.2
assert np.isclose(exp_tokens(0.8, 4), 3.3616)
assert np.isclose(exp_tokens(0.5, 1), 1.5)
```

## **Sources**
- Leviathan, Kalman & Matias 2023, *Fast Inference from Transformers via Speculative Decoding* (arXiv 2211.17192)
- Chen et al. 2023, *Accelerating LLM Decoding with Speculative Sampling* (arXiv 2302.01318)
