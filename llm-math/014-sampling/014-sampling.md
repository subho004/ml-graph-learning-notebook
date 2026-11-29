# llm-math 14

# **Sampling**

How logits become the next token.

---

## **14.1 Greedy**

$$
x_t=\arg\max_i p_i
$$

Deterministic, can loop and repeat.

## **14.2 Temperature**

$$
p_i(T)=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
$$

$T<1$ sharpens (safer), $T>1$ flattens (more random), $T\to0$ is greedy, $T=1$ the raw model.

## **14.3 Top-k**

Keep the $k$ highest-probability tokens, zero the rest, renormalize. Fixed cutoff regardless of how confident the model is.

## **14.4 Top-p (nucleus)**

Take the smallest set $S$ of top tokens with

$$
\sum_{i\in S}p_i\ge p
$$

then renormalize and sample. The set size adapts: tiny when the model is sure, large when unsure. Typical $p=0.9$. *Ref: Holtzman 2020.*

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 14.1 Greedy | Deterministic tasks, evaluation, code. |
| 14.2 Temperature | Every API's `temperature` parameter. |
| 14.3 Top-k | Older generation setups, some local runtimes. |
| 14.4 Top-p | Default creative-text setting in most APIs. |

## **Code (NumPy)**

```python
import numpy as np
def softmax(z): z = z - z.max(); e = np.exp(z); return e / e.sum()
logits = np.array([4.0, 3.0, 1.0, 0.5, -1.0])

greedy = int(np.argmax(logits))                                     # 14.1
assert greedy == 0

def with_temperature(z, T): return softmax(z / T)                   # 14.2
assert with_temperature(logits, 0.1)[0] > 0.99                      # sharp
assert with_temperature(logits, 10).std() < with_temperature(logits, 1).std()   # flat

def top_k(p, k):                                                    # 14.3
    keep = np.argsort(p)[-k:]; out = np.zeros_like(p); out[keep] = p[keep]; return out / out.sum()
assert (top_k(softmax(logits), 2) > 0).sum() == 2

def top_p(p, thresh):                                               # 14.4
    order = np.argsort(p)[::-1]; csum = np.cumsum(p[order])
    cut = np.searchsorted(csum, thresh) + 1                         # smallest set with mass >= thresh
    out = np.zeros_like(p); out[order[:cut]] = p[order[:cut]]; return out / out.sum()
p = softmax(logits)
assert 1 <= (top_p(p, 0.9) > 0).sum() <= len(p)
assert (top_p(softmax(np.array([10.0, 0, 0, 0])), 0.9) > 0).sum() == 1   # confident -> tiny set
assert (top_p(np.ones(10) / 10, 0.9) > 0).sum() >= 9                      # unsure -> big set

rng = np.random.default_rng(0)
tok = rng.choice(len(p), p=top_p(with_temperature(logits, 0.8), 0.9))
```

## **Sources**
- Holtzman et al. 2020, *The Curious Case of Neural Text Degeneration* (arXiv 1904.09751)
- Fan et al. 2018, *Hierarchical Neural Story Generation* (top-k)
