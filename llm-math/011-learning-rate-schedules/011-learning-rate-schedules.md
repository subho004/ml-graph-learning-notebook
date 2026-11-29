# llm-math 11

# **Learning-Rate Schedules**

---

## **11.1 Linear warmup**

$$
\eta_t=\eta_{\max}\cdot\frac{t}{T_w},\quad t\le T_w
$$

Early on, Adam's second-moment estimate is unreliable and weights are random. Starting small avoids divergence.

## **11.2 Cosine decay**

$$
\eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})\Big(1+\cos\frac{\pi(t-T_w)}{T-T_w}\Big)
$$

Smoothly falls from $\eta_{\max}$ to $\eta_{\min}$ (often 10% of max). The standard LLM pretraining shape: warmup then cosine.

## **11.3 Inverse square root**

$$
\eta_t=d^{-0.5}\min\big(t^{-0.5},\ t\cdot T_w^{-1.5}\big)
$$

The original Transformer schedule: linear warmup, then decay proportional to $1/\sqrt t$. Needs no knowledge of total steps $T$, unlike cosine.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 11.1 Warmup | First ~0.1-2% of pretraining steps. |
| 11.2 Cosine | LLaMA-style pretraining and most fine-tuning. |
| 11.3 Inverse sqrt | Original Transformer, T5-style training; no fixed horizon needed. |

## **Code (NumPy)**

```python
import numpy as np

def warmup_cosine(t, T, Tw, lr_max, lr_min):
    if t < Tw:
        return lr_max * (t + 1) / Tw                                   # 11.1
    p = (t - Tw) / max(1, T - Tw)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * p))  # 11.2

T, Tw = 1000, 100
sched = np.array([warmup_cosine(t, T, Tw, 3e-4, 3e-5) for t in range(T)])
assert np.isclose(sched[Tw - 1], 3e-4) and sched.argmax() == Tw - 1
assert np.isclose(sched[-1], 3e-5, rtol=1e-2)
assert (np.diff(sched[Tw:]) <= 1e-12).all()        # monotone decay after warmup

def inv_sqrt(t, d=512, Tw=4000):                    # 11.3
    t = max(t, 1)
    return d ** -0.5 * min(t ** -0.5, t * Tw ** -1.5)
peak = max(inv_sqrt(t) for t in range(1, 20000))
assert np.isclose(inv_sqrt(4000), peak)             # peak exactly at the end of warmup
```

## **Sources**
- Loshchilov & Hutter 2017, *SGDR: Stochastic Gradient Descent with Warm Restarts* (arXiv 1608.03983)
- Vaswani et al. 2017 (arXiv 1706.03762)
- Touvron et al. 2023 (Llama 2, arXiv 2307.09288)
