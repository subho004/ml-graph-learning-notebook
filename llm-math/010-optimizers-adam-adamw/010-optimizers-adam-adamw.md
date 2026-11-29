# llm-math 10

# **Optimizers: Adam and AdamW**

*Refs: Kingma & Ba 2015, Loshchilov & Hutter 2019.*

---

## **10.1 SGD with momentum**

$$
v\leftarrow\mu v+g,\qquad \theta\leftarrow\theta-\eta v
$$

Velocity smooths noisy gradients ($\mu\approx0.9$).

## **10.2 Adam**

$$
m\leftarrow\beta_1m+(1-\beta_1)g,\qquad v\leftarrow\beta_2v+(1-\beta_2)g^2
$$

$$
\hat m=\frac{m}{1-\beta_1^t},\ \ \hat v=\frac{v}{1-\beta_2^t},\qquad \theta\leftarrow\theta-\eta\frac{\hat m}{\sqrt{\hat v}+\epsilon}
$$

$m$ = running mean of the gradient, $v$ = running mean of its square. Dividing gives each parameter its own step size. The $1-\beta^t$ terms fix the bias from starting at zero. LLM defaults: $\beta_1=0.9,\ \beta_2=0.95$ (or 0.999), $\epsilon=10^{-8}$.

## **10.3 AdamW: decoupled weight decay**

$$
\theta\leftarrow\theta-\eta\Big(\frac{\hat m}{\sqrt{\hat v}+\epsilon}+\lambda\theta\Big)
$$

In plain Adam, L2 regularization goes through the adaptive scaling and gets distorted. AdamW applies decay straight to the weights, outside the adaptive part.

## **10.4 Training memory per parameter**

Mixed precision with Adam, per parameter: fp16 weight 2 B + fp16 grad 2 B + fp32 master weight 4 B + $m$ 4 B + $v$ 4 B $=16$ bytes.

$$
\text{memory}\approx16N\ \text{bytes}\quad(\text{7B model}\to\approx112\text{ GB, before activations})
$$

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 10.1 Momentum | Smaller models, vision, baseline comparisons. |
| 10.2 Adam | Default pretraining optimizer (β2 ≈ 0.95 for LLMs). |
| 10.3 AdamW | Standard for Transformers; decay applied outside the adaptive step. |
| 10.4 Memory | Planning GPU memory; motivates ZeRO sharding. |

## **Code (NumPy)**

```python
import numpy as np

def adam_step(theta, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g ** 2
    mhat, vhat = m / (1 - b1 ** t), v / (1 - b2 ** t)
    theta = theta - lr * (mhat / (np.sqrt(vhat) + eps) + wd * theta)   # wd>0 -> AdamW
    return theta, m, v

# minimise f(x) = (x - 3)^2
theta, m, v = np.array([0.0]), np.zeros(1), np.zeros(1)
for t in range(1, 2001):
    g = 2 * (theta - 3)
    theta, m, v = adam_step(theta, g, m, v, t, lr=0.05)
assert abs(theta[0] - 3) < 1e-2

# first step moves by about lr regardless of gradient scale (bias correction at work)
for scale in (1e-3, 1.0, 1e3):
    th, m, v = adam_step(np.zeros(1), np.array([scale]), np.zeros(1), np.zeros(1), 1, lr=0.1)
    assert np.isclose(th[0], -0.1, atol=1e-3)

# 10.1 momentum
def sgdm(theta, g, vel, lr=0.1, mu=0.9):
    vel = mu * vel + g
    return theta - lr * vel, vel

# 10.4 training memory, bytes per parameter in mixed precision
per_param = 2 + 2 + 4 + 4 + 4
print(per_param, "bytes/param ->", 7e9 * per_param / 1e9, "GB for 7B")
assert per_param == 16
```

## **Sources**
- Kingma & Ba 2015, *Adam* (arXiv 1412.6980)
- Loshchilov & Hutter 2019, *Decoupled Weight Decay Regularization* (arXiv 1711.05101)
- Rajbhandari et al. 2019, *ZeRO* (arXiv 1910.02054)
