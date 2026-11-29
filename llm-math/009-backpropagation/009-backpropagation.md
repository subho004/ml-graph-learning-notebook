# llm-math 9

# **Backpropagation**

---

## **9.1 Chain rule**

For $L=f(g(x))$:

$$
\frac{\partial L}{\partial x}=\frac{\partial L}{\partial g}\cdot\frac{\partial g}{\partial x}
$$

A network is a long composition, so backprop multiplies local derivatives from the loss backwards, reusing every intermediate result once.

## **9.2 Gradients of a linear layer**

For $Y=XW$ with upstream gradient $G=\partial L/\partial Y$:

$$
\frac{\partial L}{\partial W}=X^\top G,\qquad \frac{\partial L}{\partial X}=G\,W^\top
$$

Shapes check: $X:(n,d_{in})$, $G:(n,d_{out})$ → $X^\top G:(d_{in},d_{out})$. The backward pass costs about 2× the forward, so a training step ≈ 3× forward FLOPs.

## **9.3 Gradient clipping by global norm**

$$
g\leftarrow g\cdot\min\!\Big(1,\frac{c}{\lVert g\rVert_2}\Big),\quad \lVert g\rVert_2=\sqrt{\sum_p \lVert g_p\rVert^2}
$$

Only shrinks when the total norm exceeds $c$ (commonly 1.0). Direction is preserved. Guards against rare loss spikes.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 9.1 Chain rule | Autograd in every framework. |
| 9.2 Linear-layer gradients | Every matmul in every layer (the bulk of training FLOPs). |
| 9.3 Clipping | Almost all LLM training recipes (max-norm 1.0). |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)

# 9.1 chain rule: d/dx sin(x^2) = cos(x^2) * 2x
x = 1.3
analytic = np.cos(x ** 2) * 2 * x
numeric = (np.sin((x + 1e-6) ** 2) - np.sin((x - 1e-6) ** 2)) / 2e-6
assert np.isclose(analytic, numeric, atol=1e-5)

# 9.2 linear layer Y = XW, loss = sum(Y * C) so G = C
X, W, C = rng.normal(size=(5, 3)), rng.normal(size=(3, 4)), rng.normal(size=(5, 4))
loss = lambda W: np.sum((X @ W) * C)
dW, dX = X.T @ C, C @ W.T
i, j = 1, 2
Wp, Wm = W.copy(), W.copy(); Wp[i, j] += 1e-6; Wm[i, j] -= 1e-6
assert np.isclose(dW[i, j], (loss(Wp) - loss(Wm)) / 2e-6, atol=1e-5)

# 9.3 global-norm clipping
def clip(grads, c):
    norm = np.sqrt(sum((g ** 2).sum() for g in grads))
    return [g * min(1.0, c / norm) for g in grads], norm
g1, g2 = np.array([3.0, 0.0]), np.array([0.0, 4.0])      # norm 5
(c1, c2), n = clip([g1, g2], 1.0)
assert n == 5.0 and np.isclose(np.sqrt((c1 ** 2).sum() + (c2 ** 2).sum()), 1.0)
(d1, d2), _ = clip([g1, g2], 10.0)
assert np.allclose(d1, g1)                               # below threshold: unchanged
```

## **Sources**
- Rumelhart, Hinton & Williams 1986, *Learning representations by back-propagating errors* (doi 10.1038/323533a0)
- Pascanu, Mikolov & Bengio 2013, *On the difficulty of training recurrent neural networks* (arXiv 1211.5063)
