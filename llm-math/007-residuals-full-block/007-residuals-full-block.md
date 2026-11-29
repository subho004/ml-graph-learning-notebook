# llm-math 7

# **Residuals and the Full Block**

---

## **7.1 Residual connection**

$$
y=x+F(x)
$$

The layer learns a **correction** to its input. The identity path gives gradients a direct route: $\partial y/\partial x = I + \partial F/\partial x$, so they do not vanish with depth.

## **7.2 A pre-norm decoder block**

$$
h = x + \text{MHA}(\text{Norm}(x)),\qquad y = h + \text{FFN}(\text{Norm}(h))
$$

Stack $L$ of these, then a final norm and the output projection.

## **7.3 Parameter count**

Per layer (standard FFN, $d_{ff}=4d$, ignoring biases and norms):

$$
N_{\text{layer}} \approx \underbrace{4d^2}_{W_Q,W_K,W_V,W_O}+\underbrace{8d^2}_{\text{FFN}}=12d^2
$$

$$
N \approx 12\,L\,d^2 + |V|\,d
$$

Check: GPT-3 style, $L=96,\ d=12288$ → $12\cdot96\cdot12288^2\approx1.74\times10^{11}$, i.e. about 175B. This $N$ is what the scaling laws use.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 7.1 Residual | Around every attention and MLP sub-layer. |
| 7.2 Block | The unit repeated $L$ times in every decoder-only LLM. |
| 7.3 Param count | Sizing a model, predicting memory and FLOPs. |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)
d, n, h = 16, 6, 4

def rms(x): return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
def softmax(z): z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

class Block:
    def __init__(self):
        s = d ** -0.5
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(size=(d, d)) * s for _ in range(4))
        self.W1 = rng.normal(size=(d, 4 * d)) * s; self.W2 = rng.normal(size=(4 * d, d)) * s
    def attn(self, x):
        dh = d // h
        q, k, v = ((x @ W).reshape(n, h, dh).transpose(1, 0, 2) for W in (self.Wq, self.Wk, self.Wv))
        s = q @ k.transpose(0, 2, 1) / np.sqrt(dh) + np.triu(np.full((n, n), -np.inf), 1)
        return (softmax(s) @ v).transpose(1, 0, 2).reshape(n, d) @ self.Wo
    def __call__(self, x):
        x = x + self.attn(rms(x))                      # 7.2 attention + residual
        return x + np.maximum(rms(x) @ self.W1, 0) @ self.W2   # MLP + residual

x = rng.normal(size=(n, d))
y = x
for blk in [Block() for _ in range(4)]:
    y = blk(y)
assert y.shape == x.shape

# 7.3 parameter count 12 L d^2 + V d
params = lambda L, d, V: 12 * L * d ** 2 + V * d
print(f"GPT-3-like: {params(96, 12288, 50257) / 1e9:.1f}B")   # ~175B
```

## **Sources**
- He et al. 2015, *Deep Residual Learning for Image Recognition* (arXiv 1512.03385)
- Vaswani et al. 2017 (arXiv 1706.03762)
- Radford et al. 2019 (GPT-2), Brown et al. 2020 (GPT-3 sizes)
