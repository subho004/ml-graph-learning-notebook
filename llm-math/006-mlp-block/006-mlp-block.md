# llm-math 6

# **The MLP Block**

After attention mixes information **between** tokens, the MLP transforms each token **on its own**. It holds most of the parameters (about two thirds of a standard block).

---

## **6.1 Position-wise feed-forward**

$$
\text{FFN}(x)=W_2\,\phi(W_1x+b_1)+b_2,\quad W_1\in\mathbb R^{d_{ff}\times d},\ d_{ff}\approx4d
$$

Expand, apply a nonlinearity, project back.

## **6.2 GELU**

$$
\text{GELU}(x)=x\,\Phi(x)\approx0.5x\Big(1+\tanh\big[\sqrt{2/\pi}\,(x+0.044715x^3)\big]\Big)
$$

A smooth ReLU: scales $x$ by the probability a standard normal is below it. Negative inputs are damped, not cut to zero.

## **6.3 SwiGLU**

$$
\text{SwiGLU}(x)=\big(\text{Swish}(xW_1)\odot xW_3\big)W_2,\quad \text{Swish}(z)=z\,\sigma(z)
$$

A gated unit: one branch decides how much of the other passes. Has three matrices, so $d_{ff}$ is typically shrunk to about $\tfrac23\cdot4d$ to keep parameters equal. Used in LLaMA, PaLM.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 6.1 FFN | Every Transformer block; holds roughly two thirds of the weights. |
| 6.2 GELU | GPT-2, BERT. |
| 6.3 SwiGLU | LLaMA, PaLM, Mistral (gated MLP). |

## **Code (NumPy)**

```python
import numpy as np
from math import erf, sqrt, pi
rng = np.random.default_rng(0)
d, dff = 8, 32
x = rng.normal(size=(5, d))

gelu_exact = lambda z: z * 0.5 * (1 + np.vectorize(erf)(z / sqrt(2)))
gelu_tanh = lambda z: 0.5 * z * (1 + np.tanh(np.sqrt(2 / pi) * (z + 0.044715 * z ** 3)))
z = np.linspace(-3, 3, 13)
assert np.allclose(gelu_exact(z), gelu_tanh(z), atol=1e-3)   # approximation is tight

def ffn(x, W1, b1, W2, b2):                      # 6.1
    return gelu_tanh(x @ W1 + b1) @ W2 + b2
W1, b1 = rng.normal(size=(d, dff)), np.zeros(dff)
W2, b2 = rng.normal(size=(dff, d)), np.zeros(d)
assert ffn(x, W1, b1, W2, b2).shape == x.shape

silu = lambda z: z / (1 + np.exp(-z))
def swiglu(x, W1, W3, W2):                       # 6.3
    return (silu(x @ W1) * (x @ W3)) @ W2
h = int(2 * 4 * d / 3)                           # shrink hidden size to keep params equal
W1, W3, W2 = rng.normal(size=(d, h)), rng.normal(size=(d, h)), rng.normal(size=(h, d))
assert swiglu(x, W1, W3, W2).shape == x.shape
print("FFN params", 2 * d * dff, "SwiGLU params", 3 * d * h)
```

## **Sources**
- Hendrycks & Gimpel 2016, *Gaussian Error Linear Units* (arXiv 1606.08415)
- Shazeer 2020, *GLU Variants Improve Transformer* (arXiv 2002.05202)
- Touvron et al. 2023, *Llama 2* (arXiv 2307.09288)
