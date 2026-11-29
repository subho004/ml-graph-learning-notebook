# llm-math 5

# **Normalization**

Keeps activations at a stable scale so deep stacks train. *Refs: Ba 2016 (LayerNorm), Zhang & Sennrich 2019 (RMSNorm), Xiong 2020.*

---

## **5.1 LayerNorm**

Per token, across the feature dimension:

$$
\text{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta,\quad \mu=\tfrac1d\sum x_i,\ \sigma^2=\tfrac1d\sum (x_i-\mu)^2
$$

Zero mean, unit variance, then a learned scale $\gamma$ and shift $\beta$.

## **5.2 RMSNorm**

Drop the mean subtraction and the shift:

$$
\text{RMS}(x)=\gamma\odot\frac{x}{\sqrt{\tfrac1d\sum x_i^2+\epsilon}}
$$

Slightly cheaper, works about as well. Used in LLaMA-style models.

## **5.3 Pre-norm vs post-norm**

- **Post-norm:** $x \leftarrow \text{LN}(x+F(x))$ (original Transformer). Needs careful warmup.
- **Pre-norm:** $x \leftarrow x+F(\text{LN}(x))$. The residual path stays untouched, gradients flow cleanly, so training is much more stable at depth. Nearly all modern LLMs use it.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 5.1 LayerNorm | GPT-2, BERT, original Transformer. |
| 5.2 RMSNorm | LLaMA, Mistral, Gemma and most recent open models. |
| 5.3 Pre/post-norm | Placement inside each block; pre-norm is the modern default. |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(loc=3.0, scale=5.0, size=(4, 16))

def layernorm(x, g=1.0, b=0.0, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b

def rmsnorm(x, g=1.0, eps=1e-5):
    return g * x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)

y = layernorm(x)
assert np.allclose(y.mean(-1), 0, atol=1e-6) and np.allclose(y.var(-1), 1, atol=1e-3)
r = rmsnorm(x)
assert np.allclose((r ** 2).mean(-1), 1, atol=1e-3)
# RMSNorm equals LayerNorm when the input already has zero mean
z = x - x.mean(-1, keepdims=True)
assert np.allclose(layernorm(z), rmsnorm(z), atol=1e-4)

# 5.3 block wiring
F = lambda t: t * 0.5
post = lambda x: layernorm(x + F(x))
pre = lambda x: x + F(layernorm(x))
```

## **Sources**
- Ba, Kiros & Hinton 2016, *Layer Normalization* (arXiv 1607.06450)
- Zhang & Sennrich 2019, *Root Mean Square Layer Normalization* (arXiv 1910.07467)
- Xiong et al. 2020, *On Layer Normalization in the Transformer Architecture* (arXiv 2002.04745)
