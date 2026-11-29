# llm-math 3

# **Positional Encodings**

Attention alone is order-blind (shuffle the tokens and the outputs just shuffle). Position information must be injected. *Refs: Vaswani 2017, Su 2021 (RoFormer), Press 2021 (ALiBi).*

---

## **3.1 Sinusoidal (absolute)**

$$
PE(p,2i)=\sin\!\Big(\frac{p}{10000^{2i/d}}\Big),\qquad PE(p,2i+1)=\cos\!\Big(\frac{p}{10000^{2i/d}}\Big)
$$

Each pair of dimensions is a wave with its own wavelength, from $2\pi$ up to $10000\cdot2\pi$. Added to the token embedding.

## **3.2 Rotary embedding (RoPE)**

Instead of adding, rotate the query and key. For each 2-D pair of dimensions at position $m$ with frequency $\theta_i$:

$$
R_{m,\theta}=\begin{pmatrix}\cos m\theta & -\sin m\theta\\ \sin m\theta & \cos m\theta\end{pmatrix},\qquad \theta_i=10000^{-2i/d}
$$

$$
q_m' = R_m q_m,\quad k_n' = R_n k_n
$$

## **3.3 Why RoPE gives relative position**

Rotations compose: $R_m^\top R_n = R_{n-m}$. So

$$
(R_m q)^\top (R_n k)=q^\top R_{n-m}\,k
$$

The score depends on the **offset** $n-m$ only, not on the absolute positions. Applied to Q and K, never to V.

## **3.4 ALiBi**

No position vectors at all. Add a linear penalty to the score by distance:

$$
\text{score}_{ij}=q_i\cdot k_j - m_h\,(i-j)
$$

$m_h$ is a fixed slope per head (geometric sequence). It extrapolates to longer contexts than seen in training better than sinusoidal.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 3.1 Sinusoidal | Original Transformer; added to token embeddings. |
| 3.2 RoPE | LLaMA, Mistral, Qwen and most open models; applied to Q and K inside each attention layer. |
| 3.3 Relative property | Why RoPE models cope with offsets and can be context-extended. |
| 3.4 ALiBi | BLOOM, MPT; bias added to attention scores. |

## **Code (NumPy)**

```python
import numpy as np

# 3.1 sinusoidal table
def sinusoidal(n_pos, d):
    pos = np.arange(n_pos)[:, None]
    i = np.arange(d // 2)[None, :]
    ang = pos / 10000 ** (2 * i / d)
    pe = np.zeros((n_pos, d)); pe[:, 0::2] = np.sin(ang); pe[:, 1::2] = np.cos(ang)
    return pe
assert sinusoidal(8, 16).shape == (8, 16)

# 3.2 RoPE on a vector x at position m (pairs of dims rotated)
def rope(x, m, base=10000):
    d = x.shape[-1]
    theta = base ** (-np.arange(0, d, 2) / d)
    c, s = np.cos(m * theta), np.sin(m * theta)
    x1, x2 = x[0::2], x[1::2]
    out = np.empty_like(x)
    out[0::2] = x1 * c - x2 * s
    out[1::2] = x1 * s + x2 * c
    return out

# 3.3 score depends only on the offset n - m
rng = np.random.default_rng(1)
q, k = rng.normal(size=8), rng.normal(size=8)
a = rope(q, 5) @ rope(k, 9)       # offset 4
b = rope(q, 105) @ rope(k, 109)   # offset 4
assert np.isclose(a, b)

# 3.4 ALiBi bias matrix for one head with slope m_h
def alibi_bias(n, slope):
    i = np.arange(n)[:, None]; j = np.arange(n)[None, :]
    return -slope * (i - j)       # only the j <= i part is used under a causal mask
assert alibi_bias(4, 0.5)[3, 0] == -1.5
```

## **Sources**
- Vaswani et al. 2017 (arXiv 1706.03762)
- Su et al. 2021, *RoFormer: Enhanced Transformer with Rotary Position Embedding* (arXiv 2104.09864)
- Press, Smith & Lewis 2021, *Train Short, Test Long* (ALiBi, arXiv 2108.12409)
