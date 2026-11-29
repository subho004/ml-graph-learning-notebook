# llm-math 4

# **Attention**

Each token builds its output as a weighted average of other tokens' values, with weights from query-key similarity. *Refs: Vaswani 2017, Milakov & Gimelshein 2018, Shazeer 2019.*

---

## **4.1 Q, K, V projections**

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

Query = "what am I looking for", key = "what do I offer", value = "what I hand over if chosen".

## **4.2 Scaled dot-product attention**

$$
\text{Attn}(Q,K,V)=\text{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}+M\Big)V
$$

Rows of the softmax sum to 1. $M$ is the mask (section 4.5).

## **4.3 Why divide by $\sqrt{d_k}$**

If $q,k$ have independent entries with mean 0 and variance 1, then $q\cdot k$ has variance $d_k$. Dividing by $\sqrt{d_k}$ restores variance 1. Without it, large $d_k$ pushes softmax into saturation (one weight ≈ 1, gradients ≈ 0).

## **4.4 Numerically stable softmax**

$$
\text{softmax}(z)_i=\frac{e^{z_i-\max z}}{\sum_j e^{z_j-\max z}}
$$

Subtracting the max changes nothing mathematically but prevents overflow of $e^{z}$.

## **4.5 Causal mask**

$$
M_{ij}=\begin{cases}0 & j\le i\\ -\infty & j>i\end{cases}
$$

Token $i$ may only look at itself and earlier tokens. $e^{-\infty}=0$ so future weights vanish. This is what lets one forward pass train all positions in parallel.

## **4.6 Multi-head attention**

$$
\text{MHA}(X)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W_O,\quad d_k=d/h
$$

Several smaller attentions run in parallel so different heads can track different relations (syntax, coreference, position).

## **4.7 Online softmax**

Compute softmax in one streaming pass by keeping a running max $m$ and running sum $\ell$. On a new block with max $m'$:

$$
m_{new}=\max(m,m'),\qquad \ell_{new}=\ell\,e^{m-m_{new}}+\ell'\,e^{m'-m_{new}}
$$

This lets FlashAttention process $QK^\top$ in tiles without ever storing the $n\times n$ matrix.

**Cost:** time and memory of vanilla attention are $O(n^2)$ in sequence length.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 4.1-4.2 | Every attention layer, once per layer per head. |
| 4.3 Scaling | Keeps softmax out of saturation at large head dimension. |
| 4.4 Stable softmax | Every softmax implementation, including attention and the output layer. |
| 4.5 Causal mask | Decoder-only training and generation. |
| 4.6 Multi-head | All Transformers. |
| 4.7 Online softmax | FlashAttention kernels. |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)           # 4.4
    e = np.exp(z); return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V, causal=True):                  # 4.2 + 4.5
    n, dk = Q.shape
    S = Q @ K.T / np.sqrt(dk)
    if causal:
        S = S + np.triu(np.full((n, n), -np.inf), k=1)
    return softmax(S) @ V

n, d = 6, 8
X = rng.normal(size=(n, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))   # 4.1
out = attention(X @ Wq, X @ Wk, X @ Wv)
assert out.shape == (n, d)
# first token can only see itself -> output equals its own value vector
assert np.allclose(out[0], (X @ Wv)[0])

# 4.3 variance of q.k grows with d_k, scaling fixes it
dk = 256
qk = (rng.normal(size=(20000, dk)) * rng.normal(size=(20000, dk))).sum(1)
print(qk.var(), (qk / np.sqrt(dk)).var())   # ~256 vs ~1

# 4.6 multi-head: split, attend per head, concat, project
def mha(X, Wq, Wk, Wv, Wo, h):
    n, d = X.shape; dh = d // h
    split = lambda M: (X @ M).reshape(n, h, dh).transpose(1, 0, 2)
    heads = [attention(q, k, v) for q, k, v in zip(split(Wq), split(Wk), split(Wv))]
    return np.concatenate(heads, axis=-1) @ Wo
assert mha(X, Wq, Wk, Wv, np.eye(d), 2).shape == (n, d)

# 4.7 online softmax: one streaming pass equals the full softmax
z = rng.normal(size=100)
m, l = -np.inf, 0.0
for blk in np.split(z, 10):
    m_new = max(m, blk.max())
    l = l * np.exp(m - m_new) + np.exp(blk - m_new).sum()
    m = m_new
assert np.isclose(l, np.exp(z - z.max()).sum())
```

## **Sources**
- Vaswani et al. 2017 (arXiv 1706.03762)
- Milakov & Gimelshein 2018, *Online normalizer calculation for softmax* (arXiv 1805.02867)
- Dao et al. 2022, *FlashAttention* (arXiv 2205.14135)
- Shazeer 2019, *Fast Transformer Decoding: One Write-Head Is All You Need* (arXiv 1911.02150)
