# llm-math 2

# **Embeddings**

An embedding turns a token id into a dense vector the network can do math on.

---

## **2.1 Lookup**

$$
e_t = E[x_t] = \text{onehot}(x_t)^\top E,\qquad E\in\mathbb R^{|V|\times d}
$$

It is a table row selection, not a real matrix multiply (the one-hot form is just the math view). Rows are learned by backprop.

## **2.2 Scale**

The original Transformer multiplies embeddings by $\sqrt d$:

$$
e_t \leftarrow \sqrt{d}\;E[x_t]
$$

so the embedding magnitude is comparable to the positional signal added next.

## **2.3 Weight tying**

Reuse the embedding table as the output projection:

$$
\text{logits} = h\,E^\top
$$

Saves $|V|\cdot d$ parameters (e.g. 50k × 4096 ≈ 205M) and ties "what a token means going in" to "how it is scored coming out".

## **2.4 Cosine similarity**

$$
\cos(u,v)=\frac{u\cdot v}{\lVert u\rVert\,\lVert v\rVert}\in[-1,1]
$$

Standard way to compare embeddings: 1 = same direction, 0 = unrelated, -1 = opposite. Used in retrieval and for probing what the table learned.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 2.1 Lookup | First layer of every LLM. |
| 2.2 Scale | Original Transformer, to match embedding magnitude to the positional signal. |
| 2.3 Weight tying | GPT-2 and many small/medium models share input and output tables. |
| 2.4 Cosine | Retrieval, nearest-neighbour search, probing the learned table. |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)
V, d = 10, 4
E = rng.normal(size=(V, d))
ids = np.array([3, 1, 3])

# 2.1 lookup equals one-hot @ E
onehot = np.eye(V)[ids]
assert np.allclose(E[ids], onehot @ E)

# 2.2 scale by sqrt(d)
scaled = np.sqrt(d) * E[ids]

# 2.3 weight tying: logits reuse E as the output matrix
h = rng.normal(size=(3, d))
logits = h @ E.T            # (3, V)
assert logits.shape == (3, V)
print("params saved by tying (50k x 4096):", 50_000 * 4096)

# 2.4 cosine similarity
def cos(u, v): return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
assert np.isclose(cos(E[3], E[3]), 1.0)
assert np.isclose(cos(E[3], -E[3]), -1.0)
```

## **Sources**
- Vaswani et al. 2017, *Attention Is All You Need* (arXiv 1706.03762)
- Press & Wolf 2017, *Using the Output Embedding to Improve Language Models* (arXiv 1608.05859)
