# llm-math 8

# **Output, Loss and Perplexity**

---

## **8.1 Next-token distribution**

$$
p=\text{softmax}(hW_{\text{out}}),\qquad p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

$z$ are the logits, one per vocabulary entry.

## **8.2 Cross-entropy loss**

For true next token $y$:

$$
\mathcal L=-\log p_y,\qquad \bar{\mathcal L}=-\frac1n\sum_{t}\log p_{y_t}
$$

Example: model gives the right token probability 0.25 → loss $=\ln4\approx1.386$.

## **8.3 Perplexity**

$$
\text{PPL}=e^{\bar{\mathcal L}}
$$

"Effective number of equally likely choices." Uniform over $|V|$ gives PPL $=|V|$; a perfect model gives 1. (Use base 2 consistently if the loss is in bits.)

## **8.4 Gradient of softmax cross-entropy**

$$
\frac{\partial\mathcal L}{\partial z_i}=p_i-\mathbb 1[i=y]
$$

Predicted probabilities minus the one-hot target. Pleasantly simple, and the starting point of backprop.

## **8.5 KL divergence**

$$
D_{KL}(P\Vert Q)=\sum_i P_i\log\frac{P_i}{Q_i}\ \ge 0
$$

Not symmetric. Cross-entropy $=H(P)+D_{KL}(P\Vert Q)$, so minimizing CE against a fixed target minimizes the KL. Reappears in RLHF, DPO and distillation.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 8.1 Softmax | Final layer; converts logits to a distribution over the vocabulary. |
| 8.2 Cross-entropy | The pretraining and SFT loss. |
| 8.3 Perplexity | Standard language-model evaluation metric. |
| 8.4 Gradient | Start of backprop; why the loss is so numerically friendly. |
| 8.5 KL | RLHF penalty, DPO, distillation, monitoring drift. |

## **Code (NumPy)**

```python
import numpy as np
def softmax(z): z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

z = np.array([2.0, 1.0, 0.1]); y = 0
p = softmax(z)
loss = -np.log(p[y])                                   # 8.2
assert np.isclose(-np.log(0.25), np.log(4))

# 8.3 perplexity of a uniform model over V tokens is V
V = 50
assert np.isclose(np.exp(-np.log(1 / V)), V)

# 8.4 gradient = p - onehot, checked numerically
def L(z): return -np.log(softmax(z)[y])
g = p - np.eye(3)[y]
num = np.array([(L(z + 1e-6 * np.eye(3)[i]) - L(z - 1e-6 * np.eye(3)[i])) / 2e-6 for i in range(3)])
assert np.allclose(g, num, atol=1e-5)

# 8.5 KL divergence
KL = lambda P, Q: float(np.sum(P * np.log(P / Q)))
P, Q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
assert KL(P, P) == 0 and KL(P, Q) > 0 and not np.isclose(KL(P, Q), KL(Q, P))
H = -np.sum(P * np.log(P))
assert np.isclose(-np.sum(P * np.log(Q)), H + KL(P, Q))   # CE = H + KL
```

## **Sources**
- Shannon 1948 / standard information theory; Radford et al. 2019 (perplexity reporting)
- Kullback & Leibler 1951
