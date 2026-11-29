# llm-math 15

# **Quantization**

Store weights as low-bit integers plus a scale.

---

## **15.1 Absmax (symmetric)**

$$
s=\frac{\max|w|}{2^{b-1}-1},\qquad q=\text{round}(w/s),\qquad \hat w=s\,q
$$

For int8 the range is $[-127,127]$. Example: $w=[0.1,-0.5,1.0]$, $s=1/127$ → $q=[13,-64,127]$.

## **15.2 Affine (zero-point)**

$$
s=\frac{w_{\max}-w_{\min}}{2^b-1},\quad z=\text{round}\big(-w_{\min}/s\big),\quad q=\text{round}(w/s)+z,\quad \hat w=s(q-z)
$$

Handles skewed ranges (e.g. post-ReLU activations) without wasting half the grid.

## **15.3 Weight memory**

$$
\text{bytes}=N\cdot\frac{\text{bits}}{8}
$$

7B: fp16 14 GB, int8 7 GB, int4 3.5 GB.

## **15.4 Block-wise scales**

One outlier ruins a whole tensor's scale. So use one scale per block of $g$ weights (e.g. 64 or 128). Overhead per weight:

$$
\text{bits/weight}=b+\frac{16}{g}
$$

Example: 4-bit, $g=64$ → 4.25 bits (fp16 scale per block).

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 15.1 Absmax | int8 weight/activation schemes such as LLM.int8(). |
| 15.2 Affine | Activations with skewed ranges; classic integer inference. |
| 15.3 Weight memory | Deciding which GPU a model fits on. |
| 15.4 Block scales | GGUF / GPTQ / AWQ / QLoRA-style 4-bit formats. |

## **Code (NumPy)**

```python
import numpy as np
rng = np.random.default_rng(0)

def absmax_quant(w, bits=8):                                        # 15.1
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(w).max() / qmax
    return np.round(w / s).astype(int), s
w = np.array([0.1, -0.5, 1.0])
q, s = absmax_quant(w)
assert list(q) == [13, -64, 127] and np.abs(q * s - w).max() <= s / 2 + 1e-12

def affine_quant(w, bits=8):                                        # 15.2
    s = (w.max() - w.min()) / (2 ** bits - 1)
    z = int(np.round(-w.min() / s))
    return np.round(w / s).astype(int) + z, s, z
a = np.array([0.0, 0.2, 5.9, 6.0])                                  # post-ReLU style range
qa, sa, za = affine_quant(a)
assert np.abs(sa * (qa - za) - a).max() <= sa

mem_gb = lambda N, bits: N * bits / 8 / 1e9                         # 15.3
assert (mem_gb(7e9, 16), mem_gb(7e9, 8), mem_gb(7e9, 4)) == (14.0, 7.0, 3.5)

# 15.4 one outlier wrecks a per-tensor scale; per-block scales contain the damage
w = rng.normal(size=4096); w[7] = 60.0
def err(w, g):
    blocks = w.reshape(-1, g); out = []
    for blk in blocks:
        qb, sb = absmax_quant(blk, 4); out.append(qb * sb)
    return np.abs(np.concatenate(out) - w).mean()
assert err(w, 64) < err(w, 4096)
print("bits/weight at b=4, g=64:", 4 + 16 / 64)
```

## **Sources**
- Jacob et al. 2018, *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (arXiv 1712.05877)
- Dettmers et al. 2022, *LLM.int8()* (arXiv 2208.07339)
- Dettmers et al. 2023, *QLoRA* (arXiv 2305.14314)
