# llm-math 13

# **Inference Cost and the KV Cache**

---

## **13.1 Forward FLOPs per token**

$$
\text{FLOPs}\approx2N
$$

One multiply-add per weight. (Plus an attention term growing with context length.)

## **13.2 KV cache size**

Generating a token reuses the keys and values of all earlier tokens, so they are stored:

$$
\text{bytes}=2\cdot L\cdot n_{kv}\cdot d_{head}\cdot s\cdot b\cdot B
$$

2 = K and V, $L$ layers, $n_{kv}$ KV heads, $s$ sequence length, $b$ bytes per value, $B$ batch size.

Example: $L=32$, $n_{kv}=32$, $d_{head}=128$, $s=4096$, fp16: $2\cdot32\cdot32\cdot128\cdot4096\cdot2\approx2.1$ GB **per sequence**.

## **13.3 Grouped-query / multi-query attention**

Share each K/V head among several query heads: cache shrinks by $n_h/n_{kv}$. MQA uses $n_{kv}=1$; GQA is in between. Small quality cost, big memory and bandwidth win. *Ref: Shazeer 2019.*

## **13.4 Memory-bound decoding**

At batch 1, each token needs all weights read once: $2N$ FLOPs but $N\cdot b$ bytes moved. So

$$
\text{tokens/s}\lesssim\frac{\text{memory bandwidth}}{N\cdot b}
$$

Example: 7B fp16 = 14 GB on a 1 TB/s GPU → at most ~70 tokens/s. Decoding is limited by bandwidth, not compute, which is why batching, quantization and speculative decoding help.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 13.1 $2N$ FLOPs | Estimating prefill cost and throughput. |
| 13.2 KV cache | Capacity planning: how many concurrent sequences fit on a GPU. |
| 13.3 GQA/MQA | LLaMA-2 70B, Mistral, most modern models, to shrink the cache. |
| 13.4 Bandwidth bound | Explains why decode speed tracks memory bandwidth. |

## **Code (NumPy / Python)**

```python
def flops_per_token(N): return 2 * N                                    # 13.1

def kv_bytes(L, n_kv, d_head, s, b=2, B=1):                             # 13.2
    return 2 * L * n_kv * d_head * s * b * B

full = kv_bytes(32, 32, 128, 4096)
assert abs(full / 1e9 - 2.147) < 0.01                                   # ~2.1 GB / sequence
gqa = kv_bytes(32, 8, 128, 4096)                                        # 13.3: 8 KV heads
assert full / gqa == 4

def max_tokens_per_s(N, bytes_per_param, bw_bytes_per_s):               # 13.4
    return bw_bytes_per_s / (N * bytes_per_param)
tps = max_tokens_per_s(7e9, 2, 1e12)
print(f"7B fp16 on 1 TB/s: <= {tps:.0f} tokens/s at batch 1")
assert 65 < tps < 75
# int4 weights -> 4x more tokens/s at the same bandwidth
assert max_tokens_per_s(7e9, 0.5, 1e12) / tps == 4
```

## **Sources**
- Shazeer 2019, *Fast Transformer Decoding* (MQA, arXiv 1911.02150)
- Ainslie et al. 2023, *GQA* (arXiv 2305.13245)
- Kaplan et al. 2020 (arXiv 2001.08361) for the FLOP accounting
