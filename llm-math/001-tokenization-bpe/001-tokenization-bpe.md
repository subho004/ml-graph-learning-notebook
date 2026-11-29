# llm-math 1

# **Tokenization and Byte-Pair Encoding (BPE)**

A model never sees characters. It sees integer ids from a fixed vocabulary. BPE builds that vocabulary by repeatedly merging the most frequent adjacent pair of symbols. *Ref: Sennrich et al. 2016.*

---

## **1.1 The merge rule**

Start with single characters (or bytes). Count every adjacent pair $(a,b)$ in the corpus:

$$
(a^*,b^*) = \arg\max_{(a,b)} \text{count}(a,b)
$$

Replace every occurrence with a new symbol $ab$, add it to the vocabulary, repeat.

Example: corpus `low low low lower` → pair (`l`,`o`) is most frequent → merge to `lo`; then (`lo`,`w`) → `low`. Common words end up as one token, rare words split into pieces.

## **1.2 Vocabulary size**

$$
|V| = |V_{\text{base}}| + \#\text{merges}
$$

Byte-level BPE has a base of 256, so no input is ever out of vocabulary. Bigger $|V|$ means shorter sequences but a bigger embedding table and output layer ($|V|\cdot d$ each).

## **1.3 Autoregressive factorization**

Once text is tokens $x_1..x_n$, the model defines the probability of the whole sequence as a product of next-token probabilities:

$$
P(x_1,\dots,x_n)=\prod_{t=1}^{n} P(x_t \mid x_{<t})
$$

This is why training is "predict the next token" and why generation is a loop.

**Takeaway:** tokenization sets sequence length, cost, and why models stumble on spelling and arithmetic (digits and letters are grouped arbitrarily).

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 1.1 Merge rule | Training the tokenizer. At inference the learned merges are replayed in the same order. |
| 1.2 Vocab size | Sizes the embedding table and the output layer. GPT-2: 256 bytes + 50,000 merges + 1 end-of-text = 50,257. |
| 1.3 Factorization | The whole training objective of a decoder-only model. |

## **Code (NumPy / Python)**

```python
import numpy as np
from collections import Counter

# 1.1 one BPE training step on a toy corpus
def merge_most_frequent(words):
    pairs = Counter((w[i], w[i + 1]) for w in words for i in range(len(w) - 1))
    best = max(pairs, key=pairs.get)
    merged = []
    for w in words:
        out, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                out.append(w[i] + w[i + 1]); i += 2
            else:
                out.append(w[i]); i += 1
        merged.append(tuple(out))
    return best, merged

words = [tuple("low"), tuple("lower"), tuple("lowest")]
pair1, words = merge_most_frequent(words)
pair2, words = merge_most_frequent(words)
assert pair1 == ("l", "o") and pair2 == ("lo", "w")
print(words[1])  # ('low', 'e', 'r')

# 1.2 vocabulary size
assert 256 + 50_000 + 1 == 50_257

# 1.3 sequence log-probability = sum of log next-token probabilities
p = np.array([0.5, 0.25, 0.8])
assert np.isclose(np.log(p).sum(), np.log(0.1))
```

## **Sources**
- Sennrich, Haddow & Birch 2016, *Neural Machine Translation of Rare Words with Subword Units* (arXiv 1508.07909)
- Radford et al. 2019, *Language Models are Unsupervised Multitask Learners* (GPT-2, byte-level BPE)
