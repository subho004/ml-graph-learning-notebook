# llm-math 17

# **RLHF: Reward Models and PPO**

*Refs: Christiano 2017, Ouyang 2022, Schulman 2017, Shao 2024 (GRPO).*

---

## **17.1 Reward model (Bradley-Terry)**

From human comparisons (chosen $y_w$ over rejected $y_l$):

$$
P(y_w\succ y_l)=\sigma\big(r(x,y_w)-r(x,y_l)\big),\qquad \mathcal L=-\mathbb E\log\sigma\big(r_w-r_l\big)
$$

Only the **difference** of rewards matters.

## **17.2 KL-regularized objective**

$$
\max_\pi\ \mathbb E_{y\sim\pi}\big[r(x,y)\big]-\beta\,D_{KL}\big(\pi\Vert\pi_{ref}\big)
$$

The KL leash stops the policy from drifting into gibberish that exploits the reward model.

## **17.3 PPO clipped objective**

$$
\rho_t=\frac{\pi_\theta(a_t|s_t)}{\pi_{old}(a_t|s_t)},\qquad L=\mathbb E\Big[\min\big(\rho_tA_t,\ \text{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\big)\Big]
$$

The clip ($\epsilon\approx0.2$) removes the incentive to move the policy far in one update.

## **17.4 Generalized advantage estimation**

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}
$$

$\lambda$ trades bias against variance ($\lambda=0$: one-step TD, $\lambda=1$: Monte Carlo).

## **17.5 Group-relative advantage (GRPO)**

Sample $G$ answers per prompt, score them, and standardize within the group:

$$
A_i=\frac{r_i-\text{mean}(r_{1..G})}{\text{std}(r_{1..G})}
$$

No value network needed, which removes a model's worth of memory.

---

## **Where an LLM uses it**

| Formula | Where it shows up |
|---|---|
| 17.1 Reward model | Trained from human preference pairs before RL. |
| 17.2 KL objective | The RL stage of InstructGPT-style pipelines. |
| 17.3 PPO clip | The policy update inside RLHF. |
| 17.4 GAE | Advantage estimates for PPO. |
| 17.5 Group-relative | GRPO, used for reasoning-model RL without a value network. |

## **Code (NumPy)**

```python
import numpy as np
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# 17.1 Bradley-Terry loss
bt_loss = lambda r_w, r_l: -np.log(sigmoid(r_w - r_l))
assert bt_loss(2.0, 0.0) < bt_loss(0.0, 0.0) < bt_loss(0.0, 2.0)
assert np.isclose(bt_loss(1.0, 1.0), np.log(2))

# 17.2 per-sample KL-penalised reward
def shaped_reward(r, logp_pi, logp_ref, beta=0.1): return r - beta * (logp_pi - logp_ref)

# 17.3 PPO clipped objective (per token)
def ppo_obj(logp_new, logp_old, A, eps=0.2):
    rho = np.exp(logp_new - logp_old)
    return np.minimum(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)
assert ppo_obj(np.log(2.0), 0.0, A=1.0) == 1.2          # ratio 2 is clipped to 1.2
assert ppo_obj(np.log(2.0), 0.0, A=-1.0) == -2.0        # but a bad move is not rescued

# 17.4 generalized advantage estimation
def gae(r, V, gamma=1.0, lam=0.95):
    T = len(r); A = np.zeros(T); last = 0.0
    for t in reversed(range(T)):
        delta = r[t] + gamma * (V[t + 1] if t + 1 < T else 0.0) - V[t]
        last = delta + gamma * lam * last; A[t] = last
    return A
r, V = np.array([0.0, 0.0, 1.0]), np.array([0.2, 0.4, 0.6])
mc = np.array([1.0, 1.0, 1.0]) - V                       # Monte-Carlo advantage (return 1)
assert np.allclose(gae(r, V, lam=1.0), mc)               # lambda=1 recovers Monte Carlo
td = r + np.append(V[1:], 0) - V
assert np.allclose(gae(r, V, lam=0.0), td)               # lambda=0 is one-step TD

# 17.5 group-relative advantage
rewards = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.0])
A = (rewards - rewards.mean()) / rewards.std()
assert abs(A.mean()) < 1e-12 and np.isclose(A.std(), 1.0)
```

## **Sources**
- Christiano et al. 2017, *Deep RL from Human Preferences* (arXiv 1706.03741)
- Schulman et al. 2017, *PPO* (arXiv 1707.06347); Schulman et al. 2015, *GAE* (arXiv 1506.02438)
- Ouyang et al. 2022, *InstructGPT* (arXiv 2203.02155)
- Shao et al. 2024, *DeepSeekMath* (GRPO, arXiv 2402.03300)
