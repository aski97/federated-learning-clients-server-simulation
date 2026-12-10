# Federated Aggregation Algorithms

This repository provides a Python implementation of several server-side aggregation algorithms for Federated Learning (FL). These algorithms define the strategy used by the central server to aggregate updates from multiple clients and produce a new global model.

All algorithms are implemented as classes inheriting from the abstract base class `AggregationAlgorithm` and are designed to be used in a modular fashion.

## Core Concepts: Aggregation

Most algorithms operate on a set of client models (or "weights") provided after local training. We define two key terms:

1.  **Global Model ($x_t$):** The state of the global model on the server at the beginning of aggregation round $t$.
2.  **Client Models ($x_{i,K}^t$):** The model weights from client $i$ after it has performed $K$ local training steps (starting from $x_t$).
3.  **Weighted Average ($x_{\text{avg}}^t$):** The weighted average of all client models, typically weighted by the number of training samples ($n_i$) on each client.
    $$
    x_{\text{avg}}^t = \sum_{i \in S} \frac{n_i}{N} x_{i,K}^t \quad \text{where } N = \sum_{i \in S} n_i
    $$
4.  **Pseudo-Gradient ($\Delta_t$):** The core concept used by all adaptive optimizers. It represents the aggregated update (or the average direction) computed by the clients.
    $$
    \Delta_t = x_{\text{avg}}^t - x_t
    $$
5.  **Non-trainable arrays:** statistics such as the BatchNormalization moving mean and variance are not parameters:
    the server optimizers (`FedMiddleAvg`, `FedAvgMomentum`, `FedAdam`, `FedYogi`, `FedAdagrad`) apply their step
    only to trainable arrays and set the statistics to the weighted average of the clients, as FedAvg does (a
    momentum or adaptive step could push a variance below zero). Before the first round the server tells the
    algorithm which arrays are trainable (`AggregationAlgorithm.trainable_arrays`), from its model.

## Implemented Algorithms

### 1. FedAvg (Federated Averaging)

* **Class:** `FedAvg`
* **Description:** This is the standard, canonical Federated Learning algorithm. The new global model ($x_{t+1}$) is simply set to be the weighted average of all client models.
* **Formula:**
    $$
    x_{t+1} = x_{\text{avg}}^t = \sum_{i \in S} \frac{n_i}{N} x_{i,K}^t
    $$
* **Source:** McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & y Arcas, B. A. (2017). "Communication-Efficient Learning of Deep Networks from Decentralized Data." *AISTATS*.

### 2. FedSGD (Federated SGD)

* **Class:** `FedSGD`
* **Description:** An alternative to FedAvg where each client computes $g_i^t = \nabla F_i(x_t)$, the average gradient of its loss over **all** its local data at the received global model, **without local training** (McMahan et al. 2017, sec. 2). The server averages these gradients and applies a single SGD step. The client behaviour is requested automatically by the server (`client_config()` → `LocalUpdate.GRADIENT`); the client `epochs` are ignored. Non-trainable arrays (e.g. BatchNormalization statistics) have no gradient and are averaged from the client models.
* **Formula:**
    1.  Compute average gradient: $g_t = \sum_{i \in S} \frac{n_i}{N} g_i^t$
    2.  Update global model: $x_{t+1} = x_t - \eta g_t$
        (where $\eta$ is the server-side learning rate)

### 3. FedMiddleAvg

* **Class:** `FedMiddleAvg`
* **Description:** A custom aggregation strategy. It first computes the standard `FedAvg` result ($x_{\text{avg}}^t$) and then takes the arithmetic mean of that result and the previous global model ($x_t$). This acts as a "damped" update, moving the global model only halfway towards the new FedAvg position. It is FedOpt (Reddi et al. 2021, Alg. 1) with server SGD and server learning rate 0.5.
* **Formula:**
    $$
    x_{t+1} = \frac{x_{\text{avg}}^t + x_t}{2}
    $$

### 4. FedAvgMomentum (Server-Side Momentum)

* **Class:** `FedAvgMomentum`
* **Description:** FedAvgM (Hsu, Qi, Brown 2019, sec. 4.2): momentum on the server applied to the aggregated updates ($\Delta_t$). The momentum accumulates past updates (no $(1-\beta)$ damping), which helps stabilize training and accelerate convergence.
* **Formula:**
    1.  Compute pseudo-gradient: $\Delta_t = x_{\text{avg}}^t - x_t$
    2.  Update momentum: $m_t = \beta m_{t-1} + \Delta_t$
    3.  Update global model: $x_{t+1} = x_t + \eta m_t$
        (defaults: $\beta = 0.9$, server learning rate $\eta = 1$ as in Hsu et al.; with $\beta = 0$ it is exactly FedAvg)
* **Source:** Hsu, T.-M. H., Qi, H., & Brown, M. (2019). "Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification." *arXiv:1909.06335*.

---

## Adaptive Federated Optimization Algorithms

The following algorithms (`FedAdagrad`, `FedYogi`, `FedAdam`) are based on the paper **"ADAPTIVE FEDERATED OPTIMIZATION"**. They implement server-side adaptive optimizers by treating the aggregated pseudo-gradient $\Delta_t$ as the gradient input for an Adam-like update rule.

* **Source:** Reddi, S., Charles, Z., Zaheer, M., Garrett, Z., Rush, K., Konecny, J., ... & McMahan, H. B. (2021). "Adaptive Federated Optimization." *ICLR 2021*, Algorithm 2 and Algorithm 5 (example-weighted $\Delta_t$). The same server rule is used by FedAda² (NeurIPS 2025).

All three algorithms share the same update for the 1st moment (momentum) $m_t$ and the same final update step, differing only in how they compute the 2nd moment $v_t$. As in the paper there is **no bias correction**.

**Common Steps:**
1.  **Pseudo-gradient:** $\Delta_t = \sum_i \frac{n_i}{n}(x_i^t - x_t)$
2.  **Compute 1st Moment:** $m_t = \beta_1 m_{t-1} + (1 - \beta_1)\Delta_t$
3.  **Final Model Update:** $x_{t+1} = x_t + \eta \frac{m_t}{\sqrt{v_t} + \tau}$, with $v_{-1} = \tau^2$

$\tau$ controls the degree of adaptivity: parameters whose updates are much smaller than $\tau$ take proportionally small steps, instead of steps of size $\approx\eta$ whatever their update. Defaults from the paper: $\tau = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.99$; server learning rate $\eta = 10^{-2}$ (FedAdam/FedYogi) and $10^{-1}$ (FedAdagrad, with $\beta_1 = 0$). The server learning rate must be tuned (paper, Table 8).

### 5. FedAdagrad

* **Class:** `FedAdagrad`
* **Description:** Adapts the Adagrad optimization rule to the server. It accumulates the sum of squares of past pseudo-gradients. This causes the learning rate to monotonically decrease for parameters with large or frequent updates.
* **2nd Moment ($v_t$) Formula:**
    $$
    v_t = v_{t-1} + \Delta_t^2
    $$

### 6. FedAdam

* **Class:** `FedAdam`
* **Description:** Adapts the Adam optimization rule to the server. It maintains an *exponentially moving average* of both the pseudo-gradient (1st moment $m_t$) and its squared values (2nd moment $v_t$).
* **2nd Moment ($v_t$) Formula:**
    $$
    v_t = \beta_2 v_{t-1} + (1 - \beta_2)\Delta_t^2
    $$
### 7. FedYogi

* **Class:** `FedYogi`
* **Description:** A variant of FedAdam proposed in the same paper. It uses a different update rule for $v_t$ that controls its growth more effectively, which can help prevent the variance estimate from becoming too large and improve stability.
* **2nd Moment ($v_t$) Formula:**
    $$
    v_t = v_{t-1} - (1 - \beta_2) \cdot \text{sign}(v_{t-1} - \Delta_t^2) \cdot \Delta_t^2
    $$

---

## Robust Aggregation Algorithms

These algorithms are designed to be resilient to outlier clients, such as those sending corrupted or malicious (Byzantine) updates.

### 8. FedMedian

* **Class:** `FedMedian`
* **Description:** A robust aggregation algorithm that computes the **element-wise median** of client model weights instead of the mean. The median is a robust statistic, making the aggregation step highly resilient to a fraction of outlier clients.
* **Formula:**
    $$
    x_{t+1}[j] = \text{Median}\left( x_{1,K}^t[j], x_{2,K}^t[j], \ldots, x_{|S|,K}^t[j] \right)
    $$
    (where $j$ indexes an individual parameter in the model)

### 9. FedTrimmedMean

* **Class:** `FedTrimmedMean`
* **Description:** Coordinate-wise **trimmed mean** of the client models (Yin et al. 2018, the same paper as the median). For every parameter, the largest and smallest `trim_fraction` of the client values are discarded and the remaining ones are averaged. It tolerates up to `trim_fraction` of corrupted clients and, with good clients, is less noisy than the median. Unweighted.
* **Formula:** with $k = \lfloor \beta |S| \rfloor$ and $x_{(1)}^t[j] \le \dots \le x_{(|S|)}^t[j]$ the sorted client values,
    $$
    x_{t+1}[j] = \frac{1}{|S| - 2k} \sum_{i=k+1}^{|S|-k} x_{(i)}^t[j]
    $$
* **Source:** Yin, D., Chen, Y., Ramchandran, K., & Bartlett, P. (2018). "Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates." *ICML*.

---

## Personalized Federated Learning (PFL) Algorithms

These algorithms aim to create models that are personalized for each client's local data, rather than a single "one-size-fits-all" global model.

### 10. FedRep

* **Class:** `FedRep`
* **Description:** Implements Federated Representation Learning (Collins et al. 2021, Algorithm 1). The model is split into a shared **"base"** (representation) and a personal **"head"** (classifier). Each client **keeps its own head across rounds**; the server only aggregates the base.
* **Per round, on each client** (requested automatically by the server through `client_config()`):
    1.  Load the received base, keep the personal head (first round: the head of the initial global model).
    2.  Train the head for `head_epochs` with the base fixed (default 10, as in the paper).
    3.  Train the base for `base_epochs` with the head fixed (default 5; the paper uses 1 or 5).
        Each of the two phases starts from a fresh client optimizer.
    4.  Send **only the base** to the server.
* **Server:** $x_{\text{base}}^{t+1} = \sum_{i \in S} \frac{n_i}{N} x_{i, \text{base}}^t$
* **Evaluation:** the federated evaluation of each client uses the new base with its personal head.
* **Note:** `n_head_arrays` counts **weight arrays** from the end of `model.get_weights()` (Dense = 2: kernel and bias; BatchNormalization = 4), not Keras layers. The client `epochs` are replaced by `head_epochs + base_epochs`.
* **Source:** Collins, L., Hassani, H., Mokhtari, A., & Shakkottai, S. (2021). "Exploiting Shared Representations for Personalized Federated Learning." *ICML*.

---

## Notes on Client-Side Optimization

While this repository focuses on *server-side* aggregation, the choice of the *client-side* optimizer is equally critical.

1.  **Recommended: Standard SGD**
    * The vast majority of FL algorithms, including the original **FedAvg**, assume clients perform their local training using standard **Stochastic Gradient Descent (SGD)**.
    * This is lightweight, computationally cheap, and its (mostly) stateless nature works well with the "averaging" paradigm.

2.  **Client optimizer state is reset every round**
    * `FederatedClient` restores the optimizer state it had right after creation (moments, accumulators, step counter, learning rate, loss scale) at the start of every local training, as TFF does by re-creating the client optimizer each round. With a learning-rate schedule, the schedule restarts each round.

3.  **Caution: Client-Side Adaptive Optimizers (e.g., Adam)**
    * It is generally **not recommended** to use stateful, adaptive optimizers like **Adam**, **RMSProp**, or **Adagrad** on the clients *when using FedAvg*.
    * **Reason:** These optimizers maintain internal states (e.g., 1st and 2nd moment vectors $m$ and $v$ for Adam). When the server performs `FedAvg`, it averages the *model weights* ($x_i$) but not the *optimizer states*.
    * When a client receives the new global model ($x_{t+1}$), its local optimizer state is now "out of sync" with the new weights, leading to instability and poor convergence.
    * **The Solution:** This problem is the entire motivation for the **Adaptive Federated Optimization** algorithms (`FedAdam`, `FedYogi`). They **move the adaptive logic to the server**, allowing clients to remain simple (using SGD) while the global model benefits from adaptive updates.

4.  **For Non-IID Data: FedProx or SCAFFOLD**
    * If you are dealing with significant data heterogeneity (non-IID data), the main challenge is "client drift," where local models diverge too far from the global consensus.
    * **`FedProx`:** This is a client-side modification. The client still uses SGD, but adds a **proximal term** to its local loss function. This term penalizes the local model for moving too far from the global model it started with, effectively limiting client drift.
    * **`SCAFFOLD`:** This is a more advanced (and stateful) algorithm that modifies both the client and server to correct for client drift using control variates. The client optimizer is still based on SGD.

---

## References

1.  Reddi, S., et al. (2020). **"Adaptive Federated Optimization."**
    * *Link:* [https://arxiv.org/pdf/2003.00295](https://arxiv.org/pdf/2003.00295)
2.  McMahan, H. B., et al. (2017). **"Communication-Efficient Learning of Deep Networks from Decentralized Data."**
    * *Link:* [http://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf](http://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf)
3.  Collins, L., et al. (2021). **"Exploiting Shared Representations for Personalized Federated Learning."**
    * *Link:* [http://proceedings.mlr.press/v139/collins21a/collins21a.pdf](http://proceedings.mlr.press/v139/collins21a/collins21a.pdf)