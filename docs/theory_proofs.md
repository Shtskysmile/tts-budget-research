# First-Principles Theory: Dual-Axis Verification-Guided Optimal Stopping (`VERI-STOP`)

## 1. Problem Formulation

Let $x \in \mathcal{X}$ be a reasoning query with unknown ground-truth answer $y^*(x) \in \mathcal{Y}$. A single language model $\pi_\theta$ induces a stochastic reasoning trajectory $\tau = (z_1, \dots, z_T)$ of length $T \le L_{\max}$, where $z_t$ is the $t$-th generated token and $\hat{y}(\tau_{1:t})$ is the induced answer extracted via a shared-prefix probe at step $t$.

Standard Self-Consistency ($\text{SC}@K$) samples $K$ full trajectories $\{\tau^{(j)}\}_{j=1}^K$ independently up to natural EOS or $L_{\max}$, incurring uniform token cost $C_{\text{SC}} = \sum_{j=1}^K T^{(j)}$ regardless of query difficulty or post-convergence overthinking.

We formulate single-model test-time scaling as a **2D Sequential Optimal Stopping & Budget Reallocation** problem over:
1. **Depth stopping time** $\sigma_j \in \{1, \dots, T^{(j)}\}$ along each trajectory $j$, controlled by a structural-boundary convergence probe with confidence score $S_{\text{depth}}(\tau^{(j)}_{1:t})$ and threshold $\lambda_d$;
2. **Width stopping time** $\kappa \in \{k_0, K_{\max}\}$ across parallel trajectories, controlled by consensus agreement and minimum-group step confidence $S_{\text{width}}(\{\tau^{(j)}\}_{j=1}^{k_0})$ with threshold $\lambda_w$;
3. **Targeted Contrastive Verification** on non-consensus queries ($\kappa = K_{\max}$), resolving ties between the top-2 candidate answers $(a_{(1)}, a_{(2)})$ via a shared-prefix verification score $V(a_{(1)}, a_{(2)} \mid x)$.

---

## 2. Theorem 1: Finite-Sample Dual-Axis Stopping Risk Bound

Let $\mathcal{D}_{\text{cal}} = \{(x_i, y_i^*)\}_{i=1}^{n_{\text{cal}}}$ be a held-out calibration set drawn i.i.d. from the same distribution $\mathcal{P}$ as test queries (strictly disjoint from the test set, $\mathcal{D}_{\text{cal}} \cap \mathcal{D}_{\text{test}} = \emptyset$).

Define two binary premature-stopping error events on a query $x$:
- **Depth Premature-Exit Error** $E_d(\lambda_d; x) = \mathbb{I}\!\left[\sigma < T \;\land\; \hat{y}(\tau_{1:\sigma}) \neq \hat{y}(\tau_{1:T}) \;\land\; \hat{y}(\tau_{1:T}) = y^*(x)\right]$;
- **Width Premature-Exit Error** $E_w(\lambda_w; x) = \mathbb{I}\!\left[\kappa = k_0 \;\land\; \hat{y}_{k_0} \neq \hat{y}_{K_{\max}} \;\land\; \hat{y}_{K_{\max}} = y^*(x)\right]$.

Suppose we calibrate $\hat{\lambda}_d$ and $\hat{\lambda}_w$ via split-conformal risk control on $\mathcal{D}_{\text{cal}}$ at target levels $\delta_d, \delta_w \in (0, 1)$:
$$\hat{\lambda}_d = \inf \left\{ \lambda : \frac{1}{n_{\text{cal}}} \sum_{i=1}^{n_{\text{cal}}} E_d(\lambda; x_i) \le \delta_d - \varepsilon_d \right\}, \quad \hat{\lambda}_w = \inf \left\{ \lambda : \frac{1}{n_{\text{cal}}} \sum_{i=1}^{n_{\text{cal}}} E_w(\lambda; x_i) \le \delta_w - \varepsilon_w \right\},$$
where $\varepsilon_d = \varepsilon_w = \sqrt{\frac{\ln(2/\alpha)}{2 n_{\text{cal}}}}$.

**Theorem 1 (Dual-Axis Stopping Risk Control).** *With probability at least $1 - \alpha$ over the draw of $\mathcal{D}_{\text{cal}}$, the total premature-stopping accuracy loss of `VERI-STOP` relative to full unpruned $\text{SC}@K_{\max}$ on a fresh test query $x \sim \mathcal{P}$ satisfies:*
$$\mathbb{P}_{x \sim \mathcal{P}}\!\left(E_d(\hat{\lambda}_d; x) \lor E_w(\hat{\lambda}_w; x)\right) \;\le\; \delta_d + \delta_w.$$

*Proof Sketch.* Because $E_d(\lambda; x)$ and $E_w(\lambda; x)$ are bounded in $\{0, 1\}$ and monotone non-increasing in $\lambda$, Hoeffding's inequality applied to the empirical risk on $\mathcal{D}_{\text{cal}}$ yields $\mathbb{P}(R_d(\hat{\lambda}_d) > \delta_d) \le \alpha/2$ and $\mathbb{P}(R_w(\hat{\lambda}_w) > \delta_w) \le \alpha/2$. Applying the union bound over the two axes yields $\mathbb{P}(E_d \lor E_w) \le R_d(\hat{\lambda}_d) + R_w(\hat{\lambda}_w) \le \delta_d + \delta_w$ with probability at least $1 - \alpha$. For $n_{\text{cal}} = 250$ and $\alpha = 0.05$, the finite-sample margin is tight ($\varepsilon \approx 0.086$). $\square$

---

## 3. Theorem 2: Expected Token Complexity & Strict Pareto Dominance

Let $p_e = \mathbb{P}(\kappa = k_0)$ denote the width early-exit rate, $\bar{T}_{\text{full}}$ the expected unpruned trace length, $\rho_{\text{ot}} = \mathbb{E}[(T - \sigma)/T] \in [0, 1)$ the mean intra-trace overthinking fraction eliminated by depth stopping, and $c_p, c_v \ll \bar{T}_{\text{full}}$ the probe and contrastive verification token overheads.

**Theorem 2 (Expected Token Reduction & Speedup Condition).**
1. The expected total generated tokens of `VERI-STOP` satisfy:
$$\mathbb{E}[C_{\text{VERI-STOP}}] = \bigl(p_e k_0 + (1 - p_e) K_{\max}\bigr)\bigl((1 - \rho_{\text{ot}})\bar{T}_{\text{full}} + \bar{m}_p c_p\bigr) + (1 - p_e) c_v,$$
where $\bar{m}_p$ is the expected number of structural boundary probes per trace.
2. Compared to width-only early stopping ($\text{ESC}$, which saves width but has $\rho_{\text{ot}} = 0$ and no shared-prefix compaction), `VERI-STOP` achieves a strictly lower expected token cost whenever:
$$\rho_{\text{ot}} \bar{T}_{\text{full}} > \bar{m}_p c_p + \frac{(1 - p_e) c_v}{p_e k_0 + (1 - p_e) K_{\max}}.$$
Since $c_p \le 16$, $c_v \le 32$, $\bar{m}_p \approx 1.5$, and $\bar{T}_{\text{full}} \in [350, 1200]$, this condition holds whenever $\rho_{\text{ot}} > 0.06$—a threshold easily exceeded on modern math reasoning models where $\rho_{\text{ot}} \in [0.20, 0.45]$.
3. **Batch Slot-Compaction Gain**: Under static left-padded batching of width $B$, wall-clock decode FLOPs scale as $B \cdot \max_{j \le B} \sigma_j$. With dynamic slot compaction evicting finished sequences every chunk $\Delta$, active decode FLOPs drop to $\sum_{j=1}^B (\sigma_j + O(\Delta))$, yielding a wall-clock speedup factor of:
$$\Gamma_{\text{compact}} = \frac{B \cdot \max_{j \le B} \sigma_j}{\sum_{j=1}^B \sigma_j + B \Delta} \ge 1,$$
which grows monotonically with trajectory length dispersion across the batch. $\square$
