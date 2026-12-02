# PREREG_PLATONIC_SCOPE (v0.2 — LOCKED POST-CODEX AUDIT)

**Project:** PlatonicScope — Transplanting Gemma Scope 2 Across Model Families & Scales to Map Which SAE Concepts Converge  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Revision History:**
- `v0.1`: Initial draft audited by Codex (`gpt-6.2-sol`, verdict `REVISE TO v0.2`).
- `v0.2` (this locked spec): Resolves all 5 Codex structural catches — (1) within-document centered correlation (`r_within`) as primary local-transfer estimand + within-document shuffle & doc-mean nulls; (2) separate `val_select` vs `val_calib` splits, full-width semi-orthogonal Procrustes (`M1_FullOrtho`), explicit source-recolored Whitened Procrustes (`M2`), normalized-MSE Ridge (`M3`), frozen-skip ResMLP (`M4`), and pre-activation AP; (3) cross-fold `Spearman ρ(r_qwen(fold_A), r_llama(fold_B))` for `PS-H2` + honest transfer-pattern quadrant labels including `Q_CrossDisagree`; (4) disjoint `annot_pool` documents for non-circular `PS-H3` packets + common-support matching; (5) native-first Gemma-4B steering gate & paired controls for `PS-H4`, plus explicit `PS-H5` held-out $A \to B$ unexplained-variance & residual-PR estimators.

---

## 1. Models & Frozen Source SAE (All Public, `gated=False`)

| Role | Hugging Face Repo | Layers | Hidden Dim | Candidate Layers (`val_select` CKA) |
|---|---|---:|---:|---|
| **Source (`A`)** | `unsloth/gemma-3-4b-it` | 34 | 2,560 | Fixed **`L22`** (`65%` depth) |
| **Frozen SAE** | `google/gemma-scope-2-4b-it` (`resid_post/layer_22_width_16k_l0_medium`) | — | `16,384` latents | JumpReLU (`params.safetensors`, nominal `L0 ≈ 60`) |
| **Target `T_scale`** | `unsloth/gemma-3-12b-it` | 48 | 3,840 | `L24, L26, L28, L30, L31, L32, L34, L36` |
| **Target `T_qwen`** | `Qwen/Qwen2.5-7B-Instruct` | 28 | 3,584 | `L12, L14, L16, L18, L20, L22, L24` |
| **Target `T_llama`** | `unsloth/Meta-Llama-3.1-8B-Instruct` | 32 | 4,096 | `L14, L16, L18, L20, L22, L24, L26` |

**Exact Gemma Scope 2 JumpReLU Equations (FP32, verified from HF `params.safetensors`):**
$$\text{pre\_acts} = x W_{\text{enc}} + b_{\text{enc}}, \qquad z = \mathbf{1}[\text{pre\_acts} > \theta] \odot \max(0, \text{pre\_acts}), \qquad \hat{x} = z W_{\text{dec}} + b_{\text{dec}}$$
- **Preflight Gate 0 (Source SAE Sanity, `val_select`):** Verify hook parity on `model.model.language_model.layers[22]` output in FP32: mean $L_0 \in [35, 100]$ and variance explained $R^2 = 1 - \frac{\sum \|x - \hat{x}\|_2^2}{\sum \|x - \bar{x}\|_2^2} \ge 0.70$. **HARD STOP** if Gate 0 fails.
- **Tokenizer Transparency:** `unsloth/gemma-3-4b-it` and `unsloth/gemma-3-12b-it` share byte-identical `tokenizer.json` (SHA-256 `4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795`), whereas Qwen2.5 and Llama 3.1 use distinct BPE tokenizers. Report anchor retention and native feature-fire retention by domain & boundary type on common anchors vs. all Gemma anchors.

---

## 2. Multi-Domain Corpus & Strict 5-Way Document-Disjoint Splits

**Corpus (`1,200` deduplicated documents, `200` per domain across `6` domains, `300–1,400` chars per doc, fixed seed `42`):**
1. `encyclopedic` (FineWeb-Edu / Wikipedia)
2. `code` (Python source code / programming instruction)
3. `math` (GSM8K / math solutions)
4. `dialogue` (multi-turn assistant Q&A)
5. `fiction` (narrative prose)
6. `multilingual` (Spanish, French, German, Japanese, Chinese passages)

**Strict Document-Disjoint Splits (stratified equally across all 6 domains, zero doc overlap):**
- `train_align` (`540` docs, `90`/domain): fit all translators (`M0..M4`) and reverse maps ($A \to B$).
- `val_select` (`120` docs, `20`/domain): select target layer $\ell^*$ (by **within-document linear CKA** + `PR` audit), Ridge $\lambda$, and ResMLP early stopping.
- `val_calib` (`120` docs, `20`/domain): strictly separate calibration split for JumpReLU threshold recalibration $\theta'_j$.
- `test_eval` (`240` docs, `40`/domain): strictly held-out evaluation split, partitioned into two balanced disjoint half-folds **`test_fold_A` (`120` docs)** and **`test_fold_B` (`120` docs)** for independent cross-fold `PS-H2` verification.
- `annot_pool` (`180` docs, `30`/domain): strictly disjoint source-only document pool for building non-circular `PS-H3` feature annotation packets (at most 1 positive snippet per document + weak/non-firing foil contexts).

**Exact Cross-Tokenizer Character-End Anchor Alignment:**
- Using `return_offsets_mapping=True` (`add_special_tokens=True`) on all 4 fast tokenizers, retain character end offsets `c` that are **exact non-empty token ends in all 4 tokenizers simultaneously**, strictly excluding any position with token index `< 8` in any model (removes BOS/position-0 sinks).
- Cap at `64` evenly spaced aligned anchors per document (`~30k–34k` train anchors, `~7k` per val split, `~14k` test anchors). Log per-domain anchor retention and native Gemma feature-fire retention vs. unfiltered Gemma tokens.

---

## 3. Translators & Calibration Contract (Frozen Gemma Scope 2 SAE)

All translators map row activations $h_B \in \mathbb{R}^{d_B} \to \hat{h}_A \in \mathbb{R}^{d_A}$ (training means $\mu_B, \mu_A$ subtracted before mapping and $\mu_A$ restored before feeding into the frozen Gemma Scope 2 SAE):

1. **`M0_WithinDocNull` (Topic-preserving null):** Randomly permute anchor order *strictly within each document* on `train_align` (and separately evaluate a held-out **document-mean baseline** $\hat{h}_A(x, c) = \bar{\hat{h}}_A(x)$) to prove local token-level transfer exceeds document-topic prediction!
2. **`M1_FullOrtho` (Primary *Atlas-Alignment* baseline):** Full-width rectangular semi-orthogonal Procrustes solving $\max_{Q^\top Q = I_{d_A}} \text{tr}(Q^\top X_{B,c}^\top X_{A,c})$ via SVD of $X_{B,c}^\top X_{A,c} = U \Sigma V^\top \Rightarrow Q = U V^\top \in \mathbb{R}^{d_B \times d_A}$, with global Frobenius scale $s = \|X_{A,c}\|_F / \|X_{B,c} Q\|_F$ (`M1_256PC` also reported as sensitivity).
3. **`M2_WhitenedProcrustes` (*Plato's Imprint* upgrade, explicit source recoloring):** Rank $r = 256$ (and full-rank) SVD of centered $X_{B,c}, X_{A,c}$; covariance-eigenvalue damping $\gamma_B = 0.01 \cdot \text{mean}(\Sigma_B^2)$, $\gamma_A = 0.01 \cdot \text{mean}(\Sigma_A^2)$; sphere both sides by $\alpha = 0.5$, solve orthogonal $R$, and **recolor back into native Gemma-3-4B geometry** via $M = s \, V_B (\Sigma_B^2 + \gamma_B I)^{-\alpha/2} R (\Sigma_A^2 + \gamma_A I)^{+\alpha/2} V_A^\top$ before restoring $\mu_A$.
4. **`M3_Ridge` (Exact Normalized-MSE Linear Map):** Solves $\min_W \frac{1}{n}\|X_{B,c} W - X_{A,c}\|_F^2 + \lambda \|W\|_F^2$ via SVD in FP64 with $\lambda \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100\}$ selected on `val_select` MSE.
5. **`M4_ResMLP` (Lightweight Nonlinear Translator):** Frozen Ridge skip path + zero-initialized residual 2-layer GELU MLP (`d_B -> 2048 -> d_A`, no LayerNorm that destroys norm magnitude; instead RMS-scaled input `x / rms_B`, dropout `0.1`, AdamW `lr=1e-3`, seed `42`, early stopping on `val_select` MSE).
6. **JumpReLU Threshold Calibration (`val_calib` only, applied identically to all methods):**
   - Report BOTH **Raw native $\theta_j$** AND **Recalibrated $\theta'_j$**.
   - For features with `≥ 10` native fires across `≥ 3` distinct documents on `val_calib`, set $\theta'_j = \max(0, \text{quantile}_{1 - p_j}(\widehat{\text{pre\_acts}}_j))$ where $p_j$ is native `val_calib` firing rate (strict `>` tie rule). For lower-support features, apply a single globally calibrated positive threshold scale $c^*$ matching global `val_calib` $L_0$. Log calibration coverage, unattainable rates, and document-level $L_0$ distributions.

---

## 4. Primary Estimands, Atlas Rules & Hypotheses

### 4.1 Local-Transfer Primary Score (`test_eval`)
- **Primary local-transfer score (`r_within`):** For every feature $j$, remove each document's mean from both native $z_j^{(A)}$ and translated $\hat{z}_j^{(B)}$ across that document's aligned anchors, then compute Pearson correlation across all `test_eval` anchors. (Documents with zero variance contribute zero centered deviation; undefined zero-variance predictions yield `NaN` → `Uncertain`, NEVER silently `Q_LocalNone`.)
- **Companion metrics reported alongside `r_within`:** Pooled `r_pooled`, between-document `r_between`, **pre-activation Average Precision (`AP_pre`, threshold-free)** and AP lift over prevalence, `F1`, raw & calibrated `L0`, and held-out residual $R^2$.
- **Active Feature Support $\mathcal{F}_{\text{active}}$:** Native Gemma fires on `≥ 20` anchors across `≥ 5` distinct documents in `test_eval` with non-zero within-document variance (`var_within > 0`).
- **Document-clustered 95% CIs (`B = 2,000`):** Cluster-bootstrap over the `240` `test_eval` documents.

### 4.2 Transfer-Pattern 2×2+Disagreement Atlas (Primary: `M3_Ridge` recalibrated `r_within`; also `M4_ResMLP`)
Define `r_min_cross = min(r_qwen, r_llama)` and `r_max_cross = max(r_qwen, r_llama)`:
- **`Q_Universal`:** `r_scale ≥ 0.45` AND `r_min_cross ≥ 0.45`
- **`Q_GemmaOnly`:** `r_scale ≥ 0.45` AND `r_max_cross ≤ 0.20`
- **`Q_CrossDisagree`:** `max(r_qwen, r_llama) ≥ 0.45` AND `min(r_qwen, r_llama) ≤ 0.20` (explicitly separated!)
- **`Q_ScaleSplit`:** `r_scale ≤ 0.20` AND `r_min_cross ≥ 0.45`
- **`Q_LocalNone`:** `r_scale ≤ 0.20` AND `r_max_cross ≤ 0.20` (finite valid predictions only)
- **`Q_Partial` / `Q_Uncertain`:** All remaining active features.

### 4.3 Confirmatory Hypothesis Rules & Locked Priors (Side-by-Side)
- **`PS-H1` (Transplant Advantage):** Under matched recalibration on `test_eval`, `M3_Ridge` beats full-width `M1_FullOrtho` by $\ge +0.05$ median `r_within` on **every** target (`T_scale`, `T_qwen`, `T_llama`) with document-clustered 95% CIs excluding 0.
- **`PS-H2` (Independent Cross-Fold Cross-Family Agreement):** Cross-fold `Spearman ρ(r_qwen(fold_A), r_llama(fold_B))` and swapped `ρ(r_qwen(fold_B), r_llama(fold_A))` BOTH $\ge 0.65$ across $\mathcal{F}_{\text{active}}$ (plus within-prevalence-stratum agreement reported).
- **`PS-H3` (Non-Circular Taxonomy Divergence, `Q_Universal` vs `Q_GemmaOnly`):** Using `annot_pool`-only packets (max 1 positive/doc + foil contexts) on common-support matched `Q_Universal` vs `Q_GemmaOnly` features (min `n ≥ 30` per cell; otherwise unevaluable), blinded 7-category omnibus test yields Holm-adjusted $p < 0.01$ (+ `n = 80` blind second-rater $\kappa$).
- **`PS-H4` (Native-First Causal Steering):** First verify native steering on `Gemma-3-4B-IT` on disjoint pilot prompts; among native-steerable features, pick up to `20` High-Transfer (`Q_Universal`) vs `20` matched Low-Transfer (`Q_GemmaOnly` — matching scale-transfer status & prevalence!). Map decoder via **Reverse Ridge** ($X_{A,c} R \approx X_{B,c}$, vector $R^\top w_{\text{dec}, j}$; regularized forward inversion as sensitivity), pick one dose per model on pilot prompts in units of $\|\Delta h\| / \sqrt{\mathbb{E}\|h\|^2}$, pair each steered generation against its own unsteered output + norm-matched unrelated mapped decoder on the same concept rubric (incoherent/repetitive outputs = failure), and test whether High beats Low by $\ge +15\text{ pp}$ pooled feature-level lift ($p < 0.01$).
- **`PS-H5` (Executable Per-Domain Unexplained-Variance "Dark Matter"):** Fit reverse Ridge $A \to B$ (`M3_rev`) on `train_align`; on held-out `test_eval` per domain $d$, compute unexplained variance fraction $U_d = \frac{\sum_{i \in d} \|h_{B,i} - \hat{h}_{B,i}\|_2^2}{\sum_{i \in d} \|h_{B,i} - \bar{h}_{B,d}\|_2^2}$ and residual covariance Participation Ratio $\mathrm{PR}(E_{B,d})$ where $E_{B,d}$ is centered per domain.

| Event | Agent Prior (`v0.2` recalibrated) | Codex Prior (`v0.1` baseline) |
|---|---:|---:|
| **`PS-H1`** (Ridge beats full-width Ortho by ≥ +0.05 on all 3 targets) | **0.45** | **0.30** |
| **`PS-H2`** (Cross-fold `Spearman ρ(Qwen, Llama) ≥ 0.65`) | **0.60** | **0.45** |
| **`PS-H3`** (Matched `Q_Universal` vs `Q_GemmaOnly` taxonomy divergence, $p < 0.01$) | **0.65** | **0.45** |
| **`PS-H4`** (Native-first High vs Low causal steering lift ≥ +15 pp, $p < 0.01$) | **0.25** | **0.10** |
