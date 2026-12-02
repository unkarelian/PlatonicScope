# PREREG_PLATONIC_SCOPE (v0.1 — DRAFT FOR ADVERSARIAL AUDIT)

**Project:** PlatonicScope — Transplanting Gemma Scope 2 Across Model Families & Scales to Map Which SAE Concepts Converge  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Date:** 2026-12-01  

---

## 1. Scientific Questions

1. **SAE Transplant Engineering (`PS-H1`):** Can a frozen, pre-labeled **Gemma Scope 2** JumpReLU SAE (`Gemma-3-4B-IT`, Layer 22, `16,384` features, `L0 ≈ 60`) be transplanted zero-label (zero target SAE training) onto 3 target models—**`Gemma-3-12B-IT`** (same family, 3× scale), **`Qwen2.5-7B-Instruct`** (cross-family #1), and **`Llama-3.1-8B-Instruct`** (cross-family #2)—and do **Ridge / Residual-MLP translators + JumpReLU threshold recalibration** significantly outperform plain Orthogonal Procrustes (*Atlas-Alignment* baseline) on held-out feature firing fidelity (`Pearson r`, `PR-AUC`, `F1`, and sparsity `L0` preservation)?
2. **Cross-Family Convergence Agreement (`PS-H2`):** Across all active Gemma Scope 2 features, do **independently trained model families (`Qwen2.5-7B` and `Llama-3.1-8B`) strongly agree on *which* features transfer** (`Spearman ρ(r_qwen, r_llama) ≥ 0.65`)—demonstrating that transferability is an intrinsic property of the concept rather than arbitrary alignment noise?
3. **The 2×2 Platonic Concept Atlas (`PS-H3`):** Partitioning all active features into a **Scale (Gemma 4B → 12B) × Cross-Family (Qwen + Llama)** 2×2 atlas and running **blinded taxonomy classification** on a stratified sample (`n = 240` features), which concept types systematically converge (True Platonic Universals) vs. stay family-bound (Gemma-Family / Tokenizer Idioms) vs. vanish across scale (4B Capacity Artifacts)?
4. **Causal Steering Validity (`PS-H4`):** Do features with **High Firing Transfer** (`r ≥ 0.60` on Qwen & Llama) yield significantly stronger concept-matched **causal steering** in Qwen/Llama (via translated decoder vectors) than frequency-matched **Low Firing Transfer** (`r ≤ 0.20`) features and random decoder controls?
5. **Domain "Dark Matter" Decomposition (`PS-H5`):** Quantify the fraction and effective rank (`PR`) of target residual variance that fails to align with Gemma-3-4B across 6 text domains (`encyclopedic`, `code`, `math`, `dialogue`, `fiction`, `multilingual`).

---

## 2. Models & Frozen Source SAE (All Public, `gated=False`)

| Role | Hugging Face Repo | Layers | Hidden Dim | Candidate Layers (Val CKA Selection) |
|---|---|---:|---:|---|
| **Source (`A`)** | `unsloth/gemma-3-4b-it` | 34 | 2,560 | Fixed **`L22`** (`65%` depth) |
| **Frozen SAE** | `google/gemma-scope-2-4b-it` (`resid_post/layer_22_width_16k_l0_medium`) | — | `16,384` latents | JumpReLU (`L0 ≈ 60`, `params.safetensors`) |
| **Target `T_scale`** | `unsloth/gemma-3-12b-it` | 48 | 3,840 | `L24, L26, L28, L30, L31, L32, L34, L36` |
| **Target `T_qwen`** | `Qwen/Qwen2.5-7B-Instruct` | 28 | 3,584 | `L12, L14, L16, L18, L20, L22, L24` |
| **Target `T_llama`** | `unsloth/Meta-Llama-3.1-8B-Instruct` | 32 | 4,096 | `L14, L16, L18, L20, L22, L24, L26` |

**Exact Gemma Scope 2 JumpReLU forward equations (verified from HF repo):**
- Hook site: post-block residual stream output of `layers[22]` (`model.model.language_model.layers[22]` on Gemma 3; `model.model.layers[l]` on Qwen/Llama).
- $\text{pre\_acts} = x W_{\text{enc}} + b_{\text{enc}}$, $\quad z = \mathbf{1}[\text{pre\_acts} > \theta] \odot \max(0, \text{pre\_acts})$, $\quad \hat{x} = z W_{\text{dec}} + b_{\text{dec}}$.
- **Preflight Gate 0 (Source SAE Sanity):** Verify on `val_calib` that native Gemma-3-4B L22 SAE achieves mean $L_0 \in [35, 100]$ and variance explained $R^2 \ge 0.70$. STOP immediately if hook/math mismatch occurs.

---

## 3. Multi-Domain Corpus, Strict Document-Disjoint Splits & Cross-Tokenizer Anchor Alignment

- **Corpus (`900` documents, `150` per domain across `6` domains, truncated to `≤ 1,200` chars per doc):**
  1. `encyclopedic` (Wikipedia / FineWeb-Edu)
  2. `code` (Python source code / programming tutorials)
  3. `math` (GSM8K / mathematical reasoning explanations)
  4. `dialogue` (multi-turn conversational / Q&A text)
  5. `fiction` (narrative prose / literature)
  6. `multilingual` (non-English passages: Spanish, French, German, Japanese, Chinese)
- **Strict Document-Disjoint Split (stratified equally across all 6 domains):**
  - `train_align`: `540` docs (`60%`, `90`/domain) → fit translators (`M1..M4`) & layer-selection CKA.
  - `val_calib`: `135` docs (`15%`, `22–23`/domain) → select best target layer $\ell^*$ by linear CKA (with `PR ≥ 10` check), select Ridge $\lambda$ / MLP early stopping, and fit per-feature JumpReLU threshold recalibration $\theta'_j$.
  - `test_eval`: `225` docs (`25%`, `37–38`/domain) → **strictly held-out** evaluation for all primary metrics, 2×2 atlas, and blinded feature contexts!
- **Exact Cross-Tokenizer Word-End Anchor Alignment:**
  - Using `return_offsets_mapping=True` on all 4 fast tokenizers, find every character offset `c` that corresponds to an exact **token end** in ALL FOUR tokenizers simultaneously, excluding positions where any model's token index `< 8` (eliminates position-0 BOS / attention-sink artifacts!).
  - Cap at `64` evenly spaced aligned anchors per document (`~34k` train anchors, `~8.5k` val anchors, `~14k` test anchors) so no single long document dominates.
  - **Audit check:** Verify exact substring match `doc[:c]` across all 4 tokenizers and verify `PR ≥ 10` on target layers (and record Gemma L22 PR transparently).

---

## 4. Translators & Controls (Frozen Gemma Scope 2 SAE Throughout)

Every translator maps $h_B(x, c) \in \mathbb{R}^{d_B} \to \hat{h}_A(x, c) \in \mathbb{R}^{d_A}$ on `train_align` only:

1. **`M0_Shuffled` (Null control):** Ridge map trained after permuting document-anchor pairings across `train_align` (must yield median $r \approx 0$, `PR-AUC ≈ base_rate`).
2. **`M1_OrthoProcrustes` (*Atlas-Alignment* baseline):** 256-PC (and full-rank `min(d_A, d_B)`) Orthogonal Procrustes with global Frobenius scale match ($\alpha = 0$). Evaluated with **both** raw Gemma thresholds $\theta$ and recalibrated $\theta'$.
3. **`M2_WhitenedProcrustes` (*Plato's Imprint* upgrade):** Spectrally Whitened Procrustes ($\alpha = 0.5, \gamma = 0.01 \cdot \text{mean}(\Sigma^2)$) with global Frobenius scale match.
4. **`M3_Ridge` (Exact MSE Linear Map):** Closed-form centered ridge regression $\hat{h}_A = \mu_A + (h_B - \mu_B) W_{\text{ridge}}$, with $\lambda \in \{1, 10, 100, 1000, 10000\}$ selected on `val_calib` MSE.
5. **`M4_ResMLP` (Lightweight Nonlinear Translator):** $T(h_B) = \hat{h}_{A,\text{ridge}}(h_B) + \text{MLP}(\text{LayerNorm}(h_B - \mu_B))$ (`hidden = 2048`, GELU, dropout `0.1`, AdamW `lr = 1e-3`, cosine schedule, early stopping on `val_calib` MSE, ~60–90s on GPU).
6. **Per-Feature JumpReLU Threshold Recalibration (`val_calib` only):**
   - For each feature $j$ with $\ge 5$ native fires on `val_calib`, set $\theta'_j$ to the exact empirical $(1 - p_j)$-quantile of translated `pre_acts` on `val_calib` (where $p_j$ is native Gemma-3-4B firing rate on `val_calib`). Features with `< 5` val fires keep native $\theta_j$.

---

## 5. Primary Metrics, 2×2 Atlas Rules & Causal Steering Protocol

### 5.1 Active Feature Filter & Per-Feature Transfer Metrics (`test_eval`)
- **Active Feature Set $\mathcal{F}_{\text{active}}$:** All Gemma Scope 2 features firing on $\ge 15$ distinct anchors AND $\ge 3$ distinct documents in `test_eval` (ensures stable $r_j$ and `AP_j` estimates without single-doc duplicates).
- For every $j \in \mathcal{F}_{\text{active}}$ and every target $B$:
  - **Continuous firing correlation:** Pearson $r_j^{(B)} = \text{corr}(z_j^{(A)}, \hat{z}_j^{(B)})$ on `test_eval` (plus pre-threshold Pearson $r_{\text{pre}, j}^{(B)}$ to separate linear alignment quality from thresholding loss!).
  - **Binary firing detection:** Average Precision (`PR-AUC`, threshold-free!) and `F1` (at recalibrated $\theta'_j$) for predicting $z_j^{(A)} > 0$.
  - **Sparsity preservation:** Mean $L_0$ on `test_eval` before vs. after threshold recalibration.
  - **Document-clustered 95% CIs (`B = 2,000`):** Cluster-bootstrap over the `225` held-out test documents for all translator comparisons (`M4` vs `M3` vs `M2` vs `M1`).

### 5.2 The 2×2 Platonic Concept Atlas (Using Best Linear Translator `M3_Ridge` as Primary; Also Reported for `M4_ResMLP`)
- Define `r_cross(j) = min(r_qwen(j), r_llama(j))` (conservative cross-family universal score: must transfer to **both** Qwen AND Llama!).
- **Quadrants (with preregistered thresholds):**
  - **Q1 — True Platonic Universals:** `r_scale(j) ≥ 0.50` AND `r_cross(j) ≥ 0.50`
  - **Q2 — Gemma-Family / Tokenizer Idioms:** `r_scale(j) ≥ 0.50` AND `max(r_qwen(j), r_llama(j)) ≤ 0.25`
  - **Q3 — Scale-Split Anomalies:** `r_scale(j) ≤ 0.25` AND `r_cross(j) ≥ 0.50`
  - **Q4 — 4B-Specific / Capacity Artifacts:** `r_scale(j) ≤ 0.25` AND `max(r_qwen(j), r_llama(j)) ≤ 0.25`
  *(Intermediate band `(0.25, 0.50)` reported transparently as "Partial Transfer", never forced into extremes.)*

### 5.3 Blinded Concept Taxonomy (`n = 240` features)
- Sample up to `60` features per quadrant (`Q1`, `Q2`, `Q4` + `60` random active features, frequency-matched where possible; plus all `Q3` if non-empty).
- For each sampled feature, assemble its **Top-8 activating `test_eval` snippets** (exact highlighted word-span in `±80` char context, from native Gemma-3-4B activations ONLY — zero target scores or quadrant labels shown!).
- Blinded shuffled classification via `gemini-decision-1` / Gemini into `7` mutually exclusive categories (`token_lexical`, `syntax_format`, `code_math`, `named_entity_concrete`, `abstract_semantic_discourse`, `multilingual_script`, `polysemantic_unclear`) + `n = 80` blind second-rater Cohen's $\kappa$ check.
- Compare category proportions across `Q1` vs `Q2` vs `Q4` via chi-square / Fisher exact tests with Holm correction.

### 5.4 Causal Steering Verification (`n = 40` features, Qwen2.5-7B & Llama-3.1-8B)
- Pick `20` High-Transfer (`Q1`, `r_cross ≥ 0.60`, high blinded interpretability) and `20` frequency-matched Low-Transfer (`Q2`/`Q4`, `max(r_qwen, r_llama) ≤ 0.20`, high blinded interpretability in Gemma-4B) features.
- Map decoder vector $w_{\text{dec}, j} \in \mathbb{R}^{d_A}$ into target space via reverse Ridge map $W_{A \to B}$ (fit on `train_align`, norm-matched to target layer RMS!).
- Steer target generation on `5` neutral prompts/feature (`200` generations per group + `200` random-vector controls + `200` unsteered controls), and blindly judge whether each steered output exhibits the feature's Gemma-derived concept label (binary concept-presence score, shuffled across High / Low / Random / Unsteered!).

---

## 6. Locked Pre-Execution Priors (To Be Finalized With Codex Before GPU Run)

- **`PS-H1` (`M3_Ridge` + recalibrated $\theta'$ beats `M1_OrthoProcrustes` by $\ge +0.05$ median $r$ across all 3 targets):** Agent prior `0.85`
- **`PS-H2` (Cross-family agreement `Spearman ρ(r_qwen, r_llama) ≥ 0.65` on active features):** Agent prior `0.80`
- **`PS-H3` (Significant taxonomy divergence between `Q1` Universals and `Q2` Gemma Idioms, Holm-corrected $p < 0.01$):** Agent prior `0.80`
- **`PS-H4` (High-Transfer features beat Low-Transfer features on blinded causal steering in Qwen/Llama by $\ge +15\text{ pp}$, $p < 0.01$):** Agent prior `0.55`
