# Preregistration: Telescoping Universal Concept Genealogy (2019–2026)

**Date:** 2026-12-01  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Compute Budget:** 1 Colab G4 (96 GB NVIDIA RTX PRO 6000 Blackwell, ~35–45 min) + Haiku 5.5 Batch API (~$0.50 for post-Gemma-3 universal `Delta_2k` features).

---

## 1. Scientific Goal
Trace the historical origin, phylogenetic lineage, and post-training emergence of **8,081 pre-labeled universal concepts** across **seven years of open-weight LLMs (2019–2026)**, while explicitly closing the **2025 Gemma-3 Horizon Blind Spot** via an orthogonal **Layer-1 `Frontier Delta_2k` Residual SAE** grafted onto a post-Gemma-3 reasoning model (`Qwen3-8B`) and cross-validated across distinct 2025–2026 families (`Olmo-3-7B-Think`, `DeepSeek-R1-Distill-Llama-8B`, `Qwen3.5-9B`, `Gemma-4-E4B-it`).

---

## 2. Scale-Controlled 2019–2026 Roster (20 Ungated Open-Weight Models)
Scale is held approximately fixed at **6B–9B** from 2021 onward (with `GPT-2 XL 1.5B` as the 2019 pre-modern anchor), and **4 matched Base → Post-Trained / Reasoning chains** are embedded to decouple *Era (Pretraining)* from *Post-Training (RLHF / SFT / RLVR)*:

| # | Release | Model ID (All Verified Ungated on HF) | Family | Params | Regime |
|---:|---|---|---|---:|---|
| 1 | 2019-11 | `openai-community/gpt2-xl` | GPT-2 | 1.5B | Base (Early anchor) |
| 2 | 2021-06 | `EleutherAI/gpt-j-6b` | GPT-J | 6.0B | Base (The Pile) |
| 3 | 2022-05 | `facebook/opt-6.7b` | OPT | 6.7B | Base |
| 4 | 2023-02 | `EleutherAI/pythia-6.9b-deduped` | Pythia | 6.9B | Base |
| 5 | 2023-07 | `NousResearch/Llama-2-7b-hf` | Llama-2 | 7.0B | Base *(Pair 1A)* |
| 6 | 2023-07 | `NousResearch/Llama-2-7b-chat-hf` | Llama-2 | 7.0B | RLHF Chat *(Pair 1B)* |
| 7 | 2023-12 | `unsloth/mistral-7b-instruct-v0.2` | Mistral | 7.2B | Instruct |
| 8 | 2024-04 | `unsloth/llama-3-8b` | Llama-3 | 8.0B | Base *(Triple 2A)* |
| 9 | 2024-07 | `unsloth/Meta-Llama-3.1-8B-Instruct` | Llama-3 | 8.0B | Instruct *(Triple 2B)* |
| 10 | 2024-07 | `unsloth/gemma-2-9b-it` | Gemma-2 | 9.2B | Instruct |
| 11 | 2024-09 | `Qwen/Qwen2.5-7B` | Qwen2.5 | 7.6B | Base *(Triple 3A)* |
| 12 | 2024-09 | `Qwen/Qwen2.5-7B-Instruct` | Qwen2.5 | 7.6B | Instruct *(Triple 3B)* |
| 13 | 2025-01 | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | Qwen2.5→R1 | 7.6B | Reasoning Distill *(Triple 3C)* |
| 14 | 2025-01 | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | Llama-3→R1 | 8.0B | Reasoning Distill *(Triple 2C)* |
| 15 | 2025-04 | `Qwen/Qwen3-8B-Base` | Qwen3 | 8.2B | Base *(Pair 4A)* |
| 16 | 2025-04 | `Qwen/Qwen3-8B` | Qwen3 | 8.2B | Hybrid Think *(Pair 4B, Layer-1 Anchor)* |
| 17 | 2025-11 | `allenai/Olmo-3-7B-Instruct` | OLMo-3 | 7.0B | Open-Science Instruct *(Pair 5A)* |
| 18 | 2025-11 | `allenai/Olmo-3-7B-Think` | OLMo-3 | 7.0B | Open-Science RLVR Think *(Pair 5B)* |
| 19 | 2026-02 | `Qwen/Qwen3.5-9B` | Qwen3.5 | 9.0B | 2026 Hybrid-Attention Frontier |
| 20 | 2026-03 | `google/gemma-4-E4B-it` | Gemma-4 | ~8B | 2026 Gemma-4 Frontier |

*(Reference Source Backbone: `unsloth/gemma-3-4b-it` L22 + `google/gemma-scope-2-4b-it` 16k `l0_medium`, strictly frozen.)*

---

## 3. Experimental Protocol & Controls

### Stage 0 — Cross-Tokenizer Anchor Audit & Layer Selection (Per Model)
- Use the locked `results/corpus_manifest.json` (1,200 docs across 6 domains; strict document-disjoint splits: `train_align=540`, `val_select=120`, `val_calib=120`, `annot_pool=180`, `test_fold_A=120`, `test_fold_B=120`).
- For each model $m$, compute exact character-end cross-tokenizer anchors against Gemma-3-4B (skipping token index `< 8`). Log mean anchor retention per domain as a Gate 0 audit (flag any domain `< 50%` retention).
- Select each model's optimal middle layer $\ell^*(m)$ strictly on `val_select` by maximizing within-doc linear CKA against Gemma-3-4B L22 across 6 candidate depths (`45%, 55%, 62%, 68%, 75%, 82%` of depth).

### Stage 1 — Layer-0 Backbone Genealogy (`8,081` Pre-Labeled Concepts)
- Fit full-width closed-form Ridge `M3_Ridge` ($h_m \to h_{\text{Gemma-3-4B L22}}$) on `train_align` (selecting $\lambda$ on `val_select`), recalibrate JumpReLU thresholds on `val_calib`, and evaluate **within-doc centered Pearson $r_{\text{within}}$** and **threshold-free `AP_pre`** for all `8,081` active features on held-out `test_eval` (`test_fold_A + test_fold_B`, 240 docs).
- Also compute **bidirectional Domain Dark Matter** ($1 - R^2$ of $h_{\text{Gemma}} \to h_m$ on `test_eval`) across all 6 domains to measure how much target representation lies outside Gemma-3-4B's linear span.
- Record **Concept Birth Date** for each feature $j$ (earliest model where $r_{\text{within}}(m, j) \ge 0.45$, plus smoothed birth curves by the 8 Haiku-5.5 abstraction tiers, 12 domains, and 54 sub-clusters).
- Compute **Phylogenetic Distance Matrix** (pairwise Spearman distance $1 - \rho$ across the 8,081 feature `r_within` vectors, and across the `1,432` `Mono ≥ 4` features separately to control for noise/tokenizer artifacts).

### Stage 2 — Layer-1 Horizon Extension (`Frontier Delta_2k` Post-Gemma-3 Residual SAE)
To eliminate the 2025 Gemma-3 blind spot:
- On **`Qwen/Qwen3-8B`** (post-Gemma-3 reasoning model), reconstruct $h_{\text{Qwen3}}$ linearly from frozen Gemma-3-4B `Q_Universal` activations on `train_align`, take the strictly orthogonal unexplained residual $h_{\text{resid}} = h_{\text{Qwen3}} - \hat{h}_{\text{univ}}$, and train a `2,048`-feature TopK (`k = 32`) **Residual `Delta_2k` SAE** on `train_align` (~5 seconds on G4).
- Fit closed-form Ridge maps from **every other model $m$ in the 20-model timeline** into $h_{\text{resid}}(\text{Qwen3-8B})$ on `train_align` and compute per-feature `r_within` across all `2,048` `Delta_2k` latents on `test_eval`.
- Identify **Post-Gemma-3 Universal Innovations**: `Delta_2k` latents with $r_{\text{within}} \ge 0.40$ on **at least 2 distinct non-Qwen 2025–2026 architectures** (e.g., `Olmo-3-7B-Think`, `DeepSeek-R1-Distill-Llama-8B`, `Gemma-4-E4B-it`) AND mean $r_{\text{within}} \le 0.25$ on pre-2024 base models (`gpt2-xl`, `gpt-j-6b`, `opt-6.7b`, `pythia-6.9b`).
- Extract top activating contexts from `annot_pool` (disjoint!) for all discovered Post-Gemma-3 Universal `Delta_2k` features and label them blinded via `claude-haiku-5-5` Batch API.

---

## 4. Preregistered Hypotheses

- **`CG-H1` (Monotonic Historical Convergence at Fixed 6B–9B Scale):** Across base/instruct models from 2021 (`GPT-J-6B`) → 2026 (`Qwen3.5-9B` / `Gemma-4-E4B-it`) holding parameter scale roughly constant (6B–9B), median `Q_Universal` `r_within` correlates positively with release year (Spearman $\rho \ge 0.70$, $p < 0.005$).
- **`CG-H2` (Staged Concept Phylogeny — Syntax Before Semantics Before Assistant/Safety):** Across the 8 blinded abstraction tiers, `syntax_format` and `token_surface` reach $\ge 50\%$ of their 2025 alignment earlier (lower median birth year) than `code_math_formal` and `multilingual`, which in turn emerge earlier than `discourse_pragmatic` / `Assistant refusals` (significant ordering across eras, paired bootstrap $p < 0.01$).
- **`CG-H3` (Post-Training Signature Across Matched Base → Instruct/Think Pairs):** Across the 4+ matched Base → Post-Trained pairs (`Llama-2`, `Llama-3`, `Qwen2.5`, `Qwen3`, plus `Olmo-3 Instruct → Think`), post-training produces a significantly larger `r_within` jump on `dialogue_assistant` / `discourse_pragmatic` / `Assistant refusals` features than on `syntax_format` or `fiction_narrative` features (paired $p < 0.01$).
- **`CG-H4` (Cross-Family Reasoning Distillation Convergence — R1-Distill-Qwen vs. R1-Distill-Llama):** Distilling the same DeepSeek-R1 reasoning traces into two distinct base families (`Qwen2.5-7B` and `Llama-3-8B`) produces positively correlated per-feature shift vectors $\Delta r_{\text{Qwen}} = r_{\text{R1-Qwen}} - r_{\text{Qwen-Base}}$ and $\Delta r_{\text{Llama}} = r_{\text{R1-Llama}} - r_{\text{Llama-Base}}$ across the 8,081 concepts (Spearman $\rho \ge 0.25$, $p < 10^{-10}$), enriched in `code_math_formal` and `discourse_pragmatic`.
- **`CG-H5` (Non-Empty Post-Gemma-3 Universal Horizon in `Delta_2k`):** The orthogonal `Qwen3-8B` `Delta_2k` residual SAE discovers $\ge 50$ post-Gemma-3 universal features ($r \ge 0.40$ in $\ge 2$ non-Qwen 2025–2026 families) whose cross-model alignment is significantly higher in 2025–2026 models than in 2019–2023 models (paired $p < 0.001$).

---

## 5. Pre-Execution Codex (`gpt-6.2-sol`) Audit Addendum (Locked Prior to Run)
Following adversarial pre-execution review, the following controls are locked into `run_concept_genealogy.py`:
1. **Single Frozen Common-Anchor Intersection:** All 22+1 models are evaluated on the exact same shared `(doc_id, char_end)` anchor intersection (keeping the last byte token for multi-byte UTF-8 spans) on identical raw text (no chat templates).
2. **Exact True-Parent Lineages (Expanded to 22 Models):** Added `unsloth/Meta-Llama-3.1-8B` (exact parent of `Llama-3.1-8B-Instruct` and `R1-Distill-Llama-8B`), `Qwen/Qwen2.5-Math-7B` (exact parent of `R1-Distill-Qwen-7B`), and `allenai/Olmo-3-1025-7B` (shared base parent of sibling branches `Olmo-3-7B-Instruct` and `Olmo-3-7B-Think`).
3. **Fixed-Depth Sensitivity Control:** Every model is evaluated at BOTH `val_select` CKA-selected layer $\ell^*(m)$ AND fixed `65%` relative depth.
4. **Zero-Leakage Full-Gemma `CG-H5`:** `Qwen3-8B` is residualized against **full dense Gemma-3-4B L22** (not only the SAE decoder); `TopKDeltaSAE` is trained on `train_align` and checkpoint-selected on `val_select`; post-Gemma-3 universal features are **discovered strictly on `test_fold_A`** and **confirmed strictly out-of-sample on `test_fold_B`**; `CG-H4` is also cross-fold verified (`Fold A` Qwen shift vs. `Fold B` Llama shift).
