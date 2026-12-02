# Universal Representation & SAE Findings — Independent Agent Handoff Brief

**Project:** PlatonicScope (`/home/aureal/Projects/PlatonicScope`)  
**Updated:** 2026-12-01  
**Purpose:** Self-contained technical handoff summarizing everything established about **universal SAE representations**, our **new full-atlas blinded taxonomy (`N = 8,081`)**, ready-to-use files/masks/scripts, known failure modes, and high-leverage independent research directions another agent can build on directly.

---

## 1. The Frozen Universal SAE Backbone (Exact Specs)

- **Source Model & Layer:** `unsloth/gemma-3-4b-it` (ungated mirror of `google/gemma-3-4b-it`), **Layer 22** residual stream (`d = 2,560`, post-block `resid_post`).
- **Frozen SAE:** `google/gemma-scope-2-4b-it`, `resid_post/layer_22_width_16k_l0_medium` (`16,384` JumpReLU latents).
  - **Gate 0 Verified:** `mean L0 = 62.86` (nominal `60`), `R² = 0.7732`, `14,150` live features, **`8,081` strictly active features** (`|F_active|`, firing in held-out `test_eval`).
- **Target Models Validated So Far (Zero SAE Retraining):**
  - `Gemma-3-12B-IT` (`L28`, cross-scale)
  - `Qwen/Qwen2.5-7B-Instruct` (`L22`, cross-family)
  - `unsloth/Meta-Llama-3.1-8B-Instruct` (`L26`, cross-family)
  - `thinkingmachines/Inkling-2-Mini` (`26.4B` looped MoE, 128 experts / 8 active, layers 6–17 looped 3×: `L5`, `L17_P1/P2/P3`, `L22`).
- **Alignment Corpus:** `results/corpus_manifest.json` — `1,200` docs across `6` domains (`encyclopedic`, `code`, `math`, `dialogue`, `fiction`, `multilingual`), `76,787` exact cross-tokenizer character-end anchors (skipping token index `< 8`), strict document-disjoint splits (`train_align: 540`, `val_select: 120`, `val_calib: 120`, `annot_pool: 180`, `test_fold_A: 120`, `test_fold_B: 120`).

---

## 2. Core Established Findings on Universal SAE Representations

### A. Linear Transplantation (`M3_Ridge` + JumpReLU Threshold Recalibration)
- Closed-form full-width **Ridge regression** ($h_A \approx \mu_A + (h_B - \mu_B) W$) fitted on ~540 aligned docs + per-feature JumpReLU threshold recalibration on `val_calib` beats Orthogonal Procrustes (`M1_FullOrtho`) on every target and captures **>99% of a nonlinear residual MLP (`M4_ResMLP`)**:
  - `Gemma-3-12B L28`: `r_within = 0.629` (vs. `0.569` Ortho; `0.631` MLP)
  - `Qwen2.5-7B L22`: `r_within = 0.575` (vs. `0.523` Ortho; `0.580` MLP; `AP_pre: 0.405 → 0.453`)
  - `Llama-3.1-8B L26`: `r_within = 0.524` (vs. `0.468` Ortho; `0.528` MLP; `AP_pre: 0.338 → 0.391`)
- **2×2+Disagreement Concept Atlas (`8,081` active features):**
  - **`Q_Universal`:** `4,298` (`53.2%`) — $r \ge 0.45$ on Gemma-12B, Qwen-7B, and Llama-8B.
  - **`Q_Partial`:** `2,916` (`36.1%`) · **`Q_Uncertain`:** `678` (`8.4%`) · **`Q_LocalNone`:** `112` (`1.4%`) · **`Q_CrossDisagree`:** `58` (`0.7%`) · **`Q_GemmaOnly`:** `16` (`0.2%`) · **`Q_ScaleSplit`:** `3` (`0.04%`).
- **Cross-family consistency (`PS-H2` PASS):** Independent cross-fold Spearman rank correlation between Qwen `fold_A` and Llama `fold_B` is `0.7314` / `0.7277` (full **`0.9096`**), holding across all 4 firing-prevalence quartiles (`0.56 → 0.61 → 0.74 → 0.89`).
- **Exact Target Readout Directions:** Because the map is linear, every universal feature $j$ immediately defines an exact closed-form linear readout vector inside any target model: $v_j = W_{\text{fwd}} w_{\text{enc}, j}$.

### B. New Full-Atlas Blinded Taxonomy & Held-Out Fidelity Audit (`N = 8,081`)
We labeled **all 8,081 active features** using `claude-haiku-5-5` Batch API (`8,081 / 8,081` succeeded, `0` errors), **strictly blinded** to both PlatonicScope transfer scores/quadrants and Neuronpedia's existing explanations (filling **796 features** that had no Neuronpedia label). Each feature received 5 peak + 3 mid/boundary-quantile activating windows from Neuronpedia's S3 activation dump + top positive/negative output-logit tokens (`pos_str`/`neg_str`), while **10 activating windows per feature were strictly held out**.

#### 1. Label Quality Is Verified Out-of-Sample (`n = 200`, Unseen Raw Snippets vs. Decoys)
- Stripped all activation highlights (`[[...]]`) and evaluated detection on 4 unseen positives + 4 random decoys per feature (`results/atlas_label_audit.json`):
  - **Haiku 5.5 overall:** **`79.8%` balanced accuracy** (`80.9%` on `Q_Universal`), **`73.5%` F1**, **`91.1%` precision**.
  - **Head-to-head paired vs. Neuronpedia (`n = 180`):** Haiku 5.5 beats Neuronpedia by **`+3.47 pp` balanced accuracy** (`95% CI [+0.35, +6.25]`), **`+5.44 pp` F1** (`[+0.56, +10.10]`), and **`+9.38 pp` precision** (`91.0%` vs. `81.6%`).
  - **Monotonic monosemanticity calibration:** `Mono 1` (`63.8%` Bal Acc / `61.7%` Prec) → `Mono 2` (`74.3%` / `83.0%`) → `Mono 3` (`81.8%` / `95.0%`) → **`Mono 4` (`84.4%` Bal Acc / `97.8%` Precision!)**.

#### 2. Cross-Family Transfer Is a Label-Free Monosemanticity Filter
- Blinded monosemanticity strongly predicts cross-family transfer **inside every firing-prevalence quartile** (eliminating prevalence confounding):
  - Global Spearman $\rho(\text{mono}, \min(r_{\text{Qwen}}, r_{\text{Llama}})) = +0.193$ ($p = 2.3 \times 10^{-63}$).
  - Prevalence quartiles **Q1→Q4:** $\rho = +0.212, +0.272, +0.343, +0.359$ (all $p < 10^{-19}$).
  - `unclear_polysemantic` (`n = 251`) collapses to **`26.3%` universal** (`OR = 0.303`, $p = 2.0 \times 10^{-18}$).
- **Interpretation:** True linguistic/world structure is forced on every independently trained LLM, whereas SAE superposition collisions and initialization artifacts are model-specific and fail to transfer.

#### 3. The Platonic Hierarchy: Formal/Structural Circuits Converge More Tightly Than Long-Tail Facts & Safety
| Abstraction Tier (`N = 8,081`) | Count (`% Atlas`) | `% Q_Universal` | Odds Ratio (`p`) | Median Cross-Family `r` | Mean Mono |
|---|---:|---:|---:|---:|---:|
| `multilingual` | `191` (`2.4%`) | **`72.8%`** | `2.40` (`2.6e-8`) | **`0.701`** | `2.29` |
| `code_math_formal` | `370` (`4.6%`) | **`71.3%`** | `2.27` (`3.5e-13`) | **`0.644`** | `3.25` |
| `syntax_format` | `1,155` (`14.3%`) | **`66.2%`** | `1.88` (`4.2e-22`) | **`0.607`** | `3.08` |
| `token_surface` | `1,759` (`21.8%`) | `57.5%` | `1.25` (`4.5e-5`) | `0.553` | `2.81` |
| `discourse_pragmatic` | `685` (`8.5%`) | `55.9%` | `1.13` (`0.14`) | `0.536` | `3.10` |
| `semantic_concept` *(1,498 univ)* | `3,279` (`40.6%`) | `45.7%` | `0.60` (`1.0e-28`) | `0.459` | `3.15` |
| `entity_concrete` | `391` (`4.8%`) | `43.7%` | `0.67` (`1.4e-4`) | `0.455` | `3.11` |
| `unclear_polysemantic` | `251` (`3.1%`) | **`26.3%`** | **`0.30`** (`2.0e-18`) | **`0.311`** | `1.22` |

- **By Semantic Domain (Top vs. Bottom Universality):** `fiction_narrative` (`66.6%`), `multilingual` (`65.4%`), `math_logic` (`61.2%`), `code` (`57.4%`) vs. `everyday_physical` (`45.8%`), `finance_law_politics` (`39.0%`), `science_medicine` (`38.4%`).
- **By Sub-Cluster (54 named sub-clusters):**
  - *Most universal:* Non-English verb stems (`84.8%`), Loop indexing (`78.4%`), Equations & LaTeX (`75.4%`), Historical years/dates (`75.0%`), Dialogue punctuation (`72.4%`).
  - *Least universal:* **Assistant refusals of harmful requests (`32.1%`, `n = 53`)**, National/country references (`34.3%`), Companies & government authority (`34.6%`), Medical symptoms (`24.1%`).
- **Post-Training & Tokenizer Forensics (Zero Labels Needed):**
  - `Q_CrossDisagree` (`55/58` Qwen-high/Llama-low) isolates 1-digit (`Gemma/Qwen`) vs. 3-digit (`Llama`) number tokenization (e.g., `#2948` *"Second-to-last digit of 18xx years"*).
  - `Q_GemmaOnly` (`16` features) isolates post-training scars—including **`#646` (*"Jailbreak persona setup and roleplay prompts"*, $r_{12\text{B}} = 0.71$ vs. Qwen `0.03` / Llama `0.16`**, previously mislabeled on Neuronpedia as *"imaginative descriptive language"*), `#14448` (*`"At its core"` summary phrasing*), and `#7881` (*open-weights terminology*).
- **Layer 22 Computational Mechanism Split:**
  - `next_token_logit`: **`59.3%`** (`4,794` features, `52.2%` universal, `mono = 2.92`)
  - `both` (input trigger + output logit agree): **`28.2%`** (`2,283` features, **`57.3%` universal**, **`mono = 3.33`** — highest quality & transfer!)
  - `input_pattern` only: **`12.4%`** (`1,004` features, `48.3%` universal, `mono = 2.49`).

### C. Semantic Reading vs. Causal Writing Asymmetry
- **Reading is genuinely semantic (not lexical overlap):** On 10 token-disjoint adversarial paraphrase-vs-word-overlap foil suites, transplanted Ridge features hit **`0.878` AUROC (Qwen)**, **`0.800` (Llama)**, and **`0.922` (Inkling L5)** vs. `0.822` native Gemma-4B (`6/10` hitting `1.00`).
- **Naive single-layer Reverse-Ridge writing failed (`0%` lift):** Single-feature fixed `0.20 * RMS` injection on Qwen/Llama was too weak, while `0.25 * RMS` on Gemma overdosed due to outlier channels (`RMS = 38,558`, `PR = 4.7`).
- **How 2026 literature shows to fix steering (see `/home/aureal/AiLiterature`):**
  - Use **multi-feature concept-cluster centroids** + $\ell_2$-normalized strength sweeps (`arXiv:2608.05164`, achieved `71.0%` cross-architecture win rate on $\ge 1.7\text{B}$ models),
  - Gate steering **per-token** rather than uniformly every token (`CLABS`, `arXiv:2611.18274`),
  - Target **`Mono = 4` + `mechanism == "both"`** features and constrain JSD drift from valid text (`arXiv:2611.01378`).

### D. Looped MoEs & Fast Residual Gap-Filling (`Delta-SAE`)
- On `Inkling-2-Mini` (`26.4B` MoE, layers 6–17 looped 3×), `Q_Universal` alignment climbs monotonically across loop passes (`0.470 → 0.538 → 0.622`) while rotating geometrically on Pass 3 (Pass-1 zero-shot retention drops `88.8% → 55.2%`); surface numerals fade as discourse/policy circuits emerge (refusal `#572`: `0.00 → 0.62 → 0.78`).
- **Grafted Universal + Delta-SAE:** Reconstructing Inkling L22 from frozen `Univ4k` recovers `75.6%` live cross-entropy (`0s` training). Training a tiny `2,048`-feature TopK residual `Delta_2k` on the unexplained residual `h - h_univ` takes **4.7 seconds** on 1 GPU and jumps recovery to **`86.6%` (`ΔCE = +0.667`, `KL = 0.696`)**, beating a matched-cost from-scratch `Scratch_2k` (`84.2%`, `+0.786` nats) while preserving 4,298 labeled features.

### E. Cross-Family Latent Communication (`SparseNeuralese v0.3` Lessons)
- **What worked:** RMS-clamped Layer-0 adapter + Qwen `r=16` LoRA trained strictly on Gemma packets reads unseen Llama packets zero-shot at **`47.3%` Raw / `35.7%` PMI 16-way retrieval** (`95.2%` retention, matching adapted 8-keyword English) and `27.7%` blinded `topic_match` (vs. `0.0%` shuffled).
- **What bottlenecked `v0.3`:** (1) `16k` width blurs arbitrary long-tail proper nouns (`PlayStation → Xbox`, `Ireland → South Africa`), directly explained by `entity_concrete` being only `43.7%` universal; (2) raw activation top-`m` let ubiquitous syntax features crowd out rare concepts (fix: **`SAE-IDF` rarity weighting**, `arXiv:2610.19636`); (3) zeroing `≤ 20` features failed concept erasure (`62.5%` vs. `62.5%`) due to co-activating redundancy (fix: zero whole labeled sub-clusters/domains).

---

## 3. Ready-to-Use Assets & File Inventory

All paths below are under `/home/aureal/Projects/PlatonicScope/`:

| Asset | Path | Contents / How to Use |
|---|---|---|
| **Full 8,081 Blinded Labels** | `results/atlas_concept_labels.json` | Every active feature (`0..16383` subset): `quadrant`, `r_scale`, `r_qwen`, `r_llama`, `prev`, `label`, `summary`, `abstraction`, `domain`, `mechanism`, `monosemanticity`, `neuronpedia_baseline`, `pos_tokens`, `neg_tokens`. |
| **Taxonomy & 54 Sub-Clusters** | `results/atlas_taxonomy_analysis.json` | Enrichment tables, prevalence-quartile stats, 54 named sub-clusters (`subclusters`), and `feature_subclusters` (`fid -> subcluster name`) for all 8,081 features. |
| **Held-Out Detection Audit** | `results/atlas_label_audit.json` | 200-feature strictly unseen detection accuracy/F1/precision (Haiku 5.5 vs. Neuronpedia + Mono 1–4 calibration). |
| **Curated v0.4 Feature Masks + IDF** | `sparse_neuralese/data/v04_universal_masks.json` | Ready-to-load index arrays: `q_univ_ids` (`4,298`), `pruned_m3_ids` (`3,087`, `Mono ≥ 3` no noise/formatting), `pruned_sem_ids` (`1,989`, no surface/syntax), `pruned_m4_ids` (`1,432`, `97.8%` precision), plus `idf_by_fid` and `meta_compact`. |
| **Alignment Corpus** | `results/corpus_manifest.json` | `{"docs": [...]}` — 1,200 6-domain docs with strict splits (`train_align`, `val_select`, `val_calib`, `annot_pool`, `test_fold_A/B`). |
| **Per-Feature Transfer Scores** | `results/scores_M3_T_{scale,qwen,llama}.npz` | Exact per-feature `r_within`, `ap_pre`, `f1`, `prev` for all 16,384 features. |
| **Reusable Core Helpers** | `sparse_neuralese/run_sparse_neuralese.py` | Battle-tested `JumpReLUSAE.from_hf`, `align_pair_docs`, `extract_anchors_for_model` *(returns `(X, splits, doc_ids)` — note order!)*, `fit_ridge_select`, `apply_linear_map`, `calibrate_thresholds`, `paired_bootstrap`. |
| **Interactive Atlas Viewer** | `viewer/index.html` + `viewer/atlas_data.json` | Static browser app with all 8,081 labels/clusters baked in (`python3 viewer/serve.py` → `http://127.0.0.1:8765`). |
| **2026 Literature Corpus** | `/home/aureal/AiLiterature/` | `2,009` full-text Markdown papers (`catalog.json`), including `2608.05164`, `2610.19636`, `2607.14103`, `2611.18274`, `2611.01378`, `2611.33182`, `2611.34278`, `2611.34758`, `2603.04426`, `2603.05805`. |

---

## 4. Independent Directions Another Agent Can Fork Directly

Each of these builds cleanly on the frozen universal representation backbone *without* duplicating the Mixture-of-Models Neuralese track currently in progress:

1. **Base → Post-Trained / RLVR Model Diffing ("What Does Reasoning RL Actually Build?")**
   - Map a base model + its SFT + its RLVR/GRPO sibling (e.g., Qwen2.5-Base vs. Instruct vs. Math/R1-Distill, or DeepSeek/Llama variants) into the 8,081 labeled coordinates + train a 5-second `Delta_2k` residual SAE on the difference (`h_rl - h_base`, upgraded with `Delta-Crosscoder` loss from `2603.04426`).
   - Quantify by abstraction tier (`code_math_formal`, `discourse_pragmatic`, `Assistant refusals`) exactly which universal circuits RL amplifies vs. which brand-new non-universal circuits it invents.

2. **Label-Free "Platonic Pruning" & Cross-Family Stability Law (`2611.33182` Fusion)**
   - Combine our cross-family transfer $r$ with **neighbor crowding** (mean cosine of decoder column to its 10 nearest neighbors, `arXiv:2611.33182`) on Gemma Scope 2 `16k / 65k / 262k`.
   - Test whether a single cheap formula (`transfer_r + neighbor_crowding`) predicts `Mono ≥ 4` and held-out detection accuracy at AUROC > 0.85 with **zero LLM auto-interp cost**, enabling instant pruning of massive 262k/1M SAEs.

3. **Universal Side-by-Side Circuit Tracing ("Why Model A Solves It and Model B Fails")**
   - Take math/coding problems where Qwen2.5-7B succeeds and Llama-3.1-8B fails (or vice versa).
   - Project both models' layer trajectories into the exact same `pruned_m4` (`1,432` concepts at `97.8%` precision) basis, spot the exact step where their concept trajectories diverge, and run **linear attribution patching** onto $v_j = W_{\text{fwd}} w_{\text{enc}, j}$ to identify the native attention heads/MLPs responsible.

4. **Cracking Active Cross-Family Steering (`PS-H4` v2)**
   - Directly test why single-layer Reverse-Ridge failed by contrasting:
     - Single feature vs. **54-subcluster centroid** (`arXiv:2608.05164`),
     - `mechanism == "both"` vs. `input_pattern` (both at `Mono = 4`),
     - Fixed RMS vs. $\ell_2$-normalized strength sweeps + **CLABS per-token trajectory gating** (`arXiv:2611.18274`).

5. **Scaling the Universal Backbone to `65k / 262k` Width & Frontier Giants (70B+ / MoEs)**
   - Swap `layer_22_width_16k_l0_medium` for Gemma Scope 2 `65k`/`262k` (or `gemma-scope-2-27b-it`) to test whether `entity_concrete` universality (`43.7%` at 16k) jumps once proper nouns stop colliding in superposition—and transplant onto a 70B+ or MoE frontier model with a 5-second `Delta_2k` gap-filler.

6. **Cross-Model Safety & Backdoor Monitoring ("Universal Concept Firewall")**
   - Exploit our finding that pretraining concepts transfer (`53–85%`) while post-training refusals/jailbreaks diverge (`32.1%` / Gemma-only `#646`): build a lightweight real-time safety & fine-tuning backdoor monitor combining universal readout probes + `Delta_2k` residual anomaly detection (inspired by `2611.34758` $J^{++}$-lens and `2611.34278`).

---

## 5. Practical Pitfalls Learned the Hard Way (Save Hours!)
- **Always pass `logits_to_keep=1`** when extracting hidden states from `Gemma-3-4B-IT` (its 262k vocab otherwise wastes ~3.2 GB/batch computing unused logits and OOMs 24 GB GPUs).
- **Check `extract_anchors_for_model` return order:** It returns `(X, splits, doc_ids)`—NOT `(X, doc_ids, splits)`.
- **Never calibrate steering doses with raw Gemma-3-4B L22 RMS:** Gemma L22 has outlier channels (`RMS = 38,558`, `PR = 4.7`) that instantly destroy fluency; normalize steering vectors by $\ell_2$ norm or median non-outlier channel scale instead.
- **Always run a `Solo_LoRA` control AND a `Shuffled_Packet` causal audit (`2607.26773`)** on any downstream adapter/reader experiment—otherwise task-adaptation LoRA gains look like latent communication gains.
- **Use `corpus_manifest.json["docs"]`** (top-level JSON is a dict with keys `seed`, `n_docs`, `docs`; splits are `train_align`, `val_select`, `val_calib`, `annot_pool`, `test_fold_A`, `test_fold_B`).
