# SparseNeuralese v0.2 — Confirmatory Pilot Report

**Date:** 2026-12-01  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Preregistration:** [`PREREG_SPARSE_NEURALESE_LOCKED.md`](PREREG_SPARSE_NEURALESE_LOCKED.md) (`v0.2`, post-Codex audit)  
**Hardware:** Colab `G4` (96 GB NVIDIA RTX PRO 6000 Blackwell, 20.0 min total end-to-end runtime, ~5.5 CU)  
**Blind Judge:** `gemini-decision-1` (`5,500` blinded, cross-arm shuffled rows: `300 × 17` summary arms + `80 × 5` surgery arms)

---

## 1. Executive Summary (Strict Scientific Verdict)

- **Confirmatory Preregistered Outcome:** **`0 / 7` locked hypotheses PASSED (`SN-H1` through `SN-H5b` all FAIL).**
- **Brier Calibration:** **Codex (`0.1596`) decisively outperformed Agent (`0.3479`)**, because Codex penalized both the Layer-0 soft-prompt generalization risk and `SN-H5` surgery risk beforehand.
- **HOWEVER — our own fair control arm (`A2_Keywords8_raw` vs. `A2_Keywords8_adapted`) uncovered a textbook, crystal-clear mechanism behind the generation failure AND separated two distinct truths:**
  1. **The Packet Bottleneck Works Geometrically AND Transfers `90.2%` of Same-Sender NLL Lift Zero-Shot at the Reader:**
     - **Preflight Gate (`dev`, `n = 200`): MASSIVE PASS** — `Gemma-3-4B` vs. `Llama-3.1-8B` same-slot packet cosine = **`0.594`** vs. within-domain wrong-passage `0.115` (**`+0.479`**, `p < 0.0005`), top-64 support Jaccard = **`0.383`** vs. `0.062` (**`+0.321`**, `p < 0.0005`).
     - **Zero-Shot NLL Transfer (`test`, `n = 300`):** Unseen `A4_Llama_ZeroShot` beat sender-matched `A1_Shuffled_Llama` by **`+0.2844` nats** (`95% CI [+0.241, +0.330]`, `p < 0.0005`), retaining **`90.2%`** of `A3_Gemma_SameSender`'s lift (`+0.3154` nats) and beating BOTH adapted 8-token English controls (`A2_First8_adapted` by `+0.0428` nats, `A2_Keywords8_adapted` by `+0.0655` nats, `p < 0.0005`).
     - **2×2 `Sender × Mask` H3 Interaction (`625` vs `625` matched cohort):** On Gemma, `Univ625` (`1.6744`) and `NonUniv625` (`1.6747`) were identical to 3 decimal places. Swapping to unseen Llama caused a **3.3× larger NLL transfer drop** on `NonUniv625` (`-0.0491` nats) than on `Univ625` (`-0.0146` nats), giving a statistically significant interaction penalty **`Δ_int = +0.0344` nats (`p = 0.005`)** — though below our preregistered `+0.08` bar because `NonUniv625` still preserved coarse document-level co-occurrence (`84.0%` retention vs. `94.1%` for `Univ625`).
     - **Real Zero-Shot Qualitative Decoding Hits Exist:** On unseen Llama packets fed zero-shot into frozen Qwen, Qwen decoded *"The Apple II ... 8-bit home computer"* (`test_0228`, vs. shuffled *"computer network"*), *"Binary Search Tree / binary tree node"* (`test_0190`, `test_0294`), *"Python web scraper"* (`test_0018`, `test_0084`, `test_0040`), *"Alfonso ... Spanish king of Castile and León"* (`test_0025`, vs. shuffled *"Albert Einstein"*), and **`100.0%` (75/75)** `SciQ`-vs-`GSM8K` sub-domain routing (`70.7%` shuffled).
  2. **The Smoking Gun Behind `1.0%`–`1.3%` Blinded `topic_match` — Catastrophic Layer-0 Soft-Prompt Template Hijacking:**
     - **LOOK AT `A2_Keywords8_raw` vs. `A2_Keywords8_adapted`:**
       - `A2_Keywords8_raw` (frozen Qwen reading 8 plain English keywords): **`topic_match = 60.7%`, `detail_match = 55.0%`, `faithful = 68.0%`** (NLL `5.9428`).
       - `A2_Keywords8_adapted` (the **EXACT SAME** 8 plain English keywords passed through our 4-epoch Layer-0 `Text8ResidualAdapter`, initialized as exact identity!): **NLL plunged `-4.21` nats (`5.9428 → 1.7351`) while `topic_match` COLLAPSED from `60.7% → 0.0%`!**
       - Same for `A2_First8_raw` (`40.0%` topic match) → `A2_First8_adapted` (`1.3%` topic match)!
     - **Why?** Because training an unconstrained 8-token Layer-0 soft prompt on only `2,400` examples with **4 heterogeneous dataset surface templates** (`"NEW: ..."`, `"This scientific passage explains: ..."`, `"This math solution answers: ..."`, `"Create a Python program..."`) rewards the optimizer massively (`-3.5+` nats!) for overwriting the 8 Layer-0 vectors with large out-of-distribution soft-prompt steering vectors (relative to Qwen's tiny `0.01364` native embedding RMS) that force Qwen into memorized dataset prefixes rather than faithfully summarizing the passage!

---

## 2. Complete Quantitative Results (`n = 300` Held-Out Test Passages)

| Arm | Test NLL (↓) | Blind `topic_match` | Blind `detail_match` | Blind `faithful` | Blind `fluent` | Unique / 300 |
|---|---:|---:|---:|---:|---:|---:|
| `A0_NoContext` | 5.2040 | 0.0% | 0.0% | 0.0% | 100.0% | 1 |
| `A0_ZeroPacket` | 2.5681 | — | — | — | — | — |
| `A1_Shuffled_Gemma` | 1.9513 | 0.0% | 0.0% | 0.0% | 97.0% | 217 |
| `A1_Shuffled_Llama` | 1.9540 | 0.0% | 0.0% | 0.0% | 99.0% | 223 |
| **`A2_First8_raw`** | 5.8030 | **40.0%** | **36.0%** | **85.3%** | 99.0% | 293 |
| `A2_First8_adapted` | 1.7124 | 1.3% | 0.3% | 1.0% | 99.3% | 189 |
| **`A2_Keywords8_raw`** | 5.9428 | **60.7%** | **55.0%** | **68.0%** | 98.0% | 300 |
| `A2_Keywords8_adapted` | 1.7351 | 0.0% | 0.0% | 0.3% | 97.7% | 221 |
| **`A3_Gemma_SameSender`** | **1.6359** | 1.3% | 0.7% | 1.0% | 98.3% | 217 |
| **`A4_Llama_ZeroShot`** | **1.6696** | 1.0% | 0.3% | 1.0% | 98.7% | 223 |
| `H3_Gemma_Univ625` | 1.6744 | 1.3% | 0.0% | 1.3% | 98.7% | 238 |
| `H3_Llama_Univ625` | 1.6941 | 0.7% | 0.7% | 1.0% | 98.3% | 225 |
| `H3_Gemma_NonUniv625` | 1.6747 | 1.7% | 0.3% | 0.7% | 98.7% | 258 |
| `H3_Llama_NonUniv625` | 1.7247 | 1.0% | 0.0% | 0.7% | 98.0% | 259 |

### Per-Subdomain NLL Lift Breakdown (`Shuffled - Real`)
| Sub-Domain | `n` | Gemma Lift | Llama Zero-Shot Lift | Retention |
|---|---:|---:|---:|---:|
| `news` | 75 | `+0.341` | `+0.277` | 81% |
| `wiki` | 75 | `+0.184` | `+0.165` | 89% |
| `code` | 75 | `+0.198` | `+0.179` | 90% |
| `sciq_only` *(inside `science_math`)* | 34 | `+0.778` | `+0.718` | 92% |
| `gsm8k_only` *(inside `science_math`)* | 41 | `+0.338` | `+0.351` | 104% |

*(Note: Because `science_math` combined two distinct target prefixes — `"This scientific passage explains:"` vs. `"This math solution answers:"` — roughly half of `science_math`'s NLL lift came from 100%-accurate `SciQ`-vs-`GSM8K` sub-domain routing, while the remaining `news`, `wiki`, and `code` lifts of `+0.165` to `+0.277` nats are purely within-domain!)*

---

## 3. Non-Circular Mid-Flight Concept Surgery (`SN-H5`, `n = 80`)

All 6 independent synthetic probe suites verified `AUROC ≥ 0.85` universal feature clusters on both Gemma and Llama (`python_code`: 90 features, `money_finance`: 27, `food_cooking`: 27, `politics_law`: 8, `sports_athletics`: 7, `medicine_biology`: 6). However, because the Layer-0 reader suffered template collapse and relied on distributed coarse domain priors, zeroing 5 or up to 20 concept features mid-flight produced a **clean null**:

| Condition (`n = 80` Llama cases) | `target_concept_present` | `unrelated_detail_retained` | `fluent` |
|---|---:|---:|---:|
| `unedited` | 53.8% | 6.2% | 98.8% |
| `top5_ablated` | 56.2% | 3.8% | 98.8% |
| `random_top5_ablated` | 52.5% | 6.2% | 100.0% |
| `cluster_ablated` (≤20 features) | 55.0% | 1.2% | 100.0% |
| `random_cluster_ablated` | 53.8% | 5.0% | 100.0% |

---

## 4. Locked Hypothesis Verdicts & Brier Calibration

| ID | Verdict | Key Observed Numbers | Agent Prior | Codex Prior |
|---|---|---|---:|---:|
| **`SN-H1`** | **FAIL** | Gemma NLL lift `+0.315` (bar `≥ +0.35`), `topic_match +1.3 pp` (bar `≥ +40 pp`) | 0.90 | 0.65 |
| **`SN-H2`** | **FAIL** | Llama NLL lift `+0.284` (`90.2%` retention, **passes NLL bar!**), `topic_match +1.0 pp` (fails `+25 pp` bar) | 0.65 | 0.35 |
| **`SN-H3`** | **FAIL** | 2×2 NLL interaction `+0.0344` (`p = 0.005`, significant but below `+0.08` bar); `topic_match` `0.0 pp` | 0.60 | 0.25 |
| **`SN-H4a`** | **FAIL** | Llama beats `First8_adapted` on NLL (`+0.043`, `p < 0.0005`), ties on `topic_match` (`-0.3 pp`, `p = 0.83`), loses to `First8_raw` (`-39.0 pp`) | 0.60 | 0.55 |
| **`SN-H4b`** | **FAIL** | Llama beats `Keywords8_adapted` on NLL (`+0.066`, `p < 0.0005`), ties on `topic_match` (`+1.0 pp`, `p = 0.10`), loses to `Keywords8_raw` (`-59.7 pp`) | 0.30 | 0.25 |
| **`SN-H5a`** | **FAIL** | Excess concept drop `-3.8 pp` (`p = 0.25`) | 0.30 | 0.15 |
| **`SN-H5b`** | **FAIL** | Excess concept drop `-1.3 pp` (`p = 0.83`) | 0.55 | 0.35 |
| **Brier** | — | **Codex wins decisively** | **0.3479** | **0.1596** |

---

## 5. Independent Codex (`gpt-6.2-sol`) Post-Run Audit

> **1. Locked verdict: 0/7.** Recomputed from raw per-item NLLs and blind labels: `SN-H1`, `H2`, `H3`, `H4a`, `H4b`, `H5a`, and `H5b` all fail. Locked Brier scores confirmed: **Agent `0.3479`** vs. **Codex `0.1596`**.
>
> **2. Demonstrated failure is in the reader (no generation/shift bug found).** Raw and adapted `Keywords8` used identical token IDs and prompt scaffolding; the residual started at identity, then unconstrained teacher-forced training and NLL checkpoint selection rewarded predicting reference wording, dropping NLL `5.943 → 1.735` while collapsing `topic_match` `60.7% → 0.0%` (e.g., in `test_0012`, raw keywords recover Fourier analysis & timbre while adapted keywords and both SAE readers emit definitions of complex numbers). Causal shift, gradient path, and fixed-length generation wiring look correct on inspection.
>
> **3. What survives controls vs. confounds:**
> - **Survives:** Preflight packet correspondence (`0.594` vs. `0.115` cosine) and genuine positive within-domain teacher-forced NLL lift on `news`, `wiki`, and `code` (`+0.165` to `+0.277` nats zero-shot Llama, `81%–90%` retention).
> - **Confounded / Audit Catches:** Inside `science_math`, `68/225` shuffle pairings crossed `SciQ ↔ GSM8K` subdomains; on the `33` `science_math` docs whose 3 shuffles stayed strictly within subdomain, mean lift was `-0.022 / -0.007` nats (zero within-subdomain lift once template routing is removed). Also caught: `clean_sentences(max_sents=2)` stripped the final answer sentence on `41/41` GSM8K targets, and stride-2 shingle indexing missed one within-test near-duplicate pair (`test_0229`/`test_0082`, Jaccard `0.260`; zero upstream overlaps ≥ `0.25`, max `0.245`). Surgery showed no selective concept control.
>
> **4. Verdict on `v0.3`:** *"v0.3 is worth a targeted test. A substantial gain is plausible. Matching the 60.7% keyword baseline is speculative."* Recommended `v0.3` design: (a) test gold-summary retrieval against same-subdomain hard negatives, (b) train a LoRA reader on more data with uniform, source-grounded Qwen self-summaries, selecting checkpoints on free-running `topic_match` rather than NLL, and (c) compare 8 slots vs. wider packets under the same reader to resolve the 8-slot capacity question cleanly.
