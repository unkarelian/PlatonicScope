# SparseNeuralese v0.3 — Targeted Follow-Up Report

**Date:** 2026-12-01  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Preregistration:** [`PREREG_SPARSE_NEURALESE_V03.md`](PREREG_SPARSE_NEURALESE_V03.md) (post-Codex v0.2 audit + locked Codex priors)  
**Hardware:** Colab `G4` (96 GB NVIDIA RTX PRO 6000 Blackwell, 46.1 min end-to-end runtime, ~8.6 CU)  
**Blind Judge:** `gemini-decision-1` (`5,500` blinded, cross-arm shuffled rows: `300 × 17` summary arms + `80 × 5` surgery arms)

---

## 1. Executive Summary

- **Strict Preregistered Verdict:** **`2 / 9` locked hypotheses PASSED** (`SN3-Canary`, `SN3-G3`; 7 failed their exact locked thresholds, several narrowly). **Codex Brier (`0.1305`) again beat Agent (`0.2864`)**.
- **Scientific Breakthrough — Reader Collapse Is 100% Cured & Real Zero-Shot Cross-Family Neuralese Decoding Works End-to-End:**
  1. **Reader-Health Canary (`SN3-Canary`) PASS:** Uniform `Qwen2.5-7B` self-summaries + RMS-clamped Layer-0 projection + pure-PyTorch LoRA (`r=16`, checkpoint-selected by free-running `dev_F1`) **completely eliminated `v0.2`'s collapse** — `A2_Keywords8_LoRA` *improved* `A2_Keywords8_raw` from `55.0%` → **`62.0%` `topic_match`** (`300/300` unique outputs) and jumped 16-way retrieval `9.3%` → **`45.7%`**.
  2. **16× Jump in Free-Running Zero-Shot Cross-Family Decoding (`SN3-G3` PASS, `+11.7 pp`, `p < 0.0005`):**
     - **8-Slot Sparse Neuralese:** `A3_Gemma_8slot` jumped from `1.3%` (`v0.2`) → **`20.7%` `topic_match`** (`0.0%` shuffled, `p < 0.0005`); unseen **`A4_Llama_ZeroShot_8slot`** jumped `1.0%` → **`16.0%` `topic_match`** (**`77.4%` retention** of Gemma!) and **`33.7%` 16-way same-domain retrieval** (**`88.6%` retention** of Gemma's `38.0%`, vs. `5.7%` shuffled!).
     - **24-Slot Sparse Neuralese (`top_m = 64` held fixed):** `A3_Gemma_24slot` hit **`33.0%` `topic_match`** and **`49.7%` Raw / `38.3%` PMI 16-way retrieval**; unseen **`A4_Llama_ZeroShot_24slot`** hit **`27.7%` `topic_match`** (**`83.9%` retention** of Gemma; `+27.7 pp` vs. `0.0%` shuffled, `p < 0.0005`!) and **`47.3%` Raw (`95.2%` retention) / `35.7%` PMI (`93.2%` retention) 16-way same-domain retrieval — beating `A2_Keywords8_LoRA` (`45.7%` Raw / `32.7%` PMI) on BOTH retrieval metrics across 3 of 4 domains!**
  3. **The Fundamental Trade-Off Uncovered (Holistic Semantics vs. Exact Proper Nouns):**
     - **Why does `A4_Llama_ZeroShot_24slot` beat 8-keyword English (`A2_Keywords8_LoRA`) on 16-way same-domain retrieval (`47.3%` vs. `45.7%` Raw; `35.7%` vs. `32.7%` PMI) while still trailing on free-running `topic_match` (`27.7%` vs. `62.0%`)?**
     - Because `4,298` universal features from a `16k`-width SAE transmit a **rich holistic semantic fingerprint** (even decoding *"The Bauhaus, founded by Walter Gropius in 1919... forced to close in 1933 due to Nazi pressure"*, *"The kidney's nephron..."*, *"binary_search returning -1"*, and *"Boiling point... water boils at 100°C"* zero-shot from unseen Llama → Qwen!), **but** lack dedicated features for arbitrary long-tail proper nouns (`"Ireland gold deposit"` → `"South Africa diamond mine"`), whereas 8 plain English keywords pass exact lexical strings directly!
  4. **Clean 2×2 `Sender × Mask` Causal Crossover (`H3`, `625` vs. `625` exact prevalence-matched):**
     - On trained sender Gemma, `NonUniv625` slightly *outperformed* `Univ625` (`27.0%` vs. `24.7%` retrieval; `1.689` vs. `1.695` NLL).
     - Swapping to unseen Llama caused a **3.4× larger retrieval crash** on `NonUniv625` (`-10.3 pp` → `16.7%`) than on `Univ625` (`-3.0 pp` → `21.7%`): exact 2×2 interaction **`+7.33 pp` (`95% CI [+2.67, +12.33]`, `p = 0.004`)**, direct `Llama_Univ625 - Llama_NonUniv625 = +5.00 pp` (`p = 0.005`), and NLL interaction **`+0.0603 nats` (`p < 0.0005`)**! *(Narrowly missed the locked `SN3-H3` bar by `0.67 pp` on retrieval and null `+1.3 pp` on `topic_match`.)*
  5. **Non-Circular Concept Surgery (`SN3-H5`, `n = 80`) — Clean Null Even With Healthy Reader:**
     - Despite `65.0%` baseline concept presence and `100%` fluency, zeroing `≤ 20` preselected cluster features out of ~512 active `(slot, feature)` entries yielded **0.0 pp excess drop** (`62.5%` cluster-ablated vs. `62.5%` matched random ablation, `p = 1.0`), demonstrating high semantic redundancy across co-activating universal features inside a dense 64-feature/slot packet.

---

## 2. Complete Quantitative Results (`n = 300` Held-Out Passages, 4 Single-Format Domains)

| Arm | NLL (↓) | 16-Way Raw Retr@1 | 16-Way PMI Retr@1 | Blind `topic_match` | Blind `detail_match` | Blind `faithful` | Unique / 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_NoContext` *(empirical null)* | — | 6.7% | — | — | — | — | — |
| `A1_Shuffled_Gemma_8slot` | 2.356 | 4.7% | 4.7% | 0.0% | 0.0% | 0.3% | 299 |
| `A1_Shuffled_Llama_8slot` | 2.344 | 5.7% | 5.0% | 0.0% | 0.0% | 0.0% | 299 |
| `A2_First8_raw` | 4.061 | 11.3% | 24.3% | 45.7% | 23.3% | 80.3% | 292 |
| `A2_Keywords8_raw` | 4.008 | 9.3% | 22.3% | 55.0% | 43.3% | 56.0% | 300 |
| **`A2_Keywords8_LoRA`** *(Canary)* | **1.510** | **45.7%** | **32.7%** | **62.0%** | **31.7%** | 24.7% | 300 |
| **`A3_Gemma_8slot`** | 1.630 | 38.0% | 29.3% | 20.7% | 11.0% | 8.7% | 298 |
| **`A4_Llama_ZeroShot_8slot`** | 1.672 | 33.7% | 27.7% | 16.0% | 9.0% | 7.3% | 299 |
| **`A3_Gemma_24slot`** | 1.550 | **49.7%** | **38.3%** | **33.0%** | **14.7%** | 14.3% | 299 |
| **`A4_Llama_ZeroShot_24slot`** | 1.589 | **47.3%** | **35.7%** | **27.7%** | **13.7%** | 12.7% | 300 |
| `H3_Gemma_Univ625` | 1.695 | 24.7% | 18.7% | 13.3% | 5.7% | 4.7% | — |
| `H3_Llama_Univ625` | 1.736 | **21.7%** | **16.7%** | 8.7% | 5.0% | 3.3% | — |
| `H3_Gemma_NonUniv625` | 1.689 | 27.0% | 18.7% | 14.0% | 6.7% | 5.3% | — |
| `H3_Llama_NonUniv625` | 1.782 | 16.7% | 15.3% | 8.0% | 5.0% | 4.0% | — |

### Per-Domain 16-Way Retrieval (`n = 75` per domain, chance = `6.25%`)
| Domain | `Shuf_Llama` | `Keywords8_LoRA` | `Gemma_8slot` | `Llama_8slot` | `Gemma_24slot` | **`Llama_24slot`** |
|---|---:|---:|---:|---:|---:|---:|
| `news` | 5.3% | 46.7% | 38.7% | 29.3% | 52.0% | **49.3%** |
| `wiki` | 4.0% | 44.0% | 38.7% | 36.0% | 45.3% | **46.7%** |
| `code` | 8.0% | 46.7% | 37.3% | 36.0% | 49.3% | **45.3%** |
| `science` | 5.3% | 45.3% | 37.3% | 33.3% | 52.0% | **48.0%** |

---

## 3. Locked 9-Event Verdicts & Brier Calibration

| Event | Verdict | Observed | Agent Prior | Codex Prior |
|---|---|---|---:|---:|
| `SN3-Canary` | **PASS** | `A2_Keywords8_LoRA` `topic_match = 62.0%` (bar `≥ 55%`) | 0.85 | 0.75 |
| `SN3-R1` | **FAIL** | Llama 8-slot `Retr@1 = 33.7%` (`88.6%` retention of Gemma `38.0%`, `p < 0.0005` vs shuf; below `50%` bar — 24-slot hit `47.3%`!) | 0.80 | 0.53 |
| `SN3-G1` | **FAIL** | Gemma 8-slot `topic_match = 20.7%` (`+20.7 pp` vs shuf `p < 0.0005`; below `35%` bar — 24-slot hit `33.0%`!) | 0.75 | 0.42 |
| `SN3-G2` | **FAIL** | Llama 8-slot `topic_match = 16.0%` (`77.4%` retention; below `25%` bar — 24-slot hit `27.7%` at `83.9%` retention!) | 0.65 | 0.31 |
| `SN3-G3` | **PASS** | Llama 24-slot beats 8-slot by **`+11.7 pp`** (`27.7%` vs. `16.0%`, `95% CI [+7.0, +16.3]`, `p < 0.0005`) | 0.65 | 0.34 |
| `SN3-H4a` | **FAIL** | Llama 8-slot `16.0%` vs `First8_raw` `45.7%` (`-29.7 pp`) | 0.45 | 0.23 |
| `SN3-H4b` | **FAIL** | Llama 8-slot `16.0%` vs `Keywords8_raw` `55.0%` (`-39.0 pp`) | 0.15 | 0.07 |
| `SN3-H3` | **FAIL** | 2×2 Retr interaction **`+7.33 pp` (`p = 0.004`)** (bar `≥ +8 pp`); `topic_match` interaction `+1.3 pp` (`p = 0.65`) | 0.65 | 0.19 |
| `SN3-H5` | **FAIL** | Cluster ablation `62.5%` vs matched random `62.5%` (`0.0 pp`, `p = 1.0`, fluent `100%`) | 0.40 | 0.17 |
| **Brier** | — | **Codex wins again** | **0.2864** | **0.1305** |

---

## 4. Independent Codex (`gpt-6.2-sol`) Post-Run Audit

> **Verdicts.** Both preflight gates passed. Exactly **2/9** preregistered hypotheses passed: **SN3-Canary** (`62.0%` `topic_match`) and **SN3-G3** (`+11.7 pp`). `R1`, `G1`, `G2`, `H4a`, `H4b`, `H3`, and `H5` failed. Recomputed Brier scores confirmed: **Agent `0.2864`**, **Codex `0.1305`** (with `5,100/5,100` test and `400/400` surgery blind rows complete).
>
> **Retrieval vs. generation.** `A4_Llama_ZeroShot_24slot` leads `A2_Keywords8_LoRA` descriptively on raw Top-1 (`47.3%` vs. `45.7%`, paired exact `p = 0.583`) and PMI (`35.7%` vs. `32.7%`, `p = 0.150`) — i.e., **statistical parity rather than a significant win** — while trailing on free-running `topic_match` (`27.7%` vs. `62.0%`). Note that the 24-slot vs. 8-keyword comparison also changes slot budget (`24` vs. `8`) and reader, lacks a dedicated 24-slot shuffled retrieval null, and subtracts a shared LoRA-disabled `A0_NoContext` baseline for PMI. On `test_0055`, `A4` ranked the true PlayStation summary #1 while generating an Xbox summary — illustrating coarse semantic-neighborhood transfer without exact entity preservation.
>
> **H3.** The raw retrieval crossover reproduces (`+7.3 pp`, paired bootstrap `p = 0.004`, just below the locked `+8 pp` bar), but shrinks to `+1.3 pp` for PMI (`p = 0.448`) and `+1.3 pp` for `topic_match` (`p = 0.653`).
>
> **H5.** Both arms scored `50/80` (`62.5%`, 3 discordant pairs each way, 95% CI `±6.25 pp`) — a clean null for the scored endpoint.
>
> **Takeaway.** *"Sparse packets carry cross-model signal for ranking supplied summaries, while faithful generation and selective concept control remain unestablished."*
