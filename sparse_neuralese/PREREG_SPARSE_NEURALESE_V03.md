# PREREG_SPARSE_NEURALESE_V03 (LOCKED TARGETED FOLLOW-UP POST-CODEX v0.2 AUDIT)

**Project:** SparseNeuralese v0.3 — Diagnosing & Fixing Reader Collapse, 16-Way Hard-Negative Retrieval, 8-vs-24 Slot Capacity, and Clean 2×2 Universal Mask Transfer  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Date:** 2026-12-01  
**Status:** **LOCKED BEFORE EXECUTION**

---

## 1. Exact Fixes Over `v0.2` (Directly Addressing Every Codex Audit Catch)

1. **Eliminate Heterogeneous Template Hijacking:**
   - Replace mixed dataset templates (`CNN`/`Wiki`/`Alpaca`/`SciQ+GSM8K`) with **4 clean, single-format domains** (`news`, `wiki`, `code`, `science` [`sciq` only — dropping dual-template `gsm8k` mixing!]): **`1,500` train / `50` dev / `75` test per domain = `6,000` train / `200` dev / `300` test** (2.5× more training data!).
   - Generate **uniform, template-free, source-grounded target summaries** once via frozen `Qwen/Qwen2.5-7B-Instruct` reading the full passage (`25–45` words, starting directly with the subject — zero dataset boilerplate!).
   - **Stride-1 exact deduplication:** Index EVERY 6-word shingle (fixing `v0.2`'s stride-2 miss) across all `1,200` upstream `PlatonicScope` docs and across `train/dev/test` (`Jaccard < 0.25` strictly enforced!).
2. **Fix Reader Capacity & Embedding Scale Explosion:**
   - **RMS-Normalized `SparseReaderAdapter`:** Explicit per-slot RMS normalization scaled to Qwen's native `embed_rms` (`0.01364 * clamp(gain, 0.5, 2.5)`) so Layer-0 vectors cannot blow up out-of-distribution.
   - **Pure-PyTorch LoRA Reader (`r = 16`, `alpha = 32`, `q_proj, k_proj, v_proj, o_proj` across all 28 Qwen layers, trained STRICTLY on `Gemma-3-4B` packets — NEVER Llama!)** so Qwen's attention heads learn to read sparse concept packets cleanly.
   - **Checkpoint selection on free-running `dev` content-word F1** (NOT raw teacher-forced NLL!).
   - **Reader-Health Canary (`A2_Keywords8_LoRA`):** Train an identical `r = 16` LoRA reader on `A2_Keywords8` on identical targets — verify it preserves/improves `A2_Keywords8_raw` (`>= 55%` `topic_match`) instead of collapsing!
3. **Separate Reader Failure from 8-Slot Compression Capacity:**
   - Compare **`K = 8` slots** vs. **`K = 24` slots** (holding **`top_m = 64`** strictly fixed on both!) under the **exact same `SparseReaderAdapter + LoRA(r=16)` reader**.
4. **Style-Invariant 16-Way Same-Domain Hard-Negative Summary Retrieval (With Empirical Null + PMI Check):**
   - On all `n = 300` held-out test passages, score each passage's true self-summary against **15 same-domain nearest-length hard-negative summaries** via exact teacher-forced NLL (AND empirical null `A1_Shuffled_Llama_8slot` + `A0_NoContext` + baseline-subtracted PMI retrieval `NLL(c|pkt) - NLL(c|A0)`!). Report Top-1 accuracy (chance = `6.25%`), MRR, and true-vs-hard-neg NLL margin across all arms (`A0_NoContext`, `A1_Shuffled_Llama_8slot`, `A3_Gemma_8slot`, `A4_Llama_ZeroShot_8slot`, `A3_Gemma_24slot`, `A4_Llama_ZeroShot_24slot`, `A2_Keywords8_raw`, `A2_Keywords8_LoRA`, and all 4 H3 cells + shuffles!).
5. **Clean 2×2 `Sender × Mask` H3 Cohort (`625` vs `625` exact prevalence-matched at `K = 8`):**
   - Train `Univ625` and `NonUniv625` with identical `SparseReaderAdapter + LoRA(r=16)` strictly on Gemma; evaluate all 4 cells on BOTH **16-way same-domain retrieval** and **blinded free-running `topic_match`**, using paired passage-level bootstrap (`B = 2,000`, seed `42`).
6. **Non-Circular `SN3-H5` Concept Surgery (`n = 80` Llama `8-slot` cases):**
   - Exact independent synthetic probe/foil clusters (`AUROC >= 0.85` on Gemma & Llama) locked before Qwen, with activation- & prevalence-matched random ablation controls (zero refilling). Score `target_concept_present`, `unrelated_detail_retained`, and `fluent`.

---

## 2. Locked Confirmatory Hypotheses & Pre-Execution Priors (Agent vs. Codex)

| ID | Locked Confirmatory Criterion | Agent Prior | Codex Prior |
|---|---|---:|---:|
| **`SN3-Canary`** | `A2_Keywords8_LoRA` achieves blinded `topic_match >= 55%` (proves reader training no longer destroys lexical signal). | **0.85** | **0.75** |
| **`SN3-R1`** | `A4_Llama_ZeroShot_8slot` achieves 16-way same-domain retrieval Top-1 accuracy **$\ge 50\%$** (chance `6.25%`, beating empirical shuffled null) AND retains **$\ge 75\%$** of `A3_Gemma_8slot`'s Top-1 accuracy. | **0.80** | **0.53** |
| **`SN3-G1`** | `A3_Gemma_8slot` achieves blinded `topic_match >= 35%` (beating `A1_Shuffled_Gemma` by $\ge +30$ pp, $p < 0.001$). | **0.75** | **0.42** |
| **`SN3-G2`** | `A4_Llama_ZeroShot_8slot` achieves blinded `topic_match >= 25%` (beating `A1_Shuffled_Llama` by $\ge +20$ pp, $p < 0.001$) AND retains **$\ge 65\%$** of `A3_Gemma_8slot`'s `topic_match` lift. | **0.65** | **0.31** |
| **`SN3-G3`** | `A4_Llama_ZeroShot_24slot` beats `A4_Llama_ZeroShot_8slot` on blinded `topic_match` by **$\ge +8$ pp** ($p < 0.01$). | **0.65** | **0.34** |
| **`SN3-H4a`** | `A4_Llama_ZeroShot_8slot` beats **`A2_First8_raw`** on blinded `topic_match` ($p < 0.05$). | **0.45** | **0.23** |
| **`SN3-H4b`** | `A4_Llama_ZeroShot_8slot` beats **`A2_Keywords8_raw`** on blinded `topic_match` ($p < 0.05$). | **0.15** | **0.07** |
| **`SN3-H3`** | On the 625-matched 2×2 cohort, excess transfer drop `(Gemma - Llama)_NonUniv625 - (Gemma - Llama)_Univ625` is **$\ge +8$ pp** on 16-way Retrieval Top-1 ($p < 0.01$) AND **$\ge +6$ pp** on blinded `topic_match` ($p < 0.05$). | **0.65** | **0.19** |
| **`SN3-H5`** | Predefined concept-cluster ablation ($\le 20$ features) on `A4_Llama_ZeroShot_8slot` reduces `target_concept_present` by **$\ge 15$ pp** vs. matched random ablation ($p < 0.01$, `n = 80`, fluency $\ge 85\%$; report `unrelated_detail_retained`). | **0.40** | **0.17** |
