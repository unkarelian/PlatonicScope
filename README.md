# PlatonicScope: Universal Sparse Autoencoder Transplantation Across Model Families, Looped MoEs, Residual Gap-Fillers, and Sparse Neuralese

**Author:** Nicolas Spain-Enriquez ([@unkarelian](https://github.com/unkarelian))  
**Paper & Figures:** [https://unkarelian.github.io/PlatonicScope/](https://unkarelian.github.io/PlatonicScope/) ([PDF](https://unkarelian.github.io/PlatonicScope/PlatonicScope.pdf)) · **Interactive 8,081-Feature Concept Atlas:** [https://unkarelian.github.io/PlatonicScope/viewer/](https://unkarelian.github.io/PlatonicScope/viewer/) · **Chronological Universal Neurons (2019–2026):** [https://unkarelian.github.io/PlatonicScope/viewer/genealogy.html](https://unkarelian.github.io/PlatonicScope/viewer/genealogy.html)

---

## Abstract

We freeze Gemma Scope 2 (Gemma-3-4B-IT Layer 22, 16,384 JumpReLU latents, 8,081 active features) and show that across 1,200 documents spanning six domains (76,787 cross-tokenizer anchors), closed-form Ridge regression with validation-calibrated threshold recalibration outperforms orthogonal Procrustes alignment on Gemma-3-12B (0.629 vs 0.569), Qwen2.5-7B-Instruct (0.575 vs 0.523), and Llama-3.1-8B-Instruct (0.524 vs 0.468), isolating 4,298 Q_Universal features (53.2%; cross-fold Spearman rho 0.731/0.728, full 0.910). Transplanted features achieve AUROC 0.878 (Qwen) and 0.800 (Llama) on 10 adversarial paraphrase-vs-word-overlap foil suites versus 0.822 for native Gemma, while single-layer reverse-Ridge steering fails cleanly (0% lift). On the looped MoE Inkling-2-Mini (26.4B, layers 6-17 looped 3x), Q_Universal alignment improves monotonically across passes (0.470 -> 0.538 -> 0.622; L5 paraphrase AUROC 0.922) before rotating on Pass 3 (Pass-1 zero-shot retention drops 88.8% -> 55.2%). Grafting a 4.7s 2,048-feature TopK residual Delta-SAE onto frozen Q_Universal features at L22 improves live cross-entropy recovery from 75.6% to 86.6% (Delta-CE +0.667 nats, KL 0.696), outperforming a matched-cost from-scratch 2k SAE (+0.786 nats). Finally, a Qwen2.5-7B LoRA reader trained solely on Gemma-3-4B packets reads unseen Llama-3.1-8B packets zero-shot at 47.3% raw / 35.7% PMI 16-way retrieval at 24 slots (95.2% retention, statistically matching adapted 8-keyword English at 45.7% / 32.7%) and 27.7% blinded topic match (vs 0.0% shuffled), while trailing 8 keywords (62.0%) on proper nouns and exhibiting a clean null on mid-flight concept erasure (62.5% vs 62.5%). Extending the frozen atlas across 22 open-weight models from 2019 GPT-2 XL to 2026 Qwen3.5-9B and Gemma-4-E4B-it on a single 76,583-anchor intersection reveals strong historical convergence at fixed 6B-9B scale (dense non-Gemma rho = +0.804, p = 3.4e-5, peaking on hybrid Gated DeltaNet Qwen3.5-9B at 0.731 Q_Universal), demonstrates that safety refusal divergence arises during Instruct/RLHF post-training whereas RLVR and DeepSeek-R1 reasoning preserve or converge universal geometry (cross-fold rho = +0.102, p = 1.1e-17), and confirms 82 out-of-sample post-Gemma-3 universal features in an orthogonal Qwen3-8B Frontier Delta_2k residual SAE (+0.146 Fold-B lift, p < 1e-4).

---

## Introduction

Training a Sparse Autoencoder (SAE) from scratch for each new model family is expensive and yields feature IDs that cannot be compared across architectures. The Platonic Representation Hypothesis suggests that independently trained models may organize shared semantic concepts within linearly related subspaces. We freeze a single publicly labeled SAE (Gemma Scope 2 on Gemma-3-4B-IT Layer 22, 16,384 JumpReLU latents, Gate 0 verified: L0 = 62.86, R^2 = 0.773, 8,081 active features) and ask five escalating questions: (1) Can we read out features and build a concept taxonomy in other model families? (2) Do these features disambiguate semantics but fail at causal steering? (3) Can we transfer to a looped Mixture-of-Experts architecture and fill residual gaps? (4) Can we achieve zero-shot cross-family latent communication (SparseNeuralese)? (5) How do universal concepts emerge chronologically across seven years of open-weight models (2019-2026), and what lies beyond a frozen 2025 SAE horizon? Each stage is preregistered prior to execution, with all code and frozen result summaries released alongside the paper.

---

## 1. Cross-Family & Cross-Scale Universal SAE Transplantation

We transplant Gemma Scope 2’s sparse autoencoder (SAE) onto Gemma-3-12B, Qwen2.5-7B, and Llama-3.1-8B using only closed-form linear maps. The Gemma Scope 2 SAE (Gemma-3-4B-IT Layer 22, 8,081 active features) is strictly frozen; only the translators are fitted on a 1,200-document corpus balanced across encyclopedic, code, math, dialogue, fiction, and multilingual text, with strict five-way document-disjoint splits and 76,787 exact cross-tokenizer character-end anchors (token indices < 8 skipped). Full-width closed-form Ridge (M3_Ridge) with per-feature JumpReLU threshold recalibration on val_calib beats rectangular orthogonal Procrustes (M1_FullOrtho, “Atlas-Alignment”) on all three dense targets: Gemma-3-12B L28 (median r_within 0.629 vs 0.569), Qwen2.5-7B L22 (0.575 vs 0.523), and Llama-3.1-8B L26 (0.524 vs 0.468). On common finite support, Ridge improves r_within by +0.0404 (Qwen) and +0.0378 (Llama), AP_pre from 0.405→0.453 (Qwen) and 0.338→0.391 (Llama), and captures >99% of a nonlinear residual MLP (M4_ResMLP). Across 8,081 active features, 4,298 (53.2%) are Q_Universal (r ≥ 0.45 on all three targets), 2,916 Q_Partial, 678 Q_Uncertain, 112 Q_LocalNone, 58 Q_CrossDisagree, 16 Q_GemmaOnly, and 3 Q_ScaleSplit. Independent cross-fold Spearman rank correlation between Qwen fold_A and Llama fold_B is 0.7314 and 0.7277 (full 0.9096), stable across all four prevalence quartiles (0.56 → 0.61 → 0.74 → 0.89), passing PS-H2. Automatic divergence discovery: 55/58 Q_CrossDisagree features are Qwen-high/Llama-low, traced to 1-digit number tokenization in Gemma/Qwen vs 3-digit chunking in Llama. Q_GemmaOnly isolates post-training artifacts (e.g., crisis-hotline feature #14266, Gemma’s “At its core” phrasing feature #14448). See Figure 1A.

![Figure 1: Cross-Family Universal SAE Transplant & Semantic Paraphrase Gate](figures/fig1_universal_transplant.svg)

| Target Model | Best Layer | `M1_FullOrtho` (`r_within`) | `M3_Ridge` (`r_within`) | `M4_ResMLP` (`r_within`) | `AP_pre` (`M1 → M3`) | Paraphrase AUROC |
|---|---|---:|---:|---:|---:|---:|
| `Gemma-3-4B-IT` *(source)* | `L22` | — | *(Gate 0: `L0 = 62.86`, `R² = 0.773`)* | — | — | `0.822` |
| `Gemma-3-12B-IT` *(scale)* | `L28` | `0.569` | **`0.629`** | `0.631` | `0.459 → 0.520` | — |
| `Qwen2.5-7B-Instruct` *(family)* | `L22` | `0.523` | **`0.575`** | `0.580` | `0.405 → 0.453` | **`0.878`** |
| `Llama-3.1-8B-Instruct` *(family)* | `L26` | `0.468` | **`0.524`** | `0.528` | `0.338 → 0.391` | **`0.800`** |
| `Inkling-2-Mini` *(looped MoE)* | `L17 P3` (`L5`) | — | **`0.438` (`Q_Univ: 0.622`)** | — | `0.326` | **`0.844` (`L5: 0.922`)** |

<details>
<summary><b>2×2+Disagreement Universal Concept Atlas (8,081 active features)</b></summary>

- **`Q_Universal`:** `4,298` (`53.2%`) — high transfer (`r ≥ 0.45`) across Gemma-12B, Qwen-7B, and Llama-8B.
- **`Q_Partial`:** `2,916` (`36.1%`) — moderate cross-family alignment.
- **`Q_Uncertain`:** `678` (`8.4%`) · **`Q_LocalNone`:** `112` (`1.4%`) · **`Q_ScaleSplit`:** `3` (`0.04%`).
- **`Q_CrossDisagree`:** `58` (`0.7%`, 55 Qwen-high/Llama-low — 1-digit vs. 3-digit number tokenization).
- **`Q_GemmaOnly`:** `16` (`0.2%` — post-training artifacts like `#14266` crisis hotlines and `#14448` `"At its core"` phrasing).

![Universal Concept Atlas Scatter](results/platonic_scope_atlas.png)

</details>

---

## 2. Semantic Paraphrase Gate vs. Single-Layer Steering Null

To rule out mere lexical overlap, we tested 10 Q_Universal features on token-disjoint semantic paraphrases versus adversarial word-overlap foils (e.g., “folding flour with a spatula” vs. “a crowd mixing in a lobby”) (Figure 1B). Transplanted Ridge features reached mean AUROC 0.878 on Qwen2.5-7B and 0.800 on Llama-3.1-8B, matching or exceeding native Gemma-3-4B (0.822), with 6 of 10 concepts hitting 1.00 on both Qwen and Llama. Single-layer causal steering via reverse-Ridge projection (PS-H4) was a clean null: 0% lift at 0.20*RMS on both Qwen and Llama, while Gemma overdosed at 0.25*RMS due to Layer 22 outlier channels (RMS = 38,558). Linear transplantation thus exhibits a sharp read-write asymmetry: it reads shared semantic concepts reliably, but inverting the linear map at a single layer does not yield causal control.

---

## 3. Watching a Looped MoE Think (`Inkling-2-Mini`, Pass 1 → Pass 3)

We test the frozen universal SAE on thinkingmachines/Inkling-2-Mini, a 26.4B-parameter mixture-of-experts model with 128 experts per layer (8 active per token), 24 physical layers, and hidden size 2,304. The middle layers (6–17) are looped three times per token with shared weights and attention residuals.

Across 1,200 aligned documents, Q_Universal alignment rises monotonically across the three loop passes at layer 17: median r_within climbs from 0.470 (L17_P1) to 0.538 (L17_P2) to 0.622 (L17_P3, r_all = 0.438), and AP_pre nearly doubles from 0.187 to 0.326 before dropping to 0.447 at post-loop exit L22 as states prepare for unembedding. Every domain improves from Pass 1 to Pass 3: fiction (+0.181), multilingual (+0.164), encyclopedic (+0.152), math (+0.131), dialogue (+0.126), and code (+0.115), passing IK-H2. On the paraphrase-vs-foil benchmark, Inkling hits 0.922 AUROC at pre-loop L5 (7/10 at 1.00) and rises across the loop from 0.789 (P1) to 0.800 (P2) to 0.844 (P3; 6/10 at 1.00).

Applying the Ridge map fitted strictly on L17_P1 zero-shot to L17_P2 retains 88.8% of refit alignment (0.478 vs. 0.538), but drops to 55.2% on L17_P3 (0.343 vs. 0.622) even as true Pass-3 alignment peaks, indicating a geometric rotation on the final pass. Ranking Q_Universal features by r_P3 minus r_P1 shows surface tokens and numerals fading (such as #2441 numeral ‘1’ at −0.35, #2194 numbers with punctuation at −0.27, and #1417 ‘world’ at −0.24), while discourse and policy circuits emerge across passes — led by refusal feature #572 (“cannot fulfill requests”), jumping from 0.00 on Pass 1 to 0.62 on Pass 2 and 0.78 on Pass 3.

![Figure 2: Inkling-2-Mini Loop Concept Crystallization & Rotation](figures/fig2_inkling_loops.svg)

| `Inkling-2-Mini` Checkpoint | `r_within` (all) | `r_within` (`Q_Universal`) | `AP_pre` | `ρ(Qwen)` | Pass-1 Zero-Shot Retention | Paraphrase AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `L5` *(pre-loop entry)* | `0.292` | `0.471` | `0.200` | **`0.752`** | — | **`0.922`** *(7/10 = 1.00)* |
| `L17_P1` *(Loop Pass 1)* | `0.276` | `0.470` | `0.187` | `0.641` | `100.0%` | `0.789` |
| `L17_P2` *(Loop Pass 2)* | `0.345` | `0.538` | `0.244` | `0.636` | **`88.8%`** (`0.478`) | `0.800` |
| **`L17_P3` *(Loop Pass 3)*** | **`0.438`** | **`0.622`** | **`0.326`** | `0.664` | `55.2%` (`0.343`) | **`0.844`** *(6/10 = 1.00)* |
| `L22` *(post-loop exit)* | `0.256` | `0.447` | `0.173` | `0.630` | — | `0.811` |

---

## 4. Filling in the Gaps: Residual Delta-SAE Grafted Onto Frozen Universal Features

We test whether model-specific gaps can be filled cheaply without training a full SAE from scratch. We reconstruct Inkling-2-Mini L22 (d = 2,304) from the 4,298 frozen labeled Q_Universal features using a closed-form Ridge decoder. On held-out test_eval, Univ4k_only explains R^2 = 0.487 and recovers 75.6% of clean next-token cross-entropy when spliced live into Inkling (64 held-out docs, 14,234 tokens; clean CE = 1.5805 nats, mean ablation Delta-CE = +4.9809, Univ4k_only Delta-CE = +1.2145, KL = 1.2563). Training a compact 2,048-feature TopK (k = 32) residual Delta-SAE strictly on the unexplained residual (h minus h_univ) takes 4.7 seconds on one G4 GPU and lifts the grafted model (Univ4k + Delta_2k) to R^2 = 0.587, Delta-CE = +0.6668 nats, and KL = 0.6960 (86.6% CE recovered). The grafted Univ4k + Delta_2k beats a matched-cost from-scratch 2,048-feature SAE (Scratch_2k: 4.6s, R^2 = 0.584, Delta-CE = +0.7864, KL = 0.8012, 84.2% recovered) by -0.120 nats and -0.105 KL while preserving 4,298 pre-labeled features. A 3x-budget from-scratch 6,346-feature SAE (Scratch_6k, k = 64, 13.0s) still leads at R^2 = 0.631 and Delta-CE = +0.5345 (89.3% recovered). Auditing top-energy Delta_2k features on the disjoint annot_pool reveals late-layer delimiters, multilingual subwords, and named locations such as Tamil Nadu and Cupertino.

![Figure 3: Residual Gap-Filler Delta-SAE on Inkling-2-Mini L22](figures/fig3_gap_filler_sae.svg)

| `Inkling-2-Mini L22` Reconstruction | Train Time | Held-Out `R²` (↑) | Live CE (↓) | `ΔCE` vs Clean (↓) | Live `KL` (↓) | CE Recovered |
|---|---:|---:|---:|---:|---:|---:|
| Clean `Inkling-2-Mini` *(64 docs, 14,234 tok)* | — | `1.0000` | `1.5805` | `0.0000` | `0.0000` | `100.0%` |
| `Mean_Ablation` *(floor)* | — | `0.0000` | `6.5614` | `+4.9809` | `5.0120` | `0.0%` |
| `Univ4k_only` *(4,298 labeled Gemma features)* | `0s` | `0.4869` | `2.7951` | `+1.2145` | `1.2563` | `75.6%` |
| `Scratch_2k` (`2,048`, TopK `k = 32`) | `4.6s` | `0.5840` | `2.3669` | `+0.7864` | `0.8012` | `84.2%` |
| **`Grafted (Univ4k + Delta_2k)`** | **`4.7s`** | **`0.5869`** | **`2.2474`** | **`+0.6668`** | **`0.6960`** | **`86.6%`** |
| `Scratch_6k` (`6,346`, TopK `k = 64`, 3× budget) | `13.0s` | `0.6313` | `2.1150` | `+0.5345` | `0.5454` | `89.3%` |

---

## 5. Zero-Shot-at-Reader Cross-Family `SparseNeuralese` (`v0.2` & `v0.3`)

SparseNeuralese v0.2 failed all seven locked hypotheses (0/7). The goal was to test if a Qwen2.5-7B-Instruct reader trained strictly on Gemma-3-4B universal SAE packets could understand 8-slot sparse packets emitted zero-shot at the reader by unseen Llama-3.1-8B. Gemma and Llama packets passed the preflight correspondence gate (same-slot cosine 0.594 vs 0.115 wrong-passage) and retained 90.2% of teacher-forced NLL lift (+0.284 vs +0.315 nats), but blinded free-running topic_match collapsed to 1.3% (Gemma) and 1.0% (Llama). The adapted lexical control isolated the failure in the reader: passing 8 plain English keywords through the unconstrained Layer-0 residual adapter lowered NLL from 5.943 to 1.735 while collapsing topic_match from 60.7% to 0.0%, because heterogeneous dataset templates hijacked the Layer-0 soft prompt.

The v0.3 fixes (scaling to 6,000 train and 300 held-out test passages across four single-format domains with uniform Qwen self-summaries, an RMS-clamped Layer-0 adapter, an r=16 Qwen LoRA, and free-running dev-F1 checkpoint selection) cured the collapse: A2_Keywords8_LoRA rose from 55.0% raw to 62.0% topic_match (SN3-Canary PASS; overall 2/9 locked bars passed - SN3-Canary and SN3-G3). Figure 4A: On 16-way same-domain hard-negative retrieval (chance 6.25%, shuffled null 4.7%-5.7%), zero-shot Llama reached 33.7% raw / 27.7% PMI at 8 slots (88.6%/94.5% retention) and 47.3% raw / 35.7% PMI at 24 slots (95.2%/93.2% retention), matching A2_Keywords8_LoRA in statistical parity (45.7% raw, p=0.583; 32.7% PMI, p=0.150). Free-running blinded topic_match jumped from 16.0% at 8 slots to 27.7% at 24 slots (+11.7pp, p<0.0005, SN3-G3 PASS; vs 0.0% shuffled), yielding exact zero-shot decodes like Walter Gropius's Bauhaus (1919-1933) and binary_search returning -1, yet still trailing 8 English keywords (62.0%) because a 16k SAE blurs long-tail proper nouns (ranking the true PlayStation summary first while generating Xbox; decoding an Irish gold discovery as a South African diamond). Figure 4B: On an exact 1:1 prevalence- and doc-coverage-matched 625-feature 2x2 cohort, NonUniv625 started higher on Gemma (27.0% vs 24.7% retrieval) but dropped 3.4x harder on zero-shot Llama (-10.3pp to 16.7% vs -3.0pp to 21.7%; raw interaction +7.3pp, p=0.004; direct Llama +5.0pp, p=0.005), though the interaction shrank to +1.3pp on PMI (p=0.448) and topic_match (p=0.653). Non-circular concept surgery (SN3-H5, n=80) stayed a clean null (62.5% cluster-ablated vs 62.5% matched random, 95% CI +/-6.25pp) due to feature redundancy.

![Figure 4: SparseNeuralese v0.3 Retrieval, Generation & H3 Crossover](figures/fig4_sparse_neuralese.svg)

| `SparseNeuralese v0.3` Arm (`n = 300`, 4 single-format domains) | Test NLL (↓) | 16-Way Raw Retr@1 | 16-Way PMI Retr@1 | Blind `topic_match` | Blind `detail_match` |
|---|---:|---:|---:|---:|---:|
| `A0_NoContext` *(empirical null)* | — | `6.7%` | — | — | — |
| `A1_Shuffled_Gemma_8slot` / `Llama_8slot` | `2.356` / `2.344` | `4.7%` / `5.7%` | `4.7%` / `5.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| `A2_First8_raw` / `A2_Keywords8_raw` | `4.061` / `4.008` | `11.3%` / `9.3%` | `24.3%` / `22.3%` | `45.7%` / `55.0%` | `23.3%` / `43.3%` |
| **`A2_Keywords8_LoRA`** *(Canary)* | **`1.510`** | `45.7%` | `32.7%` | **`62.0%`** | **`31.7%`** |
| `A3_Gemma_8slot` / `A4_Llama_ZeroShot_8slot` | `1.630` / `1.672` | `38.0%` / `33.7%` | `29.3%` / `27.7%` | `20.7%` / `16.0%` | `11.0%` / `9.0%` |
| **`A3_Gemma_24slot` / `A4_Llama_ZeroShot_24slot`** | `1.550` / `1.589` | **`49.7%` / `47.3%`** | **`38.3%` / `35.7%`** | **`33.0%` / `27.7%`** | `14.7%` / `13.7%` |
| `H3_Gemma_Univ625` → `H3_Llama_Univ625` | `1.695` → `1.736` | `24.7%` → **`21.7%`** | `18.7%` → `16.7%` | `13.3%` → `8.7%` | `5.7%` → `5.0%` |
| `H3_Gemma_NonUniv625` → `H3_Llama_NonUniv625` | `1.689` → `1.782` | `27.0%` → `16.7%` | `18.7%` → `15.3%` | `14.0%` → `8.0%` | `6.7%` → `5.0%` |

---

## 6. Full-Atlas Blinded Concept Taxonomy & Held-Out Fidelity Audit (`N = 8,081`)

To determine what actually makes a concept universal across model families without selection bias, we labeled all 8,081 active features via Claude Haiku 5.5 (Batch API, 8,081/8,081 succeeded, 0 errors), strictly blinded to both PlatonicScope transfer scores/quadrants and Neuronpedia’s existing explanations. Each feature received 5 peak and 3 mid/boundary-quantile activating windows alongside its top positive and negative output-logit tokens, while 10 activating windows per feature were strictly held out for out-of-sample auditing (filling 796 features that had no Neuronpedia label at all).

On a stratified 200-feature strictly held-out detection audit (4 unseen activating windows vs. 4 random decoys, activation highlights stripped), Haiku 5.5 achieved 79.8% balanced accuracy (80.9% on Q_Universal), 73.5% F1, and 91.1% precision. On the 180-feature paired subset with existing Neuronpedia labels, Haiku 5.5 outperformed Neuronpedia by +3.47 pp balanced accuracy (95% CI [+0.35, +6.25]), +5.44 pp F1 ([+0.56, +10.10]), and +9.38 pp precision (91.0% vs. 81.6%). Blinded monosemanticity ratings (1–5) calibrated monotonically against real held-out detection accuracy: 63.8% (Mono 1) -> 74.3% (Mono 2) -> 81.8% (Mono 3) -> 84.4% (Mono 4, 97.8% precision).

Across all 8,081 features, blinded monosemanticity strongly predicts cross-family transfer even when strictly controlled for firing prevalence: global Spearman rho = +0.193 (p = 2.3e-63), strengthening inside every prevalence quartile (Q1 -> Q4: +0.212, +0.272, +0.343, +0.359; all p < 1e-19), while unclear/polysemantic features (n = 251) collapse to 26.3% universal (OR = 0.303, p = 2.0e-18). By abstraction tier, universality is highest for formal, structural, and multilingual circuits — multilingual (72.8%, med r = 0.701), code_math_formal (71.3%, 0.644), syntax_format (66.2%, 0.607), token_surface (57.5%), and discourse_pragmatic (55.9%) — while semantic_concept (45.7%, the largest raw universal pool at 1,498 concepts) and entity_concrete (43.7%) show greater cross-family divergence, directly explaining SparseNeuralese v0.3’s proper-noun bottleneck. Dual input+logit features transfer best (57.3% universal, mono 3.33), followed by next-token-logit features (52.2%, accounting for 59.3% of Layer 22) and pure input-pattern features (48.3%, mono 2.49). Clustering into 54 named sub-clusters confirms that shared formal structure (non-English verb stems 84.8%, loop indexing 78.4%, equations/LaTeX 75.4%) converges strongly, whereas alignment/post-training behaviors diverge sharply: assistant refusals of harmful requests (n = 53) sit at just 32.1% universal, and blinded labeling uncovered Gemma-only jailbreak-persona feature #646 (r_12B = 0.71 vs. Qwen 0.03 / Llama 0.16, previously mislabeled on Neuronpedia as 'imaginative descriptive language').

![Figure 5: Full-Atlas Blinded Taxonomy & Held-Out Detection Audit](figures/fig5_universal_taxonomy.svg)

| Abstraction Tier (`N = 8,081` Blinded) | Features (`% Atlas`) | `% Q_Universal` | Odds Ratio (`p`) | Median Cross-Family `r` | Mean Monosemanticity |
|---|---:|---:|---:|---:|---:|
| `multilingual` | `191` (`2.4%`) | **`72.8%`** | `2.40` (`2.6e-8`) | **`0.701`** | `2.29` |
| `code_math_formal` | `370` (`4.6%`) | **`71.3%`** | `2.27` (`3.5e-13`) | **`0.644`** | `3.25` |
| `syntax_format` | `1,155` (`14.3%`) | **`66.2%`** | `1.88` (`4.2e-22`) | **`0.607`** | `3.08` |
| `token_surface` | `1,759` (`21.8%`) | `57.5%` | `1.25` (`4.5e-5`) | `0.553` | `2.81` |
| `discourse_pragmatic` | `685` (`8.5%`) | `55.9%` | `1.13` (`0.14`) | `0.536` | `3.10` |
| `semantic_concept` *(1,498 universal)* | `3,279` (`40.6%`) | `45.7%` | `0.60` (`1.0e-28`) | `0.459` | `3.15` |
| `entity_concrete` | `391` (`4.8%`) | `43.7%` | `0.67` (`1.4e-4`) | `0.455` | `3.11` |
| `unclear_polysemantic` | `251` (`3.1%`) | **`26.3%`** | **`0.30`** (`2.0e-18`) | **`0.311`** | `1.22` |

---

## 7. Telescoping Universal Concept Genealogy (2019–2026)

How does PlatonicScope generalize across architectures, scales, and time? We extend our PlatonicScope methodology to 22 ungated open-weight language models released between November 2019 (GPT-2 XL 1.5B) and March 2026 (Gemma-4-E4B-it), all mapped into the same frozen Gemma Scope 2 SAE (Gemma-3-4B-IT Layer 22, 8,081 active Haiku-5.5-labeled features). To eliminate cross-tokenizer drop bias, all 23 models (22 targets plus the source Gemma-3-4B-IT) are evaluated on a single frozen common-anchor intersection of 76,583 character-end anchors across all 1,200 six-domain documents, using raw text without chat templates. Each model is evaluated at both its val_select CKA-selected layer l* and a fixed 65%-depth sensitivity control. Note that Gemma-4-E4B-it ships with add_bos_token=False despite requiring <bos> for attention sinks (without <bos>, corpus perplexity spiked to 11,347.1 vs 52.3 with <bos>, collapsing Q_Universal alignment from 0.619 to 0.412); prepending <bos> restored peak CKA (0.383, highest in the roster).

Do transformers converge toward universal concepts over time, and does this hold outside pure softmax transformers? At roughly fixed 6B-9B parameter scale, across all 19 dense non-Gemma models from 2021 GPT-J-6B to 2026 Qwen3.5-9B, universal concept alignment increases strongly with release year (Spearman rho = +0.804, p = 3.4e-5 on Q_Universal; rho = +0.807, p = 3.0e-5 across all 8,081 features), and reaches rho = +0.857 (p = 0.0065) across the 8 pure base models alone. Including the two Gemma boundary points (2024 same-family ceiling Gemma-2-9B at 0.767 Q_Universal and 75.2% >= 0.45, and 2026 effective-4B MatFormer Gemma-4-E4B-it at 0.619 and 52.1%) lowers the pooled 21-model correlation to rho = +0.504 (p = 0.020), while fixed 65% depth is flat (rho = +0.016) because optimal conceptual depth varies by architecture (65% in Llama, OLMo, and Qwen3.5 versus 71-81% in Qwen2.5 and Qwen3). Training-data lineage appears clearly as a dip, with 2022 OPT-6.7B (0.603 Q_Universal, 44.6% >= 0.45) regressing below 2021 GPT-J-6B (0.644 at l*, 0.685 at 65% depth, 49.8%), reflecting OPT's lack of Pile code and GitHub data. Most notably, 2026 Qwen3.5-9B, a hybrid architecture replacing most softmax attention layers with Gated DeltaNet linear recurrence, sets the highest non-Gemma alignment in the entire timeline (0.603 median across all 8,081 features, 0.731 on Q_Universal, 69.5% >= 0.45, and lowest non-Gemma Dark Matter at 0.533), showing that universal conceptual convergence survives leaving pure softmax transformers.

How does the concept phylogeny evolve in stages, and when do individual neurons emerge? Roughly 38.6% of the 2025 concept atlas (3,119 of 8,081 features) already had r >= 0.45 in 2019 GPT-2 XL (1.5B). Structural tiers matured earliest, with syntax_format reaching 0.558 in 2019 versus 0.707 in 2026 Qwen3.5-9B (79% already in place), discourse_pragmatic moving from 0.476 to 0.632 (75%), and code_math_formal moving from 0.494 to 0.710 (70%). Multilingual features showed the largest seven-year gain (+0.357, climbing from 0.378 in 2019 to 0.735 in 2026, led by non-English verb stems at +0.411), followed by semantic_concept (+0.229, from 0.321 to 0.550). Individual high-purity (Mono >= 4) universal neurons trace concrete historical birth points: basic Python imports (#1541) emerged in 2019 GPT-2 XL, markdown Python code fences (#9265) and __main__ guards (#1909) emerged in 2021 GPT-J-6B, assistant openers (#1700, 'Okay, let's break down') and capability lists (#2242) emerged in July 2023 Llama-2-7B-Chat, and conflict locations (#12086, Ukraine and Gaza) emerged in late-2024 Qwen2.5-7B.

How does post-training alter this shared geometry? Across eight exact true-parent pairs, standard Instruct and RLHF tuning reduced universal alignment on raw text and hit the assistant-refusal subcluster (n = 53) hardest: Llama-2 Base to Chat fell -0.034 overall and -0.048 on refusals, Llama-3.1 Base to Instruct fell -0.038 overall and -0.082 on refusals, and OLMo-3 Base to Instruct fell -0.049 overall and -0.053 on refusals (Qwen2.5 Base to Instruct was the sole exception at +0.026 overall and 0.000 on refusals). Pretrained base models converged monotonically on harm and refusal concepts (0.365 in GPT-2 XL to 0.469 in OLMo-3 Base), suggesting safety non-universality arises during lab-specific RLHF/DPO post-training rather than pretraining. Reasoning post-training (RLVR or distillation) preserved or improved universal alignment in all four reasoning lineages: Llama-3.1 Base to DeepSeek-R1-Distill-Llama (+0.013), Qwen2.5-Math to R1-Distill-Qwen (+0.015), Qwen3 Base to Hybrid Think (+0.007, discourse +0.012), and OLMo-3 Base to RLVR Think (-0.003 overall, discourse +0.005, refusals +0.003, outperforming sibling OLMo-3 Instruct from the same base checkpoint by +0.055 on discourse and +0.054 on semantics). Comparing exact true-parent shifts between R1-Distill-Qwen (minus Qwen2.5-Math) and R1-Distill-Llama (minus Llama-3.1-Base) across 7,242 finite concepts confirms cross-family reasoning convergence (full Spearman rho = +0.209, p = 4.5e-72; strict cross-fold Fold A vs Fold B rho = +0.102, p = 1.1e-17), with both families adding an identical +0.040 residual Dark Matter and jointly amplifying anaphoric back-reference (#7468, +0.429 Qwen / +0.412 Llama) and modulo checks (#13591, +0.420 / +0.304).

Finally, does freezing a 2025 Gemma-3 SAE blind us to newer universal concepts? Residualizing Qwen3-8B L29 against full dense Gemma-3-4B L22 (which explains R^2 = 0.357, leaving 64.3% Dark Matter), training a 2,048-feature TopK (k = 32) residual Delta_2k SAE on train_align (val_select R^2 = 0.116), and projecting all 21 other models yields 177 post-Gemma-3 universal features discovered on Fold A and 82 confirmed out-of-sample on Fold B (>= 2 non-Qwen 2025-2026 models with r >= 0.35). Fold-B modern-minus-early lift is +0.146 (95% CI [+0.124, +0.168], p < 1e-4), shared across R1-Distill-Llama (0.333), Gemma-4-E4B-it (0.326), OLMo-3-Think (0.325), and Qwen3.5-9B (0.322). Blinded Claude Haiku 5.5 labeling of the top 150 Delta_2k features (0 errors) shows enrichment in multilingual (51/150) and code/math (47/150) structure (such as math word-problem syntax Delta#297 and Python __init__ structure Delta#1626), but much lower monosemanticity (79% rated Mono 1-2) than Gemma Scope 2's 100B-token SAE, indicating that cleanly disentangling post-Gemma-3 universal subspaces requires a larger-corpus residual SAE.

![Figure 6: Universal Concept Genealogy (2019–2026) & Post-Training Divergence](figures/fig6_concept_genealogy.svg)

| Date | Model (`22/22` Frozen `76,583`-Anchor Intersection) | Regime | Params | Layer (`l*`/65%) | All Med `r` | `Q_Univ` (`l*`/65%) | `r ≥ 0.45` | Dark Matter |
|---|---|---|---:|---|---:|---:|---:|---:|
| 2019-11 | `gpt2_xl` | base | 1.5B | L28 / L31 | `0.395` | `0.554` / `0.559` | `38.6%` | `0.600` |
| 2021-06 | `gpt_j_6b` | base | 6.0B | L14 / L18 | `0.491` | `0.644` / `0.685` | `49.8%` | `0.668` |
| 2022-05 | `opt_6.7b` | base | 6.7B | L21 / L21 | `0.451` | `0.603` / `0.603` | `44.6%` | `0.693` |
| 2023-02 | `pythia_6.9b` | base | 6.9B | L26 / L21 | `0.502` | `0.649` / `0.670` | `53.7%` | `0.620` |
| 2023-07 | `llama2_7b_base` → `llama2_7b_chat` | base → chat | 7.0B | L26 / L21 | `0.485` → `0.448` | `0.630` → `0.602` | `50.3%` → `43.6%` | `0.829` → `0.839` |
| 2023-12 | `mistral_7b_it` | instruct | 7.2B | L26 / L21 | `0.537` | `0.680` / `0.710` | `59.7%` | `0.643` |
| 2024-07 | `gemma2_9b_it` *(same family)* | instruct | 9.2B | L30 / L27 | **`0.649`** | **`0.767`** / `0.761` | **`75.2%`** | **`0.503`** |
| 2024-07 | `llama31_8b_base` → `llama31_8b_it` | base → it | 8.0B | L16→L26 / L21 | `0.562` → `0.523` | `0.701` → `0.662` *(65%: `0.740`)* | `61.2%` → `55.0%` | `0.596` → `0.640` |
| 2024-09 | `qwen25_7b_base` → `qwen25_7b_it` | base → it | 7.6B | L20→L22 / L18 | `0.548` → `0.570` | `0.690` → `0.700` | `58.4%` → `64.5%` | `0.535` → `0.580` |
| 2025-01 | `qwen25_math_7b` → `r1_distill_qwen` | math → R1 | 7.6B | L20→L22 / L18 | `0.511` → `0.522` | `0.664` → `0.666` | `52.3%` → `55.1%` | `0.557` → `0.597` |
| 2025-01 | `r1_distill_llama` *(from Llama-3.1 Base)* | R1 think | 8.0B | L19 / L21 | `0.568` | `0.707` / `0.707` | `63.9%` | `0.636` |
| 2025-04 | `qwen3_8b_base` → `qwen3_8b` | base → think | 8.2B | L29 / L23 | `0.574` → `0.583` | `0.709` → `0.715` | `65.1%` → `65.6%` | `0.653` → `0.667` |
| 2025-11 | `olmo3_7b_base` → `it` / `think` | base → it / think | 7.0B | L21 / L23 | `0.581` → `0.528` / `0.579` | `0.711` → `0.669` / `0.704` | `63.6%` → `55.3%` / `63.2%` | `0.652` → `0.727` / `0.673` |
| 2026-02 | **`qwen35_9b`** *(Hybrid Gated DeltaNet)* | think | 9.0B | L21 / L21 | **`0.603`** | **`0.731`** / `0.731` | **`69.5%`** | **`0.533`** |
| 2026-03 | `gemma4_e4b_it` *(Eff-4B PLE, w/ `<bos>`)* | instruct | ~4B eff | L34 / L27 | `0.482` | `0.619` / `0.615` | `52.1%` | `0.555` |

---

## 8. Practical Uses, Circuit Tracing, and Limits

Universal SAEs give you a zero-cost way to monitor concepts across model families and architectures. A 2 minute Ridge regression maps your new model’s activations into 4,298 pre-labeled features (0.80–0.92 paraphrase AUROC). You can also use them to automatically diff models, exposing tokenizer splits and post-training behavioral scars without labels.

Because the forward map is linear, you get exact closed-form readout directions v_j = W_fwd @ w_enc inside any target model. This enables fast gradient attribution patching onto native attention heads and MLPs for circuit tracing.

You can train fast Residual Gap-Filler Delta-SAEs that recover 86.6% of live cross-entropy in seconds, while keeping the universal backbone labeled. Finally, they provide model-agnostic, auditable sparse indexing for semantic retrieval.

Single-layer reverse-Ridge causal steering fails (0% lift on Qwen and Llama). 16k universal bottlenecks lose arbitrary proper nouns during free-running generation (suggesting hybrid concept-plus-entity sketches or wider SAEs). Zeroing up to 20 features fails to erase broad concepts cleanly due to packet redundancy.

---

## Repository Structure

```text
run_platonic_scope.py              Part 1: 6-domain corpus, anchor alignment, M0–M4 translators, 2×2+Disagreement Atlas
run_v03_frontier_gate.py           Part 2: Adversarial Paraphrase-vs-Foil Gate & reverse-Ridge steering test
run_inkling_loop_delta.py          Part 3: Inkling-2-Mini 5-checkpoint loop trace & Residual Gap-Filler Delta-SAE
label_atlas_concepts.py            Part 6: Full-atlas blinded Haiku 5.5 labeling (N=8,081) & 200-feature held-out audit
cluster_atlas_taxonomy.py          Part 6: 54-subcluster semantic hierarchy & prevalence-controlled taxonomy stats
run_concept_genealogy.py           Part 7: 22-model 2019–2026 Universal Concept Genealogy & Frontier Delta_2k runner
label_delta2k_concepts.py          Part 7: Blinded Haiku 5.5 Batch labeler for Post-Gemma-3 Frontier Delta_2k features
build_figures.py                   Reproducible generator for figures/fig1..fig6.svg from frozen JSON results
build_repo_docs.py                 Reproducible generator for README.md, GitHub Pages index.html & PlatonicScope.pdf
viewer/                            Interactive 8,081-feature Concept Atlas & Chronological Universal Neurons viewer
figures/                           Publication SVG figures (fig1..fig6.svg)
results/                           Frozen JSON/NPZ result summaries and corpus manifest
sparse_neuralese/                  Part 4: SparseNeuralese v0.2–v0.4 preregistrations, runners, judges & summaries
PREREG_*.md / *_REPORT.md          Locked preregistrations and detailed stage reports
```

### Quickstart (Local Interactive Atlas Explorer)

```bash
python3 viewer/serve.py
# Open http://127.0.0.1:8765 (live Neuronpedia proxy + interactive 8,081-feature scatter & tour cards)
```

### Citation

```bibtex
@misc{spainenriquez2026platonicscope,
  author       = {Nicolas Spain-Enriquez},
  title        = {PlatonicScope: Universal Sparse Autoencoder Transplantation Across Model Families, Looped MoEs, Residual Gap-Fillers, and Sparse Neuralese},
  year         = {2026},
  howpublished = {\url{https://github.com/unkarelian/PlatonicScope}}
}
```
