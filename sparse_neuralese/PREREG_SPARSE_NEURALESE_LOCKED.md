# PREREG_SPARSE_NEURALESE_LOCKED (v0.2 — LOCKED POST-CODEX AUDIT)

**Project:** SparseNeuralese — Zero-Shot-at-Reader Cross-Family Latent Communication via an Auditable Universal SAE Bottleneck  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Date:** 2026-12-01  
**Status:** **LOCKED BEFORE EXECUTION** (incorporates all 5 structural fixes from independent `gpt-6.2-sol` Codex pre-execution review of `v0.1`).

---

## 1. Scientific Question & Scope Statement

Can a **frozen receiver LLM (`Qwen/Qwen2.5-7B-Instruct`)** equipped with a **tiny learned Layer-0 Reader Adapter (`~12.1M` params)** trained **strictly on `Gemma-3-4B-IT` as sender** through a **frozen, Neuronpedia-labeled Universal SAE bottleneck (`4,298` `Q_Universal` Gemma Scope 2 features)** understand compressed **8-slot Sparse Neuralese packets** emitted **zero-shot at the reader by a third model family (`Llama-3.1-8B-Instruct`)**—beating sender-matched shuffled controls, competing fairly against raw and adapted equal-budget **8-token English text** controls, showing a causal **2×2 `Sender × Mask` interaction** favoring `Q_Universal` features over prevalence-matched low-transfer features, and responding predictably to **non-circular mid-flight concept surgery**?

> **Scope clarification (Codex Catch #1):** The `4,298` `Q_Universal` feature mask is a **fixed upstream artifact from `PlatonicScope v0.2`** (`corpus_manifest.json`), which used `Gemma-3-4B`, `Gemma-3-12B`, `Qwen2.5-7B`, and `Llama-3.1-8B` to discover cross-family universal features. Accordingly, `SN-H2` tests **zero-shot sender swap at the reader** (`Llama-3.1-8B` is never seen during Reader Adapter training, and all Neuralese train/dev/test passages are strictly deduplicated against `corpus_manifest.json`), not zero-shot discovery of the universal mask itself.

---

## 2. Exact Upstream Refit & Frozen Masks

1. **Frozen Feature Masks (`/home/aureal/Projects/SparseNeuralese/data/feature_masks.json`):**
   - **Primary Universal Bottleneck:** Exact `4,298` `Q_Universal` feature IDs locked from `PlatonicScope v0.2` (`Gemma Scope 2`, `google/gemma-scope-2-4b-it`, `resid_post/layer_22_width_16k_l0_medium`).
   - **Equal-Width Matched H3 Cohort (`N = 625` per mask, 1:1 matched on `log(prev_nat)` and `log(pos_docs + 1)`):**
     - `h3_univ_matched_ids` (`625` `Q_Universal` features): median `prev_nat = 0.00247`, mean `prev_nat = 0.00361`, median `pos_docs = 25.0`, median `r_within(Llama) = 0.656`.
     - `h3_nonuniv_matched_ids` (`625` active non-universal features with `r_within(Llama) <= 0.20`): median `prev_nat = 0.00247`, mean `prev_nat = 0.00361`, median `pos_docs = 25.0`, median `r_within(Llama) = 0.136`.
2. **Deterministic Upstream Llama Translator Refit:**
   - Using the exact `PlatonicScope v0.2` alignment corpus (`corpus_manifest.json`, `1,200` docs: `800` train / `200` `val_calib` / `200` verify), deterministically refit full-width Ridge `W_fwd` (`unsloth/Meta-Llama-3.1-8B-Instruct` L26 → `unsloth/gemma-3-4b-it` L22, `λ` selected on `val_calib`), JumpReLU threshold recalibration (`val_calib`), and positive chunk-max median scales (`s_j^G`, `s_j^L`) strictly on upstream `val_calib`.
   - Record refit verification metrics (`r_within` on verify split, `Q_Universal` median `r`, and `L0`) before proceeding.

---

## 3. Strictly Deduplicated Multi-Domain Dataset (`train 2,400 / dev 200 / test 300`)

- **Primary Task:** Given only the 8-slot packet (or 8-token text baseline), produce an accurate **1–2 sentence factual summary** of the hidden passage (gold human-written summary separated cleanly from source passage — zero target leakage!).
- **Four Balanced Domains (`600` train / `50` dev / `75` test each):**
  1. `news`: `abisee/cnn_dailymail` (`3.0.0`) — passage = article body (`140–300` words); target = highlights.
  2. `wiki`: `wikimedia/wikipedia` (`20231101.en`) — passage = article body strictly *after* the lead paragraph (`140–300` words); target = lead 1–2 sentences (zero verbatim overlap).
  3. `code`: `iamtarun/python_code_instructions_18k_alpaca` — passage = Python solution code (`60–260` words); target = concise task description (`instruction` + `input`).
  4. `science_math`: `allenai/sciq` + `openai/gsm8k` (`main`) — passage = scientific support paragraph or worked math solution (`80–260` words); target = concise question + answer summary.
- **Deduplication Guard:** All `2,900` Neuralese passages are deduplicated against every document in `PlatonicScope/results/corpus_manifest.json` and against each other via exact normalized 64-char prefix AND 6-word shingle Jaccard `< 0.25`.

---

## 4. Frozen Packet Operator & Preflight Gate (BEFORE Training Qwen)

Given passage text $P$ of character length $L$ and feature mask $M$ ($|M| \in \{4298, 625\}$):
1. Partition $[0, L)$ into `K = 8` equal-character spans $S_k = [\lfloor kL/8 \rfloor, \lfloor (k+1)L/8 \rfloor)$.
2. Run sender once (`logits_to_keep=1`, residuals in `bf16` → `fp32` SAE encode; `Llama` via `W_fwd` + `val_calib` JumpReLU thresholds).
3. Assign each token at index `t >= 8` (skipping BOS/initial sink tokens) to span $k$ containing its character end offset (`offset_mapping[t][1] - 1`, clamped to `[0, L-1]`).
4. Max-pool positive post-JumpReLU activations per span: $m_{k,j} = \max_{t \in S_k} a_{t,j}$ (`0` if span has no tokens `t >= 8`).
5. Apply per-feature scale normalization:
   $$u_{k,j} = \min\!\left(\log\!\left(1 + \frac{m_{k,j}}{s_j}\right),\, 4.0\right)$$
   where $s_j$ is the positive chunk-max median of feature $j$ on upstream `val_calib` chunks (with min-support fallback to the median positive chunk-max across all active features when `< 5` positive calibration chunks exist, floored at `1e-3`).
6. Keep **at most the top-64 strictly positive entries** ($u_{k,j} > 0$) per slot $k$, zeroing the rest (preserving genuine zeros; never promoting zero features into top-64).

**Preflight Packet Correspondence Gate (evaluated on `dev`, `n = 200`, BEFORE training Qwen):**
- Assert 100% finite packets (0 NaN/Inf) and `< 5%` empty slots for both Gemma and Llama.
- Require statistically significant ($p < 0.001$) positive paired advantage of same-passage `(Gemma, Llama)` packets over within-domain length-matched wrong-passage pairs on BOTH **mean same-slot cosine similarity** and **mean same-slot support Jaccard**. If this gate fails, STOP and diagnose upstream translation before training any reader!

---

## 5. Reader Adapter, Controls, and Evaluation Protocol

1. **Frozen Receiver:** `Qwen/Qwen2.5-7B-Instruct` (`bf16`, 100% frozen).
2. **Main Reader Adapter $f_\phi$ (`~12.1M` params):**
   - `Linear(4298, 1536) -> GELU -> LayerNorm(1536) -> Linear(1536, 3584)` + learned `pos_emb[0..7]` (`8 × 3584`) + learnable `out_scale` initialized to Qwen's `embed_tokens` RMS.
   - Input layout: `[chat_header] + "<|neuralese|>" + [e_1..e_8] + "</|neuralese|>\nSummarize the hidden passage in 1-2 factual sentences." + [assistant_header]`.
   - Trained **strictly on `Gemma-3-4B-IT` packets** (`2,400` train passages, AdamW `lr=3e-4`, cosine decay, `4` epochs, batch size `16`, feature dropout `p=0.15` + multiplicative Gaussian noise `N(1, 0.15^2)` clamped $\ge 0$; checkpoint selected by best `dev` Gemma NLL).
3. **2×2 `Sender × Mask` H3 Readers (`625 -> 1536 -> 3584`):**
   - Identical architecture/hyperparameters trained strictly on Gemma packets for `h3_univ_matched_ids` (`f_phi^{Univ625}`) and `h3_nonuniv_matched_ids` (`f_phi^{NonUniv625}`).
   - Evaluated on all 4 cells (`Gemma_Univ625`, `Llama_Univ625`, `Gemma_NonUniv625`, `Llama_NonUniv625`), each paired with its own sender-and-mask-matched shuffle.
4. **Fair Controls on Exact Same `n = 300` Held-Out Test Passages:**
   - `A0_NoContext`: Frozen Qwen with empty context.
   - `A0_ZeroPacket`: `f_phi` fed 8 all-zero packets (isolates pure adapter target-style adaptation!).
   - `A1_Shuffled_Gemma` / `A1_Shuffled_Llama`: Domain-and-length-matched derangements (averaged over 3 fixed derangements for NLL; derangement 0 for generation), strictly sender-matched!
   - `A2_First8_raw` & `A2_First8_adapted`: Exact 8 Qwen token IDs (first 8 tokens of passage), evaluated both raw and with a matched-capacity Layer-0 residual text adapter trained on identical `(First8 -> target summary)` train pairs!
   - `A2_Keywords8_raw` & `A2_Keywords8_adapted`: Exact 8 Qwen token IDs from top TF-IDF keywords (IDF fit strictly on the `2,400` train passages), evaluated both raw and adapted!
   - `A3_Gemma_SameSender`: 8 universal packets from `Gemma-3-4B`.
   - `A4_Llama_ZeroShot`: 8 universal packets from unseen `Llama-3.1-8B` fed zero-shot into `f_phi`.
5. **Non-Circular Mid-Flight Concept Surgery (`SN-H5`, `n = 80` Llama test passages):**
   - **Independent Concept Discovery:** Score all `4,298` `Q_Universal` features on 6 independent synthetic probe/foil suites (`Python/code`, `money/finance`, `sports/athletics`, `medicine/biology`, `politics/law`, `food/cooking`; 12 positive + 12 contrastive foil sentences each, 100% disjoint from eval data) under BOTH Gemma and Llama. Lock for each concept:
     - `Top5` cluster: top-5 `Q_Universal` features by Llama probe AUROC & gap (`SN-H5a`).
     - `Full` cluster: up to top-20 `Q_Universal` features with probe `AUROC >= 0.85` on both Gemma and Llama (`SN-H5b`).
   - **Zero Post-Selection Bias Passage Selection:** Across the `300` test passages, select `n = 80` `(passage, concept)` cases strictly by **Llama packet cluster activation mass** (top passages where the concept cluster is active in Llama's packet, BEFORE generating Qwen's reply!).
   - **Ablation & Matched Random Control:** Zero active cluster entries **after** top-64 (NO refilling). For each case, construct a **matched random ablation** zeroing the exact same number of non-target active entries in the exact same slots, greedily matched on activation magnitude $u_{k,j}$ and native log-prevalence!
   - Score `(unedited, top5_ablated, cluster_ablated, random_top5_ablated, random_cluster_ablated)` blindly via `gemini-decision-1` (`"type": "noul"`) on `target_concept_present`, `unrelated_detail_retained`, and `fluent`.
6. **Blinded Evaluation & Inference:**
   - All `300 × arms` generated summaries (greedy decoding, `max_new_tokens=72`) are blinded and shuffled before `gemini-decision-1` `"type": "noul"` judging (`topic_match`, `detail_match`, `hallucination_free`, `fluent`).
   - Paired document-clustered bootstrap (`B = 2,000`, seed `42`) for all 95% CIs and two-sided p-values.

---

## 6. Locked Hypotheses & Pre-Execution Priors (Agent vs. Codex)

| ID | Locked Confirmatory Criterion | Agent Prior | Codex Prior |
|---|---|---:|---:|
| **`SN-H1`** | `A3_Gemma` beats `A1_Shuffled_Gemma` by $\ge +0.35$ nats NLL AND $\ge +40$ pp blinded `topic_match` ($p < 0.001$). | **0.90** | **0.65** |
| **`SN-H2`** | `A4_Llama_ZeroShot` beats `A1_Shuffled_Llama` by $\ge +0.20$ nats NLL AND $\ge +25$ pp `topic_match` ($p < 0.001$), AND point retention $\ge 60\%$ of `A3_Gemma`'s lift over `A1_Shuffled_Gemma` on BOTH NLL and `topic_match` (paired CI for `Llama_lift - 0.60*Gemma_lift` reported). | **0.65** | **0.35** |
| **`SN-H3`** | On the 625-matched 2×2 cohort, excess transfer penalty interaction $\Delta_{\text{int}} = (\text{Lift}_G - \text{Lift}_L)_{\text{NonUniv}} - (\text{Lift}_G - \text{Lift}_L)_{\text{Univ}}$ is $\ge +0.08$ nats NLL ($p < 0.01$) AND $\ge +10$ pp `topic_match` ($p < 0.01$). | **0.60** | **0.25** |
| **`SN-H4a`** | `A4_Llama_ZeroShot` beats **`A2_First8_adapted`** on blinded `topic_match` ($p < 0.05$). | **0.60** | **0.55** |
| **`SN-H4b`** | `A4_Llama_ZeroShot` beats **`A2_Keywords8_adapted`** on blinded `topic_match` ($p < 0.05$). | **0.30** | **0.25** |
| **`SN-H5a`** | Top-5 preselected concept ablation reduces `target_concept_present` by $\ge 15$ pp vs. matched random ablation ($p < 0.01$, `n = 80`) with `unrelated_detail_retained` drop $\le 10$ pp. | **0.30** | **0.15** |
| **`SN-H5b`** | Full preselected concept-cluster ablation ($\le 20$ features) reduces `target_concept_present` by $\ge 20$ pp vs. matched random ablation ($p < 0.01$, `n = 80`) with fluency $\ge 85\%$. | **0.55** | **0.35** |
