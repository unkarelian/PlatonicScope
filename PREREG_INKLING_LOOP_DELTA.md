# PREREG_INKLING_LOOP_DELTA (v0.1 — LOCKED BEFORE EXECUTION)

**Project:** PlatonicScope × Inkling-2-Mini — Cross-Architecture Universal Concept Tracing Across Loop Passes (Pass 1 → Pass 2 → Pass 3) & Residual "Gap-Filler" Delta-SAE  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Date:** 2026-12-01

---

## 1. Scientific Questions

1. **Cross-Architecture Universality (Dense Transformer → Looped MoE):** Does a **looped Mixture-of-Experts model** (`thinkingmachines/Inkling-2-Mini`: 24 physical layers, `hidden_size=2304`, layers `6–17` looped 3×, 8/128 experts, attention residuals) still map cleanly via closed-form Ridge into our frozen `Gemma-3-4B-IT` Layer 22 Gemma Scope 2 SAE (`4,298` `Q_Universal` features)?
2. **Watching a Looped Transformer "Think" Across Loop Passes (`Pass 1 → Pass 2 → Pass 3`):**
   - Hook 5 anatomical checkpoints in `Inkling-2-Mini` on our locked `1,200`-doc 6-domain `PlatonicScope` corpus (`corpus_manifest.json`):
     - `L5` (pre-loop entry)
     - `L17_P1` (end of Loop Pass 1)
     - `L17_P2` (end of Loop Pass 2)
     - `L17_P3` (end of Loop Pass 3)
     - `L22` (post-loop late exit)
   - Measure:
     - **A. Feature-level alignment (`r_within`, `AP_pre`, `F1`) across `L5 → L17_P1 → L17_P2 → L17_P3 → L22`**, plus cross-family rank correlation `Spearman ρ(Inkling, Qwen/Llama)`!
     - **B. Shared-Subspace / Rotation Test:** Fit Ridge `W_fwd` **ONLY on `L17_P1`** and apply it **zero-shot** to `L17_P2` and `L17_P3` (vs. per-pass refit Ridge) — does looping stay in one shared concept coordinate system, or rotate into a new subspace each pass?
     - **C. Concept Trajectory (`Pass 1 → Pass 3`):** Which domain/concept families peak early (`L17_P1`) vs. sharpen across passes (`L17_P3 - L17_P1`)? Also run our adversarial **Paraphrase vs. Surface-Foil Gate (`v0.3` Gate 1)** across `L5 → L17_P1 → L17_P2 → L17_P3 → L22`!
3. **Filling in the Gaps ("Gap-Filler" Residual Delta-SAE on `Inkling-2-Mini`):**
   - On `Inkling`'s best-aligned layer (`L17_P3` or `L22`, `d = 2304`):
     1. **Frozen Universal Backbone (`4,298` `Q_Universal` features):** Fit closed-form linear decoder `W_dec_univ: (4298, 2304)` on `train_align` to reconstruct `h_Inkling` from frozen transplanted universal activations $z_{\text{univ}}$. Measure held-out `test_eval` variance explained **`R²_univ`** and **normalized MSE**.
     2. **Gap-Filler Delta-SAE (`2,048` TopK features, `k = 32`):** Train a tiny TopK SAE strictly on the unexplained residual $r(x) = h_{\text{Inkling}}(x) - \hat{h}_{\text{univ}}(x)$ on `train_align + val_select + val_calib` (~45k+ anchored tokens + dense non-anchored tokens from `train_align` docs = ~150k tokens!), evaluated strictly on held-out `test_eval`!
     3. **Matched Compute/Capacity Controls on IDENTICAL tokens & `test_eval`:**
        - **`Scratch_2k` (`2,048` TopK, `k = 32`):** Trained from scratch directly on raw `h_Inkling` (same params/steps as Delta-SAE!).
        - **`Scratch_6k` (`6,346` TopK, `k = 64`):** Equal total width & active budget (`4,298 + 2,048`) trained from scratch directly on raw `h_Inkling`!
        - **`Grafted_Univ4k_Plus_Delta2k`:** Frozen `Q_Universal` (`4,298`, already Neuronpedia-labeled!) + `Delta_2k` (`2,048`, `k = 32`)!
     4. **Downstream Logit-KL / CE Fidelity Check:** Splice `h_hat` back into `Inkling-2-Mini` at that layer on held-out `test_eval` docs and measure **KL divergence** & **ΔCE (nats)** against clean `Inkling` logits for `Univ4k_only`, `Scratch_2k`, `Scratch_6k`, and `Grafted (Univ4k + Delta2k)`!
     5. **Gap-Feature Interpretability Audit:** Extract top-activating `annot_pool` contexts for the highest-variance `Delta_2k` features (disjoint from train/test!) to see what `Inkling`-specific concepts live inside the gaps!

---

## 2. Locked Hypotheses & Pre-Execution Priors

| ID | Locked Criterion | Agent Prior |
|---|---|---:|
| **`IK-H1`** | **Cross-Architecture Universality:** `Inkling-2-Mini`'s best checkpoint (`L17_P3` or `L22`) achieves median `r_within >= 0.45` across all active features (and `>= 0.55` on `Q_Universal`) + cross-family `Spearman ρ(Inkling, Qwen/Llama) >= 0.70` ($p < 0.001$). | **0.80** |
| **`IK-H2`** | **Loop Evolution (`P1 → P3`):** Semantic alignment (`Q_Universal` median `r_within` AND adversarial paraphrase-vs-foil AUROC) improves strictly from `L5 → L17_P1 → L17_P2/P3` ($\Delta r_{\text{within}} \ge +0.03$ from `L17_P1` to `L17_P3`, $p < 0.001$). | **0.70** |
| **`IK-H3`** | **Shared Loop Geometry vs. Rotation:** A Ridge map fit ONLY on `L17_P1` retains $\ge 75\%$ of per-pass refit `r_within` when applied zero-shot to `L17_P2` and `L17_P3` (testing whether looped passes operate in one stable coordinate frame!). | **0.60** |
| **`IK-H4`** | **Gap-Filler Delta-SAE Reconstruction & Fidelity:** `Grafted (Frozen Univ4k + Delta2k)` beats BOTH `Univ4k_only` (by $\ge +0.15$ `R²`) AND matched-training-cost `Scratch_2k` (by $\ge +0.05$ `R²` AND lower logit KL on held-out `test_eval`, $p < 0.001$) — while keeping `4,298` already-labeled Platonic features intact! | **0.85** |
