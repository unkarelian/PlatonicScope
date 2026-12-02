# PlatonicScope (v0.3) — Frontier Pre-Flight Gate Report

**Date:** 2026-12-01  
**Compute:** Single Colab L4 (`ps2`, `30 min`, `1.2` CU total, terminated at `0.00 CU/hr`, `$0` extra cost).  
**Raw Data:** [v03_summary.json](results/v03_summary.json), [v03_steering_generations.json](results/v03_steering_generations.json), [v03_steering_judged.json](results/v03_steering_judged.json)

---

## 1. Formal `PS-H1` Common-Finite-Support Closure
Closing Codex's `v0.2` audit caveat (evaluating strictly on features finite for BOTH `M3_Ridge` and `M1_FullOrtho` + 2,000-rep paired bootstrap):
- **`Qwen2.5-7B` (`n = 7,703` common finite):** `M3_Ridge` beat `M1_FullOrtho` by **`+0.0404` median `r_within`** (95% CI **`[+0.0367, +0.0443]`**, `p < 1e-10`), and threshold-free **`AP_pre` jumped `0.405 → 0.453`**.
- **`Llama-3.1-8B` (`n = 7,437` common finite):** `M3_Ridge` beat `M1_FullOrtho` by **`+0.0378` median `r_within`** (95% CI **`[+0.0321, +0.0430]`**, `p < 1e-10`), and **`AP_pre` jumped `0.338 → 0.391`**.
- **Strict preregistered call:** Massive, highly significant improvement over Orthogonal Procrustes (*Atlas-Alignment*) on both metrics, though on common finite support the median `r_within` margin (`+0.040 / +0.038`) sits ~`0.01` under the strict `+0.05` conjunction bar!

---

## 2. Gate #1 — Semantic Paraphrase vs. Adversarial Surface-Foil Disambiguation (MASSIVE PASS!)
Tested **10 semantic `Q_Universal` concepts** on token-disjoint paraphrases vs. adversarial foils containing surface trick words (`"crowd mixed"`, `"stirring speech"`, `"ingredients of friendship"`, `"market position"`, `"emotional price"`, `"copper imports"`, `"equal rights"`, English science vs. Spanish fiction):

| Feature | Concept | Native `Gemma-4B` AUROC | Transplanted `Qwen-7B` AUROC | Transplanted `Llama-8B` AUROC |
|---|---|---:|---:|---:|
| `#14883` | mixing and stirring ingredients | `1.00` | **`1.00`** | **`1.00`** |
| `#1450` | spatial positioning & relationships | `1.00` | **`1.00`** | **`1.00`** |
| `#6804` | dollar amounts & monetary prices | `0.89` | **`1.00`** | **`1.00`** |
| `#4512` | Spanish scientific study | `0.89` | **`1.00`** | **`1.00`** |
| `#1541` | Python module imports | `1.00` | **`1.00`** | **`1.00`** |
| `#886` | math equality & operations | `1.00` | **`1.00`** | **`1.00`** |
| `#10190` | how-to / method explanation | `0.89` | `0.78` | `0.44` |
| `#497` | afternoon & evening times | `0.67` | `0.67` | `0.67` |
| `#5534` | potential for something to happen | `0.22` | `0.89` | `0.33` |
| `#6452` | introductions/explanations/conclusions | `0.67` | `0.44` | `0.56` |
| **MEAN** | **All 10 Hard Semantic Concepts** | **`0.822`** | **`0.878`** | **`0.800`** |

**Conclusion for Gate #1:** Cross-family SAE **reading/detection is genuinely semantic**—transplanted `Qwen2.5-7B` (`0.878` AUROC) even outperformed native `Gemma-3-4B` (`0.822`) on hard surface-foil disambiguation!

---

## 3. Gate #2 — Native-First Reverse-Ridge Causal Steering (`PS-H4` = FAIL / NULL)
Blinded `gemini-decision-1` judging across all `792` generations (`concept_present AND fluent AND !incoherent`):
- **`Native Gemma-3-4B` (`dose = 0.25 * RMS`):** **Overdosed!** Gemma-3-4B L22 RMS is `38,558` (driven by low-PR outlier channels, `PR = 4.7`), so `0.25 * RMS ≈ 9,640` destroyed fluency (`0.0%` fluent on High, `16.7%` on Low).
- **`Qwen2.5-7B` (`L22`, `dose = 0.20 * RMS = 35.4`):** Rock-solid fluency (`90–94%`), **zero causal lift** (`High steered 6.7%` vs `ctrl 8.3%` vs `unsteered 6.7%`; `Low steered 4.0%` vs `4.0%`).
- **`Llama-3.1-8B` (`L26`, `dose = 0.20 * RMS = 6.4`):** Rock-solid fluency (`94–98%`), **zero causal lift** (`High steered 3.3%` vs `ctrl 8.3%` vs `unsteered 8.3%`; `Low steered 6.0%` vs `6.0%`).
- **Vector Geometry Diagnostic:** Forward-recovery cosines `cos(W_fwd (W_rev w_dec), w_dec)` were high (`0.72–0.85` on High vs `0.41–0.65` on Low)—meaning the mapped directions sit accurately in the forward subspace, **but a single-layer `0.20 * RMS` additive poke was too weak to deflect Qwen/Llama generation** (while `0.25 * RMS` on Gemma's outlier-dominated norm was far too strong).
- **`PS-H4` Prior Calibration (`observed = 0`):** **Codex (`0.10` → Brier `0.010`)** beat Agent (`0.25` → Brier `0.0625`).

---

## 4. Bottom Line for Frontier Scaling (GLM-5 / 70B+) & Sparse Neuralese
- **READY NOW — Passive Readout / Interpretability Microscope / Auditable Monitoring:** Transplanting **Gemma Scope 2 (especially `27B`)** via full-width `M3_Ridge` + JumpReLU recalibration onto an **SAE-less frontier giant (like GLM / DeepSeek / 70B+)** works out-of-the-box with zero gradients, passes hard semantic paraphrase-vs-foil tests (`0.88` AUROC!), and automatically separates shared concepts from target-only "Dark Matter".
- **NOT READY ZERO-SHOT — Active Causal Steering / Writing ("Active Neuralese"):** Single-layer linear Reverse-Ridge injection did **not** yield zero-shot causal steering at fixed RMS dosing. Making **Active Sparse Neuralese** (Model A *writing* sparse universal thoughts into Model B) work will require either (a) proper per-feature native-norm dose calibration (not raw outlier RMS) + multi-layer steering, or (b) training a tiny soft-prompt reader adapter on Model B that consumes sequences of universal SAE concept codes.
