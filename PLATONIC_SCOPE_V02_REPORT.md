# PlatonicScope (v0.2) — Completed Pilot Report & Codex Audit

**Date:** 2026-12-01  
**Preregistration:** [PREREG_PLATONIC_SCOPE_LOCKED.md](PREREG_PLATONIC_SCOPE_LOCKED.md) (`v0.2`)  
**Colab Notebook:** [PlatonicScope_Pilot.ipynb](PlatonicScope_Pilot.ipynb)  
**Figure:** [platonic_scope_atlas.png](results/platonic_scope_atlas.png)  
**Compute:** Single Colab A100-40GB (`ps1`, `11.3` CU total, terminated cleanly at `0.00 CU/hr`, `$0` extra cost).

---

## 1. Preflight Gate 0 & Cross-Tokenizer Alignment
- **Corpus:** `1,200` docs across `6` domains (`76,787` exact cross-tokenizer character-end anchors skipping token index `< 8`). Mean anchor retention: `dialogue 94.3%`, `encyclopedic 93.4%`, `fiction 91.4%`, `multilingual 84.7%`, `math 83.6%`, `code 77.7%`.
- **Preflight Gate 0 (`google/gemma-scope-2-4b-it`, `layer_22_width_16k_l0_medium`):** **PASS** — `mean L0 = 62.86` (nominal `60`), `R² = 0.7732`, `14,150/16,384` active features (`8,081` meeting the strict `test_eval` support filter `|F_active|`).

---

## 2. Translator Showdown (`test_eval`, `8,081` active features, within-doc centered `r_within`)

| Target (Layer) | Method | `R² (B→A)` | Raw `r_within` (`L0`) | Cal `r_within` (`L0`) | `AP_pre` | `F1` |
|---|---|---:|---:|---:|---:|---:|
| **`Gemma-3-12B` (`L28`)** | `M0_WithinDocNull` | `0.078` | `0.0678` (`4.7`) | `0.0097` (`73.2`) | `0.017` | — |
| | `M1_256PC` | `0.363` | `0.3319` (`23.6`) | `0.1906` (`56.8`) | `0.112` | — |
| | `M1_FullOrtho` (*Atlas-Alignment*) | `0.459` | `0.5662` (`39.8`) | `0.5688` (`61.2`) | `0.449` | — |
| | `M2_Whitened256` | `0.386` | `0.3322` (`29.7`) | `0.2108` (`58.5`) | `0.125` | — |
| | **`M3_Ridge` (Primary)** | **`0.625`** | `0.6140` (`34.5`) | **`0.6292`** (`60.8`) | **`0.526`** | — |
| | `M4_ResMLP` | `0.631` | `0.6166` (`35.1`) | `0.6312` (`60.9`) | `0.529` | — |
| **`Qwen2.5-7B` (`L22`)** | `M0_WithinDocNull` | `0.188` | `0.1887` (`2.6`) | `0.0367` (`56.7`) | `0.027` | — |
| | `M1_FullOrtho` (*Atlas-Alignment*) | `-0.003` | `0.4523` (`221.4`) | `0.5234` (`68.8`) | `0.404` | — |
| | **`M3_Ridge` (Primary)** | **`0.584`** | `0.5472` (`25.5`) | **`0.5753`** (`58.5`) | **`0.454`** | — |
| | `M4_ResMLP` | `0.596` | `0.5552` (`27.9`) | `0.5757` (`59.1`) | `0.453` | — |
| **`Llama-3.1-8B` (`L26`)** | `M0_WithinDocNull` | `0.188` | `0.1073` (`1.9`) | `0.0249` (`63.9`) | `0.021` | — |
| | `M1_FullOrtho` (*Atlas-Alignment*) | `0.016` | `0.4177` (`199.0`) | `0.4683` (`68.2`) | `0.338` | — |
| | **`M3_Ridge` (Primary)** | **`0.582`** | `0.4941` (`20.2`) | **`0.5240`** (`57.1`) | **`0.392`** | — |
| | `M4_ResMLP` | `0.596` | `0.5156` (`25.0`) | `0.5284` (`58.8`) | `0.400` | — |

---

## 3. Locked Hypothesis Verdicts & Calibration (Codex-Audited)

- **`PS-H1` (Ridge vs. Full-Ortho `≥ +0.05` on all 3 targets):** Point estimates clear `+0.05` on all 3 targets (**`+0.0604`**, **`+0.0519`**, **`+0.0557`**) and threshold-free `AP_pre` beats Ortho across the board; **pending formal document-clustered 2,000-rep bootstrap CI & common-finite-support sensitivity** (Codex catch: Ridge silenced ~640 rare features on Llama vs Ortho, `7,433` vs `8,077` finite).
- **`PS-H2` (Independent Cross-Fold Cross-Family Agreement `≥ 0.65`):** **CONFIRMED PASS** — `Spearman ρ_AB = 0.7314` (`n=7,211`), `ρ_BA = 0.7277` (`n=7,223`), full `ρ = 0.9096`; survives strict prevalence-quartile stratification (`0.560/0.556 → 0.609/0.604 → 0.735/0.737 → 0.888/0.878`).
- **`PS-H3` (`Q_Universal` vs. `Q_GemmaOnly`):** **UNEVALUABLE** per locked rule (`Q_GemmaOnly` had only `16` features `< 30` minimum cell count!).
  - **Exploratory finding:** `Q_Universal` (`4,298` features, `53.2%` of active features!) scored **`16.7%` (`10/60`)** blinded monosemantic interpretability vs. **`0.0%` (`0/60`)** for `Q_LocalNone` (two-sided Fisher exact **`p = 0.0013`**, caveat: prevalence-unmatched, positive-only snippets).
  - **`Q_CrossDisagree` (`58` features) unsupervised discovery:** Top features (`#2948`, `#662`, `#9606`, `#10631`) automatically isolated the **single-digit (`Gemma+Qwen`, `r = 0.72–0.96`) vs. 3-digit-chunk (`Llama-3.1`, `r = 0.00–0.12`) number tokenizer split** with zero labels!
- **`PS-H4` (Native-First Causal Steering):** Not yet run (required Gate #2 before frontier scaling).
- **`PS-H5` (Domain "Dark Matter", Unexplained Variance `1 - R²` / Residual `PR`, `A → B`):**
  - `Gemma-12B`: `35.8%–44.9%` (`PR = 8.0–16.5`)
  - `Qwen2.5-7B`: `51.7%–65.6%` (`PR = 285–523`, highest Dark Matter on **`math`: `65.6%`**!)
  - `Llama-3.1-8B`: `54.1%–78.9%` (`PR = 286–735`, highest Dark Matter on **`encyclopedic`: `78.9%`**!)
- **Brier Scores (`PS-H1` + `PS-H2`):** Agent v0.2 **`0.231`** (or `0.181` if `PS-H1` bootstrap fails) vs. Codex **`0.396`** (or `0.196`).

---

## 4. Codex-Audited 2-Step Gate Before Scaling to an SAE-Less Frontier Model (e.g. GLM-5 / 70B+ via Gemma Scope 2 27B)
1. **Semantic vs. Lexical Disambiguation on an SAE-Equipped Bridge:** Close `PS-H1`'s paired document bootstrap + common-finite-support check, test `google/gemma-scope-2-27b-it` on a native-SAE cross-family bridge, and verify transfer holds on **same-concept paraphrases with different tokens** (and rejects same-token foils with different meanings).
2. **Pass Native-First Causal Steering (`PS-H4`):** Confirm Reverse-Ridge mapped decoder vectors yield **≥ +15 pp** paired concept-and-fluency steering lift (`p < 0.01`) over prevalence- and scale-matched low-transfer features and unrelated controls before committing compute to a frontier giant.
