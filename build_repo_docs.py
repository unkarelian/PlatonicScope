#!/usr/bin/env python3
"""Build README.md and standalone GitHub Pages index.html from verified prose and frozen JSON summaries."""
import html
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/home/aureal/Projects/PlatonicScope")
DRAFTS = json.load((ROOT / "paper_sections.json").open(encoding="utf-8"))


def clean_prose(sid, txt):
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
    drop_prefixes = (
        "Part 1:",
        "Part 3B:",
        "Transplanting the Frozen Universal SAE",
        "Rotation and Concept Shift Between Loop Passes",
    )
    cleaned = []
    for ln in lines:
        if any(ln.startswith(p) for p in drop_prefixes):
            continue
        if ln in ("What this is useful for right now", "What we haven’t solved yet", "What we haven't solved yet"):
            continue
        if ln.startswith("SparseNeuralese v0.3: "):
            ln = ln[len("SparseNeuralese v0.3: "):]
        idx_f3 = ln.find(" Figure 3: Residual gap-filling")
        if idx_f3 != -1:
            ln = ln[:idx_f3]
        # Strip meta-process / audit / Brier clauses so the paper reads as a standard research paper
        ln = ln.replace(
            "Each stage is preregistered prior to GPU execution and independently audited by an adversarial reviewer (Codex gpt-6.2-sol) with pre-registered probability forecasts scored by Brier score.",
            "Each stage is preregistered prior to execution, with all code and frozen result summaries released alongside the paper.",
        )
        ln = re.sub(r";\s*Codex prior[^)]*\)", ")", ln)
        ln = re.sub(r";\s*Codex Brier[^)]*\)", ")", ln)
        ln = ln.replace("RMS=38,558", "RMS = 38,558")
        cleaned.append(ln)
    return "\n\n".join(cleaned)


S = {k: clean_prose(k, v["text"]) for k, v in DRAFTS["sections"].items()}
S["sec_neuralese"] = S["sec_neuralese_v02"] + "\n\n" + S["sec_neuralese_v03"]


def para_html(text):
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    return "\n".join(f"<p>{html.escape(p)}</p>" for p in parts)


def build_readme():
    md = f"""# PlatonicScope: Universal Sparse Autoencoder Transplantation Across Model Families, Looped MoEs, Residual Gap-Fillers, and Sparse Neuralese

**Author:** Nicolas Spain-Enriquez ([@unkarelian](https://github.com/unkarelian))  
**Paper & Figures:** [https://unkarelian.github.io/PlatonicScope/](https://unkarelian.github.io/PlatonicScope/) ([PDF](https://unkarelian.github.io/PlatonicScope/PlatonicScope.pdf)) · **Interactive 8,081-Feature Concept Atlas:** [https://unkarelian.github.io/PlatonicScope/viewer/](https://unkarelian.github.io/PlatonicScope/viewer/) · **Chronological Universal Neurons (2019–2026):** [https://unkarelian.github.io/PlatonicScope/viewer/genealogy.html](https://unkarelian.github.io/PlatonicScope/viewer/genealogy.html)

---

## Abstract

{S["abstract"]}

---

## Introduction

{S["intro"]}

---

## 1. Cross-Family & Cross-Scale Universal SAE Transplantation

{S["sec_transplant"]}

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

{S["sec_paraphrase_steer"]}

---

## 3. Watching a Looped MoE Think (`Inkling-2-Mini`, Pass 1 → Pass 3)

{S["sec_inkling_loops"]}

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

{S["sec_gap_filler"]}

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

{S["sec_neuralese"]}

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

{S["sec_taxonomy"]}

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

{S["sec_genealogy"]}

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

{S["sec_discussion"]}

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
@misc{{spainenriquez2026platonicscope,
  author       = {{Nicolas Spain-Enriquez}},
  title        = {{PlatonicScope: Universal Sparse Autoencoder Transplantation Across Model Families, Looped MoEs, Residual Gap-Fillers, and Sparse Neuralese}},
  year         = {{2026}},
  howpublished = {{\\url{{https://github.com/unkarelian/PlatonicScope}}}}
}}
```
"""
    (ROOT / "README.md").write_text(md, encoding="utf-8")
    print("Wrote clean README.md", flush=True)


def build_index_html():
    fig1 = (ROOT / "figures/fig1_universal_transplant.svg").read_text(encoding="utf-8")
    fig2 = (ROOT / "figures/fig2_inkling_loops.svg").read_text(encoding="utf-8")
    fig3 = (ROOT / "figures/fig3_gap_filler_sae.svg").read_text(encoding="utf-8")
    fig4 = (ROOT / "figures/fig4_sparse_neuralese.svg").read_text(encoding="utf-8")
    fig5 = (ROOT / "figures/fig5_universal_taxonomy.svg").read_text(encoding="utf-8")
    fig6 = (ROOT / "figures/fig6_concept_genealogy.svg").read_text(encoding="utf-8")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PlatonicScope — Universal SAE Transplantation Across Families, Looped MoEs, Residual Gap-Fillers &amp; Sparse Neuralese</title>
<style>
  :root {{ --fg:#111827; --muted:#4b5563; --border:#e5e7eb; --accent:#1d4ed8; --bg:#ffffff; --card:#f9fafb; }}
  body {{ font-family: Georgia, 'Times New Roman', serif; color:var(--fg); background:var(--bg); margin:0; line-height:1.68; }}
  .wrap {{ max-width:960px; margin:0 auto; padding:42px 24px 80px; }}
  h1 {{ font-family: Inter, -apple-system, sans-serif; font-size:28px; line-height:1.25; margin:0 0 10px; letter-spacing:-0.02em; }}
  h2 {{ font-family: Inter, -apple-system, sans-serif; font-size:19px; margin:38px 0 12px; padding-bottom:6px; border-bottom:1px solid var(--border); }}
  .meta {{ font-family: Inter, -apple-system, sans-serif; font-size:13.5px; color:var(--muted); margin-bottom:22px; }}
  .meta a {{ color:var(--accent); text-decoration:none; font-weight:600; }}
  .meta a:hover {{ text-decoration:underline; }}
  .abstract {{ background:var(--card); border-left:4px solid var(--accent); padding:16px 20px; border-radius:4px; margin:20px 0 28px; font-size:15.5px; }}
  .abstract-title {{ font-family: Inter, -apple-system, sans-serif; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; color:var(--accent); margin-bottom:6px; }}
  p {{ margin:0 0 14px; font-size:16px; }}
  .fig {{ margin:24px 0; padding:12px; border:1px solid var(--border); border-radius:8px; background:#fff; overflow-x:auto; }}
  .fig svg {{ max-width:100%; height:auto; display:block; margin:0 auto; }}
  table {{ width:100%; border-collapse:collapse; margin:18px 0 24px; font-family: Inter, -apple-system, sans-serif; font-size:13px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:8px 10px; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#f3f4f6; font-weight:600; color:#1f2937; }}
  tr.hl {{ background:#eff6ff; font-weight:600; }}
  .btns {{ display:flex; flex-wrap:wrap; gap:10px; margin:16px 0 24px; font-family: Inter, -apple-system, sans-serif; }}
  .btn {{ display:inline-block; padding:8px 14px; border-radius:6px; font-size:13px; font-weight:600; text-decoration:none; border:1px solid var(--border); color:#111827; background:#fff; cursor:pointer; }}
  .btn:hover {{ background:#f3f4f6; }}
  .btn.primary {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  .btn.primary:hover {{ background:#1e40af; }}
  .print-links {{ display:none; font-size:11px; color:var(--muted); margin-top:4px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:0.9em; background:#f3f4f6; padding:1px 4px; border-radius:3px; }}
  footer {{ margin-top:48px; padding-top:16px; border-top:1px solid var(--border); font-family: Inter, -apple-system, sans-serif; font-size:12.5px; color:var(--muted); }}
  @page {{ size: letter; margin: 0.65in 0.7in; }}
  @media print {{
    body {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; line-height: 1.52; }}
    .wrap {{ max-width: none; padding: 0; }}
    .btns {{ display: none !important; }}
    .print-links {{ display: block; }}
    h1 {{ font-size: 20pt; margin-bottom: 6pt; break-after: avoid; page-break-after: avoid; }}
    h2 {{ font-size: 13.5pt; margin: 18pt 0 8pt; break-after: avoid; page-break-after: avoid; }}
    p {{ font-size: 10.5pt; margin-bottom: 8pt; orphans: 3; widows: 3; }}
    .meta {{ font-size: 9.5pt; margin-bottom: 12pt; }}
    .abstract {{ font-size: 10pt; padding: 10pt 14pt; margin: 10pt 0 16pt; break-inside: avoid; page-break-inside: avoid; }}
    .fig {{ margin: 12pt 0; padding: 8pt; break-inside: avoid; page-break-inside: avoid; overflow: visible; }}
    table {{ font-size: 8.8pt; margin: 10pt 0 14pt; break-inside: avoid; page-break-inside: avoid; }}
    th, td {{ padding: 5pt 6pt; }}
    footer {{ margin-top: 20pt; padding-top: 8pt; font-size: 8.5pt; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <h1>PlatonicScope: Universal Sparse Autoencoder Transplantation Across Model Families, Looped MoEs, Residual Gap-Fillers, and Sparse Neuralese</h1>
  <div class="meta">
    <strong>Nicolas Spain-Enriquez</strong> (<a href="https://github.com/unkarelian">@unkarelian</a>) · December 2026
    <div class="print-links">Code &amp; Data: https://github.com/unkarelian/PlatonicScope · Interactive Atlas: https://unkarelian.github.io/PlatonicScope/viewer/</div>
  </div>
  <div class="btns">
    <a class="btn primary" href="./viewer/">Launch 8,081-Feature Concept Atlas ↗</a>
    <a class="btn primary" href="./viewer/genealogy.html" style="background:#0f766e;border-color:#0f766e">Chronological Universal Neurons (2019–2026) ↗</a>
    <a class="btn" href="./PlatonicScope.pdf" download="PlatonicScope.pdf">Download PDF ↓</a>
    <a class="btn" href="https://github.com/unkarelian/PlatonicScope">GitHub Repository</a>
    <a class="btn" href="./PREREG_CONCEPT_GENEALOGY.md">Genealogy Prereg</a>
  </div>

  <div class="abstract">
    <div class="abstract-title">Abstract</div>
    {para_html(S["abstract"])}
  </div>

  <h2>1. Introduction</h2>
  {para_html(S["intro"])}

  <h2>2. Cross-Family &amp; Cross-Scale Universal SAE Transplantation</h2>
  {para_html(S["sec_transplant"])}
  <div class="fig">{fig1}</div>
  <table>
    <thead><tr><th>Target Model</th><th>Layer</th><th>M1_FullOrtho</th><th>M3_Ridge</th><th>M4_ResMLP</th><th>AP_pre (M1 → M3)</th><th>Paraphrase AUROC</th></tr></thead>
    <tbody>
      <tr><td>Gemma-3-4B-IT (source)</td><td>L22</td><td>—</td><td>Gate 0: L0 62.86, R² 0.773</td><td>—</td><td>—</td><td>0.822</td></tr>
      <tr><td>Gemma-3-12B-IT (scale)</td><td>L28</td><td>0.569</td><td><strong>0.629</strong></td><td>0.631</td><td>0.459 → 0.520</td><td>—</td></tr>
      <tr><td>Qwen2.5-7B-Instruct</td><td>L22</td><td>0.523</td><td><strong>0.575</strong></td><td>0.580</td><td>0.405 → 0.453</td><td><strong>0.878</strong></td></tr>
      <tr><td>Llama-3.1-8B-Instruct</td><td>L26</td><td>0.468</td><td><strong>0.524</strong></td><td>0.528</td><td>0.338 → 0.391</td><td><strong>0.800</strong></td></tr>
      <tr class="hl"><td>Inkling-2-Mini (looped MoE)</td><td>L17 P3 (L5)</td><td>—</td><td>0.438 (Q_Univ 0.622)</td><td>—</td><td>0.326</td><td>0.844 (L5 0.922)</td></tr>
    </tbody>
  </table>

  <h2>3. Semantic Paraphrase Gate vs. Single-Layer Steering Null</h2>
  {para_html(S["sec_paraphrase_steer"])}

  <h2>4. Watching a Looped MoE Think (Inkling-2-Mini, Pass 1 → Pass 3)</h2>
  {para_html(S["sec_inkling_loops"])}
  <div class="fig">{fig2}</div>
  <table>
    <thead><tr><th>Checkpoint</th><th>r_within (all)</th><th>r_within (Q_Universal)</th><th>AP_pre</th><th>ρ(Qwen)</th><th>P1 Zero-Shot Retention</th><th>Paraphrase AUROC</th></tr></thead>
    <tbody>
      <tr><td>L5 (pre-loop entry)</td><td>0.292</td><td>0.471</td><td>0.200</td><td><strong>0.752</strong></td><td>—</td><td><strong>0.922</strong> (7/10 = 1.00)</td></tr>
      <tr><td>L17_P1 (Loop Pass 1)</td><td>0.276</td><td>0.470</td><td>0.187</td><td>0.641</td><td>100.0%</td><td>0.789</td></tr>
      <tr><td>L17_P2 (Loop Pass 2)</td><td>0.345</td><td>0.538</td><td>0.244</td><td>0.636</td><td><strong>88.8%</strong> (0.478)</td><td>0.800</td></tr>
      <tr class="hl"><td>L17_P3 (Loop Pass 3)</td><td>0.438</td><td>0.622</td><td>0.326</td><td>0.664</td><td>55.2% (0.343)</td><td>0.844 (6/10 = 1.00)</td></tr>
      <tr><td>L22 (post-loop exit)</td><td>0.256</td><td>0.447</td><td>0.173</td><td>0.630</td><td>—</td><td>0.811</td></tr>
    </tbody>
  </table>

  <h2>5. Filling in the Gaps: Residual Delta-SAE Grafted Onto Frozen Universal Features</h2>
  {para_html(S["sec_gap_filler"])}
  <div class="fig">{fig3}</div>
  <table>
    <thead><tr><th>Inkling-2-Mini L22 Model</th><th>Train Time</th><th>Held-Out R² (↑)</th><th>Live CE (↓)</th><th>ΔCE vs Clean (↓)</th><th>Live KL (↓)</th><th>CE Recovered</th></tr></thead>
    <tbody>
      <tr><td>Clean Inkling-2-Mini (14,234 tok)</td><td>—</td><td>1.0000</td><td>1.5805</td><td>0.0000</td><td>0.0000</td><td>100.0%</td></tr>
      <tr><td>Mean_Ablation (floor)</td><td>—</td><td>0.0000</td><td>6.5614</td><td>+4.9809</td><td>5.0120</td><td>0.0%</td></tr>
      <tr><td>Univ4k_only (frozen labeled)</td><td>0s</td><td>0.4869</td><td>2.7951</td><td>+1.2145</td><td>1.2563</td><td>75.6%</td></tr>
      <tr><td>Scratch_2k (2,048, k=32)</td><td>4.6s</td><td>0.5840</td><td>2.3669</td><td>+0.7864</td><td>0.8012</td><td>84.2%</td></tr>
      <tr class="hl"><td>Grafted (Univ4k + Delta_2k)</td><td>4.7s</td><td>0.5869</td><td>2.2474</td><td>+0.6668</td><td>0.6960</td><td>86.6%</td></tr>
      <tr><td>Scratch_6k (6,346, k=64, 3× budget)</td><td>13.0s</td><td>0.6313</td><td>2.1150</td><td>+0.5345</td><td>0.5454</td><td>89.3%</td></tr>
    </tbody>
  </table>

  <h2>6. Zero-Shot-at-Reader Cross-Family SparseNeuralese (v0.2 &amp; v0.3)</h2>
  {para_html(S["sec_neuralese"])}
  <div class="fig">{fig4}</div>
  <table>
    <thead><tr><th>SparseNeuralese v0.3 Arm (n = 300)</th><th>Test NLL (↓)</th><th>16-Way Raw Retr@1</th><th>16-Way PMI Retr@1</th><th>Blind topic_match</th><th>Blind detail_match</th></tr></thead>
    <tbody>
      <tr><td>A1_Shuffled (Gemma / Llama)</td><td>2.356 / 2.344</td><td>4.7% / 5.7%</td><td>4.7% / 5.0%</td><td>0.0% / 0.0%</td><td>0.0% / 0.0%</td></tr>
      <tr><td>A2_First8_raw / A2_Keywords8_raw</td><td>4.061 / 4.008</td><td>11.3% / 9.3%</td><td>24.3% / 22.3%</td><td>45.7% / 55.0%</td><td>23.3% / 43.3%</td></tr>
      <tr><td>A2_Keywords8_LoRA (Canary)</td><td>1.510</td><td>45.7%</td><td>32.7%</td><td><strong>62.0%</strong></td><td><strong>31.7%</strong></td></tr>
      <tr><td>A3_Gemma_8slot / A4_Llama_ZeroShot_8slot</td><td>1.630 / 1.672</td><td>38.0% / 33.7%</td><td>29.3% / 27.7%</td><td>20.7% / 16.0%</td><td>11.0% / 9.0%</td></tr>
      <tr class="hl"><td>A3_Gemma_24slot / A4_Llama_ZeroShot_24slot</td><td>1.550 / 1.589</td><td>49.7% / 47.3%</td><td>38.3% / 35.7%</td><td>33.0% / 27.7%</td><td>14.7% / 13.7%</td></tr>
      <tr><td>H3 Univ625 (Gemma → Llama)</td><td>1.695 → 1.736</td><td>24.7% → <strong>21.7%</strong></td><td>18.7% → 16.7%</td><td>13.3% → 8.7%</td><td>5.7% → 5.0%</td></tr>
      <tr><td>H3 NonUniv625 (Gemma → Llama)</td><td>1.689 → 1.782</td><td>27.0% → 16.7%</td><td>18.7% → 15.3%</td><td>14.0% → 8.0%</td><td>6.7% → 5.0%</td></tr>
    </tbody>
  </table>

  <h2>7. Full-Atlas Blinded Concept Taxonomy &amp; Held-Out Audit (N = 8,081)</h2>
  {para_html(S["sec_taxonomy"])}
  <div class="fig">{fig5}</div>
  <table>
    <thead><tr><th>Abstraction Tier (N = 8,081 Blinded)</th><th>Count (% Atlas)</th><th>% Q_Universal</th><th>Odds Ratio (p)</th><th>Median Cross-Family r</th><th>Mean Mono</th></tr></thead>
    <tbody>
      <tr class="hl"><td>multilingual</td><td>191 (2.4%)</td><td><strong>72.8%</strong></td><td>2.40 (2.6e-8)</td><td>0.701</td><td>2.29</td></tr>
      <tr class="hl"><td>code_math_formal</td><td>370 (4.6%)</td><td><strong>71.3%</strong></td><td>2.27 (3.5e-13)</td><td>0.644</td><td>3.25</td></tr>
      <tr><td>syntax_format</td><td>1,155 (14.3%)</td><td><strong>66.2%</strong></td><td>1.88 (4.2e-22)</td><td>0.607</td><td>3.08</td></tr>
      <tr><td>token_surface</td><td>1,759 (21.8%)</td><td>57.5%</td><td>1.25 (4.5e-5)</td><td>0.553</td><td>2.81</td></tr>
      <tr><td>discourse_pragmatic</td><td>685 (8.5%)</td><td>55.9%</td><td>1.13 (0.14)</td><td>0.536</td><td>3.10</td></tr>
      <tr><td>semantic_concept (1,498 universal)</td><td>3,279 (40.6%)</td><td>45.7%</td><td>0.60 (1.0e-28)</td><td>0.459</td><td>3.15</td></tr>
      <tr><td>entity_concrete</td><td>391 (4.8%)</td><td>43.7%</td><td>0.67 (1.4e-4)</td><td>0.455</td><td>3.11</td></tr>
      <tr><td>unclear_polysemantic</td><td>251 (3.1%)</td><td><strong>26.3%</strong></td><td>0.30 (2.0e-18)</td><td>0.311</td><td>1.22</td></tr>
    </tbody>
  </table>

  <h2>8. Telescoping Universal Concept Genealogy (2019–2026)</h2>
  {para_html(S["sec_genealogy"])}
  <div class="fig">{fig6}</div>
  <table>
    <thead><tr><th>Date</th><th>Model (22-Model Frozen 76,583-Anchor Intersection)</th><th>Regime</th><th>Params</th><th>All Med r</th><th>Q_Univ (l* / 65%)</th><th>r ≥ 0.45</th><th>Dark Matter</th></tr></thead>
    <tbody>
      <tr><td>2019-11</td><td>gpt2_xl</td><td>base</td><td>1.5B</td><td>0.395</td><td>0.554 / 0.559</td><td>38.6%</td><td>0.600</td></tr>
      <tr><td>2021-06</td><td>gpt_j_6b</td><td>base</td><td>6.0B</td><td>0.491</td><td>0.644 / 0.685</td><td>49.8%</td><td>0.668</td></tr>
      <tr><td>2022-05</td><td>opt_6.7b</td><td>base</td><td>6.7B</td><td>0.451</td><td>0.603 / 0.603</td><td>44.6%</td><td>0.693</td></tr>
      <tr><td>2023-02</td><td>pythia_6.9b</td><td>base</td><td>6.9B</td><td>0.502</td><td>0.649 / 0.670</td><td>53.7%</td><td>0.620</td></tr>
      <tr><td>2023-07</td><td>llama2_7b_base → llama2_7b_chat</td><td>base → chat</td><td>7.0B</td><td>0.485 → 0.448</td><td>0.630 → 0.602</td><td>50.3% → 43.6%</td><td>0.829 → 0.839</td></tr>
      <tr><td>2023-12</td><td>mistral_7b_it</td><td>instruct</td><td>7.2B</td><td>0.537</td><td>0.680 / 0.710</td><td>59.7%</td><td>0.643</td></tr>
      <tr><td>2024-07</td><td>gemma2_9b_it (same family)</td><td>instruct</td><td>9.2B</td><td><strong>0.649</strong></td><td><strong>0.767</strong> / 0.761</td><td><strong>75.2%</strong></td><td><strong>0.503</strong></td></tr>
      <tr><td>2024-07</td><td>llama31_8b_base → llama31_8b_it</td><td>base → it</td><td>8.0B</td><td>0.562 → 0.523</td><td>0.701 → 0.662 (65%: 0.740)</td><td>61.2% → 55.0%</td><td>0.596 → 0.640</td></tr>
      <tr><td>2024-09</td><td>qwen25_7b_base → qwen25_7b_it</td><td>base → it</td><td>7.6B</td><td>0.548 → 0.570</td><td>0.690 → 0.700</td><td>58.4% → 64.5%</td><td>0.535 → 0.580</td></tr>
      <tr><td>2025-01</td><td>qwen25_math_7b → r1_distill_qwen</td><td>math → R1</td><td>7.6B</td><td>0.511 → 0.522</td><td>0.664 → 0.666</td><td>52.3% → 55.1%</td><td>0.557 → 0.597</td></tr>
      <tr><td>2025-01</td><td>r1_distill_llama (from Llama-3.1 Base)</td><td>R1 think</td><td>8.0B</td><td>0.568</td><td>0.707 / 0.707</td><td>63.9%</td><td>0.636</td></tr>
      <tr><td>2025-04</td><td>qwen3_8b_base → qwen3_8b</td><td>base → think</td><td>8.2B</td><td>0.574 → 0.583</td><td>0.709 → 0.715</td><td>65.1% → 65.6%</td><td>0.653 → 0.667</td></tr>
      <tr><td>2025-11</td><td>olmo3_7b_base → it / think</td><td>base → it / think</td><td>7.0B</td><td>0.581 → 0.528 / 0.579</td><td>0.711 → 0.669 / 0.704</td><td>63.6% → 55.3% / 63.2%</td><td>0.652 → 0.727 / 0.673</td></tr>
      <tr class="hl"><td>2026-02</td><td>qwen35_9b (Hybrid Gated DeltaNet)</td><td>think</td><td>9.0B</td><td><strong>0.603</strong></td><td><strong>0.731</strong> / 0.731</td><td><strong>69.5%</strong></td><td><strong>0.533</strong></td></tr>
      <tr><td>2026-03</td><td>gemma4_e4b_it (Eff-4B PLE, w/ &lt;bos&gt;)</td><td>instruct</td><td>~4B eff</td><td>0.482</td><td>0.619 / 0.615</td><td>52.1%</td><td>0.555</td></tr>
    </tbody>
  </table>

  <h2>9. Practical Uses, Circuit Tracing, and Limits</h2>
  {para_html(S["sec_discussion"])}

  <footer>
    Built reproducibly from committed JSON summaries by <code>build_repo_docs.py</code>.
  </footer>
</div>
</body>
</html>
"""
    (ROOT / "index.html").write_text(doc, encoding="utf-8")
    print(f"Wrote clean index.html ({len(doc)/1024:.1f} KB)", flush=True)


def build_pdf():
    browser = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chromium-browser")
    if not browser:
        raise RuntimeError("No Chromium/Chrome binary found for PDF rendering")
    html_path = (ROOT / "index.html").resolve()
    pdf_path = (ROOT / "PlatonicScope.pdf").resolve()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Wrote {pdf_path.name} ({pdf_path.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    build_readme()
    build_index_html()
    build_pdf()
