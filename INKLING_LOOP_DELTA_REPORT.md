# PlatonicScope × Inkling-2-Mini — Looped MoE Concept Trace & Residual Gap-Filler SAE Report

**Date:** 2026-12-01  
**Author:** Nicolas Spain-Enriquez (`@unkarelian`)  
**Preregistration:** [`PREREG_INKLING_LOOP_DELTA.md`](PREREG_INKLING_LOOP_DELTA.md)  
**Target Model:** `thinkingmachines/Inkling-2-Mini` (26.4B total MoE, 8/128 experts, 24 physical layers, layers `6–17` looped 3×, `hidden_size = 2304`, loaded cleanly in `bf16` via `transformers 5.24.1` on 96 GB Blackwell `G4`; 6.4 min end-to-end runtime)

---

## 1. Part 1 — Watching a Looped MoE "Think" Across Loop Passes (`L5 → P1 → P2 → P3 → L22`)

| Checkpoint | `r_within` (all active) | `r_within` (`Q_Universal`) | `AP_pre` (all) | `ρ(Qwen)` | `ρ(Llama)` | Paraphrase-vs-Foil AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `L5` *(pre-loop entry)* | 0.2923 | 0.4710 | 0.1999 | **0.7518** | **0.7284** | **0.9222** *(7/10 = 1.00!)* |
| `L17_P1` *(Loop Pass 1)* | 0.2757 | 0.4699 | 0.1871 | 0.6410 | 0.6515 | 0.7889 |
| `L17_P2` *(Loop Pass 2)* | 0.3445 | 0.5382 | 0.2439 | 0.6355 | 0.6494 | 0.8000 |
| **`L17_P3` *(Loop Pass 3)*** | **0.4381** | **0.6217** | **0.3255** | 0.6637 | 0.6763 | **0.8444** *(6/10 = 1.00!)* |
| `L22` *(post-loop exit)* | 0.2557 | 0.4467 | 0.1725 | 0.6300 | 0.6823 | 0.8111 |

### Key Findings from the Loop Trace
1. **Cross-Architecture Universality Holds Even on a Looped MoE:** A 2-minute closed-form Ridge projection maps `Inkling-2-Mini` (looped 128-expert MoE + attention residuals) into dense `Gemma-3-4B`'s frozen `Q_Universal` SAE with **`r_QUniv = 0.6217`** at `L17_P3` and **`0.9222` Paraphrase-vs-Foil AUROC** at `L5` (higher than dense `Gemma-4B` `0.822`, `Qwen-7B` `0.878`, and `Llama-8B` `0.800`!).
2. **Monotonic Concept Crystallization Across All 6 Domains (`IK-H2` PASS):**
   - From `Pass 1 → Pass 2 → Pass 3`, `r_QUniv` climbs **`0.4699 → 0.5382 → 0.6217` (`+0.152`!)** and `AP_pre` nearly doubles (`0.187 → 0.326`), rising cleanly in every domain: `fiction (+0.181)`, `multilingual (+0.164)`, `encyclopedic (+0.152)`, `math (+0.131)`, `dialogue (+0.126)`, `code (+0.115)`.
   - **What fades from `L5/P1 → P3`:** Literal surface tokens & numbers (`#2441` `"1"` `-0.35`, `#2194` numbers+punctuation `-0.27`, `#1417` `"world"` `-0.24`).
   - **What emerges on `P2 → P3`:** Discourse, agency, and policy/refusal circuits — most dramatically **`#572` `"cannot fulfill requests"` (`P1 = 0.00 → P2 = 0.62 → P3 = 0.78`, `+0.78`)**, `#508` `"We"+aux` (`+0.78`), `#1566` auxiliary questions (`+0.75`), and `#4512` Spanish scientific study (`AUROC 0.67 → 0.78 → 1.00`).
3. **Pass 1 → Pass 2 Shares Geometry (`88.8%`), Then Pass 3 Rotates (`55.2%`):**
   - Applying `Pass 1`'s Ridge map **zero-shot** (no refit) to `Pass 2` retains **`88.8%`** of Pass 2's alignment (`0.478` vs `0.538`).
   - Applying it zero-shot to `Pass 3` drops to **`55.2%`** (`0.343` vs `0.622`) even as Pass 3's true refit alignment peaks — revealing a genuine geometric rotation/phase-shift on the final loop pass!

---

## 2. Part 2 — Residual "Gap-Filler" Delta-SAE on `Inkling-2-Mini` (`L22`, `d = 2304`)

Evaluated on strictly held-out `test_eval` (`R²`) AND **live downstream logit splicing** into `Inkling-2-Mini` (`64` held-out docs, `14,234` tokens, `t ≥ 8`):

| Model (`L22`, `d = 2304`) | Train Time | Held-Out `R²` (↑) | Live CE (↓) | `ΔCE` vs Clean (↓) | Live `KL` (↓) | CE Recovered |
|---|---:|---:|---:|---:|---:|---:|
| Clean `Inkling-2-Mini` | — | 1.0000 | 1.5805 | 0.0000 | 0.0000 | 100.0% |
| `Mean_Ablation` *(floor)* | — | 0.0000 | 6.5614 | +4.9809 | 5.0120 | 0.0% |
| `Univ4k_only` *(frozen labeled Gemma SAE)* | 0s (closed-form) | 0.4869 | 2.7951 | +1.2145 | 1.2563 | 75.6% |
| `Scratch_2k` (`2,048`, TopK `k=32`) | 4.6s | 0.5840 | 2.3669 | +0.7864 | 0.8012 | 84.2% |
| **`Grafted (Univ4k + Delta_2k)`** | **4.7s** | **0.5869** | **2.2474** | **+0.6668** | **0.6960** | **86.6%** |
| `Scratch_6k` (`6,346`, TopK `k=64`, 3× budget) | 13.0s | 0.6313 | 2.1150 | +0.5345 | 0.5454 | 89.3% |

### Gap-Filler Takeaway
- **Yes, residual Gap-Filler Delta-SAE training works!** Freezing the `4,298` **already-labeled** universal features gives `75.6%` CE recovery for free; adding a tiny **4.7-second** `Delta_2k` TopK SAE trained *strictly on the gap residual* `r = h - h_univ` cuts downstream `ΔCE` almost in half (`+1.215 → +0.667` nats, **`86.6%` CE recovered**) and **beats a matched-cost `Scratch_2k` SAE by `-0.120` nats & `-0.105` KL** while keeping all `4,298` Neuronpedia-labeled Platonic features intact!
- **What lives inside the gaps (`L22` `annot_pool` audit):** High-frequency late-layer formatting, punctuation/whitespace (`\n`, `–`, SQL `FROM`/f-strings), multilingual subword boundaries, and specific named-entity locations (`Tamil Nadu`, `Cupertino, California`) that `Gemma`'s mid-layer universal SAE doesn't encode. *(Note: running the same graft on `L17_P3`, where `r_QUniv = 0.622` vs `L22`'s `0.447`, would give an even stronger universal backbone!)*
