#!/usr/bin/env python3
"""
Draft Section 8 (Universal Concept Genealogy, 2019-2026) of PlatonicScope using Hemmingway-1.5 on Colab.
Automatically picks full BF16 HemmingwayAI/Hemmingway-1.5 on G4 (>=60 GB),
compressed-tensors INT4 cyankiwi/Hemmingway-1.5-AWQ-INT4 on L4 (>=20 GB),
or llama.cpp GGUF IQ3_M on T4 (~15 GB).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

PROMPT = """You are writing Section 8 of the mechanistic interpretability research paper "PlatonicScope" (matching the crisp, understated academic style of the paper's existing sections).

Style rules (strict):
- Use an academic, scientific framing ("we test", "we trace", "we find"). Pose key steps as questions, then answer them directly.
- Write full sentences with a clear subject and verb, not compact colon fragments.
- No punchy one-liners, no exclamation marks, no hype, no clever turns. Prefer "framing" over "frame".
- Report ONLY the verified numbers given below. Do NOT invent any statistics, model names, or feature IDs.
- Keep it tight: exactly 4 paragraphs for Section 8 (around 420-520 words total), followed by a separator line `===ABSTRACT_SENTENCE===` and ONE concise sentence to append to the paper's Abstract, followed by `===INTRO_ADD===` and ONE concise clause adding the fifth question to the Introduction.

Verified experimental facts (all locked prior to execution):
1. Setup & frozen common-anchor intersection:
   - We extend PlatonicScope across 22 ungated open-weight language models spanning seven years (November 2019 GPT-2 XL 1.5B through March 2026 Gemma-4-E4B-it), all mapped into the same frozen Gemma Scope 2 SAE (Gemma-3-4B-IT Layer 22, 8,081 active Haiku-5.5-labeled features).
   - To eliminate cross-tokenizer drop bias, all 23 models (22 targets plus source Gemma-3-4B-IT) are evaluated on a single frozen common-anchor intersection of 76,583 character-end anchors across all 1,200 six-domain documents, using raw text without chat templates. Each model is evaluated at both its val_select CKA-selected layer l* and a fixed 65%-depth sensitivity control.
   - Note on Gemma-4-E4B-it: Its tokenizer ships with add_bos_token=False despite requiring <bos> for attention sinks (without <bos>, corpus perplexity spiked to 11,347.1 vs 52.3 with <bos>, collapsing Q_Universal alignment from 0.619 to 0.412); prepending <bos> restored peak CKA (0.383, highest in the roster).

2. Historical convergence (CG-H1) & non-Transformer survival:
   - At roughly fixed 6B-9B parameter scale, across all 19 dense non-Gemma models from 2021 GPT-J-6B to 2026 Qwen3.5-9B, universal concept alignment increases strongly with release year (Spearman rho = +0.804, p = 3.4e-5 on Q_Universal; rho = +0.807, p = 3.0e-5 across all 8,081 features), and reaches rho = +0.857 (p = 0.0065) across the 8 pure base models alone.
   - Including the two Gemma boundary points (2024 same-family ceiling Gemma-2-9B at 0.767 Q_Universal / 75.2% >= 0.45, and 2026 effective-4B MatFormer Gemma-4-E4B-it at 0.619 / 52.1%) lowers the pooled 21-model correlation to rho = +0.504 (p = 0.020), while fixed 65% depth is flat (rho = +0.016) because optimal conceptual depth varies by architecture (65% in Llama/OLMo/Qwen3.5 versus 71-81% in Qwen2.5/Qwen3).
   - Training-data lineage appears clearly as a dip: 2022 OPT-6.7B (0.603 Q_Universal, 44.6% >= 0.45) regresses below 2021 GPT-J-6B (0.644 at l*, 0.685 at 65% depth, 49.8%), reflecting OPT's lack of Pile code and GitHub data.
   - Most notably, 2026 Qwen3.5-9B — a hybrid architecture replacing most softmax attention layers with Gated DeltaNet linear recurrence — sets the highest non-Gemma alignment in the entire timeline (0.603 median across all 8,081 features, 0.731 on Q_Universal, 69.5% >= 0.45, and lowest non-Gemma Dark Matter at 0.533), showing that universal conceptual convergence survives leaving pure softmax transformers.

3. Staged concept phylogeny & individual neuron births (CG-H2):
   - Nearly 38.6% of the 2025 concept atlas (3,119 of 8,081 features) already reached r >= 0.45 in 2019 GPT-2 XL (1.5B). Structural tiers matured earliest: syntax_format reached 0.558 in 2019 versus 0.707 in 2026 Qwen3.5-9B (79% already in place), discourse_pragmatic reached 0.476 -> 0.632 (75%), and code_math_formal reached 0.494 -> 0.710 (70%).
   - By contrast, multilingual features showed the largest seven-year gain (+0.357, from 0.378 in 2019 to 0.735 in 2026, led by non-English verb stems at +0.411), followed by semantic_concept (+0.229, from 0.321 to 0.550).
   - Tracking individual high-purity (Mono >= 4) universal neurons recovers concrete historical birth points: basic Python imports (#1541) emerged in 2019 GPT-2 XL, markdown Python code fences (#9265) and __main__ guards (#1909) emerged in 2021 GPT-J-6B, assistant openers (#1700, "Okay, let's break down") and capability lists (#2242) emerged in July 2023 Llama-2-7B-Chat, and news conflict location feature #12086 (Ukraine, Gaza) emerged in late-2024 Qwen2.5-7B.

4. Post-training divergence vs. reasoning preservation (CG-H3 & CG-H4):
   - Across eight exact true-parent base-to-post-trained pairs, standard Instruct/RLHF tuning systematically reduced universal alignment on raw text and hit the assistant-refusal subcluster (n = 53) hardest: Llama-2 Base to Chat fell -0.034 overall and -0.048 on refusals, Llama-3.1 Base to Instruct fell -0.038 overall and -0.082 on refusals, and OLMo-3 Base to Instruct fell -0.049 overall and -0.053 on refusals (with Qwen2.5 Base to Instruct the sole positive exception at +0.026 overall and +0.000 on refusals). Pretrained base models converge monotonically on harm and refusal representations (0.365 in GPT-2 XL to 0.469 in OLMo-3 Base), indicating that safety non-universality arises during lab-specific RLHF/DPO post-training rather than pretraining.
   - Conversely, reasoning post-training (RLVR or distillation) preserved or improved universal alignment in all four reasoning lineages: Llama-3.1 Base to DeepSeek-R1-Distill-Llama (+0.013), Qwen2.5-Math to R1-Distill-Qwen (+0.015), Qwen3 Base to Hybrid Think (+0.007, discourse +0.012), and OLMo-3 Base to RLVR Think (-0.003 overall, discourse +0.005, refusals +0.003, outperforming its sibling OLMo-3 Instruct from the exact same base checkpoint by +0.055 on discourse and +0.054 on semantics).
   - Comparing exact true-parent shifts between R1-Distill-Qwen (minus Qwen2.5-Math) and R1-Distill-Llama (minus Llama-3.1-Base) across 7,242 finite concepts confirms cross-family reasoning convergence (full Spearman rho = +0.209, p = 4.5e-72; strict zero-shared-document cross-fold Fold A vs Fold B rho = +0.102, p = 1.1e-17), with both families adding an identical +0.040 residual Dark Matter and jointly amplifying reasoning-linked features such as anaphoric back-reference (#7468, +0.429 Qwen / +0.412 Llama) and modulo/divisibility checks (#13591, +0.420 / +0.304).

5. Post-Gemma-3 Horizon Extension via Frontier Delta_2k (CG-H5):
   - To test whether freezing a 2025 Gemma-3 SAE blinds us to newer universal concepts, we residualized Qwen3-8B L29 against full dense Gemma-3-4B L22 (which explains R^2 = 0.357, leaving 64.3% Dark Matter), trained a 2,048-feature TopK (k = 32) residual Delta_2k SAE on train_align, selected checkpoints on val_select (R^2 = 0.116), and projected all 21 other models into this orthogonal residual.
   - Under strict zero-leakage Fold-A discovery and Fold-B confirmation, 177 post-Gemma-3 universal features were discovered on Fold A and 82 were confirmed out-of-sample on Fold B (>= 2 non-Qwen 2025-2026 models with r >= 0.35), yielding a Fold-B modern-minus-early lift of +0.146 (95% CI [+0.124, +0.168], p < 1e-4) shared across R1-Distill-Llama (0.333), Gemma-4-E4B-it (0.326), OLMo-3-Think (0.325), and Qwen3.5-9B (0.322).
   - Blinded Claude Haiku 5.5 labeling of the top 150 Delta_2k features (0 errors) shows that this 34k-anchor residual SAE is heavily enriched in multilingual (51/150) and code/math (47/150) fine-grained structural features (such as math word-problem syntax Delta#297 and Python __init__ structure Delta#1626), but exhibits much lower monosemanticity (79% rated Mono 1-2) than Gemma Scope 2's 100B-token SAE, demonstrating that while real post-Gemma-3 universal subspaces exist across 2025-2026 architectures, cleanly disentangling them into high-purity semantic concepts requires a larger-corpus residual SAE.

Write the prose cleanly now. Do NOT include markdown headers or bullet lists — write continuous academic paragraphs ready to paste into the paper.
"""


def main():
    import torch
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    print(f"GPU VRAM: {vram_gb:.1f} GB", flush=True)

    if vram_gb >= 60.0:
        repo = "HemmingwayAI/Hemmingway-1.5"
    elif vram_gb >= 20.0:
        repo = "cyankiwi/Hemmingway-1.5-AWQ-INT4"
    else:
        repo = None

    if repo is not None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading {repo} via transformers...", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        mdl = AutoModelForCausalLM.from_pretrained(
            repo, dtype="auto", low_cpu_mem_usage=True, device_map="auto"
        )
        mdl.eval()
        msgs = [
            {"role": "system", "content": "You are a precise scientific writer drafting a mechanistic interpretability research paper. Write clear, grounded academic prose without hype or AI cliches."},
            {"role": "user", "content": PROMPT},
        ]
        # Disable long thinking if supported, or use low effort so output is crisp & fast
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(mdl.device)
        with torch.no_grad():
            out = mdl.generate(
                **inp,
                max_new_tokens=1100,
                temperature=0.45,
                top_p=0.9,
                do_sample=True,
                repetition_penalty=1.05,
            )
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    else:
        # T4 fallback: llama-cpp-python with bartowski IQ3_M GGUF (~12.4 GB, fits 15 GB T4!)
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama
        gguf_path = hf_hub_download(
            "bartowski/HemmingwayAI_Hemmingway-1.5-GGUF",
            "HemmingwayAI_Hemmingway-1.5-IQ3_M.gguf",
        )
        llm = Llama(model_path=gguf_path, n_gpu_layers=-1, n_ctx=4096, verbose=False)
        resp = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": "You are a precise scientific writer drafting a mechanistic interpretability research paper. Write clear, grounded academic prose without hype or AI cliches."},
                {"role": "user", "content": PROMPT},
            ],
            max_tokens=1100,
            temperature=0.45,
            top_p=0.9,
        )
        gen = resp["choices"][0]["message"]["content"].strip()

    # Strip any <think>...</think> block if present
    if "</think>" in gen:
        gen = gen.split("</think>", 1)[1].strip()

    Path("/content/hem15_genealogy_draft.txt").write_text(gen, encoding="utf-8")
    print("=== HEMMINGWAY-1.5 DRAFT ===")
    print(gen)


if __name__ == "__main__":
    main()
