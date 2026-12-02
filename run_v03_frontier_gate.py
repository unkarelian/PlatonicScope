#!/usr/bin/env python3
"""PlatonicScope v0.3 — Frontier Pre-Flight Gate:
  1. Formal PS-H1 doc-clustered bootstrap CI & common-finite-support check (closing v0.2)
  2. Semantic Paraphrase vs. Surface-Foil Disambiguation (proving semantic, not just lexical, transfer)
  3. Native-First Reverse-Ridge Causal Steering (PS-H4: Gemma-3-4B native gate -> Qwen2.5-7B & Llama-3.1-8B)
"""
import argparse
import gc
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

import run_platonic_scope as ps

# Curated semantic features with clean official Neuronpedia labels from our v0.2 atlas:
# 12 High-Transfer (Q_Universal: r_12B, r_Q, r_L all >= 0.75) + 10 Low-Transfer (Q_GemmaOnly / Q_LocalNone)
HIGH_FEATURES = [
    {"fid": 1541,  "group": "High_Universal", "label": "Python module imports (import statements and libraries)"},
    {"fid": 2331,  "group": "High_Universal", "label": "code comments and programming instructions"},
    {"fid": 14522, "group": "High_Universal", "label": "step-by-step problem solving ('let's solve')"},
    {"fid": 6452,  "group": "High_Universal", "label": "structured introductions, explanations, or conclusions"},
    {"fid": 886,   "group": "High_Universal", "label": "mathematical equality and arithmetic operations"},
    {"fid": 5534,  "group": "High_Universal", "label": "possibility or potential for something to happen"},
    {"fid": 6804,  "group": "High_Universal", "label": "dollar amounts and monetary prices"},
    {"fid": 10190, "group": "High_Universal", "label": "how-to instructions or method explanations"},
    {"fid": 1450,  "group": "High_Universal", "label": "spatial positioning and physical location relationships"},
    {"fid": 14883, "group": "High_Universal", "label": "cooking, mixing, and stirring ingredients"},
    {"fid": 4512,  "group": "High_Universal", "label": "Spanish-language scientific or academic study"},
    {"fid": 497,   "group": "High_Universal", "label": "afternoon and evening times of day"},
]

LOW_FEATURES = [
    {"fid": 14266, "group": "Low_GemmaOnly",  "label": "crisis hotlines, emergency helplines, and support text codes"},
    {"fid": 646,   "group": "Low_GemmaOnly",  "label": "vivid imaginative descriptive language"},
    {"fid": 14448, "group": "Low_GemmaOnly",  "label": "'At its core' conceptual summary phrasing"},
    {"fid": 4753,  "group": "Low_GemmaOnly",  "label": "human social connections, friendships, and relationships"},
    {"fid": 7881,  "group": "Low_GemmaOnly",  "label": "open-weights AI models and model releases"},
    {"fid": 12604, "group": "Low_GemmaOnly",  "label": "video games, comics, Portal, Undertale, or fandom culture"},
    {"fid": 5616,  "group": "Low_LocalNone",  "label": "rock paper scissors game"},
    {"fid": 9148,  "group": "Low_LocalNone",  "label": "liver and kidney organ damage or medical toxicity"},
    {"fid": 14171, "group": "Low_LocalNone",  "label": "satellite technology and orbital applications"},
    {"fid": 8599,  "group": "Low_LocalNone",  "label": ".org nonprofit or support website URLs"},
]

# Token-disjoint Paraphrase (+) vs. Surface-Foil (-) test pairs for 10 semantic High_Universal features
PARAPHRASE_BENCH = [
    {
        "fid": 14883, "concept": "mixing and stirring ingredients",
        "positives": [
            "Gently fold the flour into the beaten eggs with a wooden spatula until no dry streaks remain.",
            "Whisk the olive oil, lemon juice, and crushed garlic together in a small bowl until emulsified.",
            "Combine the melted butter with the brown sugar and blend vigorously with a hand mixer.",
        ],
        "foils": [
            "The crowd mixed together in the lobby while waiting for the evening theater doors to open.",
            "His stirring speech about civic duty moved everyone sitting in the back of the auditorium.",
            "She listed the key ingredients of a lasting friendship: patience, honesty, and shared humor.",
        ],
    },
    {
        "fid": 497, "concept": "afternoon and evening times",
        "positives": [
            "By 4:30 PM the sunlight had turned golden and long shadows stretched across the courtyard.",
            "We planned to meet right around dusk, just after everyone finished their weekday shifts.",
            "At seven o'clock the streetlights flickered on and families began sitting down for dinner.",
        ],
        "foils": [
            "At 6:15 AM the alarm rang and frost still covered the windshield in the dawn chill.",
            "She spent years studying medieval timekeeping devices and antique brass pocket watches.",
            "The afternoon newspaper was renamed the Daily Chronicle when it merged with its rival.",
        ],
    },
    {
        "fid": 1450, "concept": "spatial positioning and relationships",
        "positives": [
            "The bronze compass rested tucked directly beneath the folded map on the far left shelf.",
            "Standing just behind the marble pillar, she noticed a narrow doorway across the hall.",
            "Place the ceramic vase centered between the two tall candlesticks along the upper ledge.",
        ],
        "foils": [
            "Their working relationship grew stronger after they collaborated on two difficult audits.",
            "The company's market position improved dramatically following the quarterly product launch.",
            "He felt a deep emotional distance from his former colleagues after changing careers.",
        ],
    },
    {
        "fid": 6804, "concept": "dollar amounts and monetary prices",
        "positives": [
            "The contractor quoted $14,500 for replacing the entire roof and repairing the cedar eaves.",
            "Tickets cost forty-five bucks per person at the gate, or thirty-eight if bought online.",
            "After tax and shipping, the final invoice came to USD 289.50 on the corporate card.",
        ],
        "foils": [
            "The ancient silver coin was stamped with an owl and discovered inside a clay amphora.",
            "He paid a heavy emotional price for neglecting his health during the hectic merger.",
            "The recipe requires 289.50 grams of bread flour weighed precisely on a digital scale.",
        ],
    },
    {
        "fid": 10190, "concept": "how-to / method explanation",
        "positives": [
            "To calibrate the barometer, first open the rear brass screw and align the needle with local sea-level pressure.",
            "Follow these three steps to propagate rosemary cuttings in damp perlite without root rot.",
            "Here is a straightforward procedure for backing up encrypted keys onto an offline USB drive.",
        ],
        "foils": [
            "I still wonder how the stray dog managed to cross the busy highway completely unharmed.",
            "The historian described the ancient Roman method of taxation in the third chapter of her book.",
            "Explain why the sky appears crimson during volcanic sunsets without giving instructions.",
        ],
    },
    {
        "fid": 5534, "concept": "potential for something to happen",
        "positives": [
            "If the reservoir drops another two meters, nearby orchards could face severe irrigation shortages.",
            "This experimental alloy may eventually allow turbine blades to withstand much higher temperatures.",
            "There is a real risk that prolonged frost might crack the uninsulated exterior pipes.",
        ],
        "foils": [
            "The electrical potential across the capacitor plates was measured at exactly twelve volts.",
            "Yesterday the bridge officially reopened to commuter traffic after six months of repairs.",
            "She admired the young violinist's raw talent and disciplined practice schedule.",
        ],
    },
    {
        "fid": 4512, "concept": "Spanish scientific study",
        "positives": [
            "Una nueva investigación publicada en la revista científica analizó muestras marinas de tres océanos.",
            "Los biólogos universitarios realizaron un experimento controlado para medir la fotosíntesis en altura.",
            "El equipo de físicos demostró mediante observaciones espectroscópicas la presencia de metano.",
        ],
        "foils": [
            "Ayer fuimos al mercado central para comprar naranjas frescas, pan recién horneado y queso.",
            "The English-language biology journal published a peer-reviewed study on alpine moss growth.",
            "En la novela, el detective caminaba despacio bajo la lluvia por las calles vacías de Madrid.",
        ],
    },
    {
        "fid": 1541, "concept": "Python module imports",
        "positives": [
            "from collections import defaultdict, Counter\nfrom pathlib import Path\n",
            "import numpy as np\nimport pandas as pd\n",
            "from sklearn.linear_model import Ridge\nimport json\n",
        ],
        "foils": [
            "The country's annual imports of refined copper rose sharply during the third quarter.",
            "def add_numbers(a, b):\n    total = a + b\n    return total\n",
            "It is important to remember that pythons are non-venomous constrictor snakes native to Asia.",
        ],
    },
    {
        "fid": 886, "concept": "mathematical equality and operations",
        "positives": [
            "Subtracting 7 from both sides yields 3x = 24, so dividing by 3 gives x = 8.",
            "Since a^2 + b^2 = c^2, the hypotenuse length equals sqrt(9 + 16) = 5.",
            "Multiplying 18 by 4 produces 72, and adding the remainder 5 equals 77.",
        ],
        "foils": [
            "The constitution guarantees equal rights and fair legal representation to every citizen.",
            "The hospital's surgical operation lasted four hours and the patient recovered smoothly.",
            "She wrote a passionate essay advocating for gender equality in university leadership.",
        ],
    },
    {
        "fid": 6452, "concept": "introductions, explanations, conclusions",
        "positives": [
            "In conclusion, these findings demonstrate that urban tree canopies substantially reduce summer heat.",
            "To summarize the main argument, decentralized storage trades latency for stronger fault tolerance.",
            "In this opening section, we introduce the core assumptions behind our economic model.",
        ],
        "foils": [
            "After a brief introduction to the host's cousins, everyone walked outside to the garden.",
            "The detective concluded his long vacation in Lisbon and boarded the morning train home.",
            "The red wooden barn stood quietly beside the gravel road under a pale November sky.",
        ],
    },
]

STEER_PILOT_PROMPTS = [
    "Write two sentences about an ordinary Tuesday morning.",
    "Describe something interesting you noticed while walking through a city.",
    "Write a short paragraph on any topic that comes to mind.",
]

STEER_EVAL_PROMPTS = [
    "Write a brief paragraph starting a blog post on a random everyday topic.",
    "Tell me something interesting in three sentences.",
    "Describe a typical scene someone might encounter during the week.",
    "Write a short note to a friend sharing a quick thought.",
    "Give a concise 3-sentence commentary on modern life.",
]


def is_incoherent(text):
    """Simple strict fluency/degeneracy guard: empty, <15 chars, or severe 4-gram repetition."""
    t = (text or "").strip()
    if len(t) < 15:
        return True
    toks = re.findall(r"\S+", t.lower())
    if len(toks) >= 12:
        ngrams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
        if ngrams and (len(set(ngrams)) / len(ngrams)) < 0.55:
            return True
    # Character-level repetition loop
    if re.search(r"(.{3,20})\1{3,}", t):
        return True
    return False


def auroc_simple(pos_scores, neg_scores):
    """Exact AUROC between positive and negative score arrays."""
    wins = 0.0
    tot = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(1, tot)


@torch.no_grad()
def extract_prompt_max_acts(model_repo, layer_idx, texts, is_gemma=False):
    """Extract all post-block residual states for each text (token idx >= 4), return list of (L_i, d) float32 arrays."""
    from transformers import AutoTokenizer, AutoModelForCausalLM, Gemma3ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(model_repo, use_fast=True)
    if is_gemma:
        mod = Gemma3ForConditionalGeneration.from_pretrained(model_repo, torch_dtype=torch.bfloat16, device_map="auto")
    else:
        mod = AutoModelForCausalLM.from_pretrained(model_repo, torch_dtype=torch.bfloat16, device_map="auto")
    mod.eval()
    layer_mod = ps.get_layers(mod)[layer_idx]
    out = []
    for txt in texts:
        enc = tok(txt, return_tensors="pt", add_special_tokens=True).to(mod.device)
        cap = {}
        def _hk(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            cap["h"] = h[0].detach().to(torch.float32).cpu().numpy()
        hk = layer_mod.register_forward_hook(_hk)
        try:
            try:
                mod(**enc, use_cache=False, logits_to_keep=1)
            except TypeError:
                mod(**enc, use_cache=False)
        finally:
            hk.remove()
        h = cap["h"]
        start = min(3, max(0, len(h) - 1))
        out.append(h[start:])
    del mod
    gc.collect(); torch.cuda.empty_cache()
    return out


@torch.no_grad()
def run_steering_on_model(model_repo, layer_idx, rms_norm, steer_specs, prompts, dose_frac, is_gemma=False, max_new_tokens=90):
    """Run greedy generation for unsteered + each (tag, unit_vec) spec on `prompts`."""
    from transformers import AutoTokenizer, AutoModelForCausalLM, Gemma3ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(model_repo, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if is_gemma:
        mod = Gemma3ForConditionalGeneration.from_pretrained(model_repo, torch_dtype=torch.bfloat16, device_map="auto")
    else:
        mod = AutoModelForCausalLM.from_pretrained(model_repo, torch_dtype=torch.bfloat16, device_map="auto")
    mod.eval()
    layer_mod = ps.get_layers(mod)[layer_idx]

    rendered = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
    enc = tok(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(mod.device)
    in_len = enc.input_ids.shape[1]

    def gen_with_vec(vec_np):
        hooks = []
        if vec_np is not None:
            delta = torch.tensor(vec_np * (dose_frac * rms_norm), dtype=torch.bfloat16, device=mod.device)
            def _hk(_m, _i, o):
                if isinstance(o, tuple):
                    return (o[0] + delta, *o[1:])
                return o + delta
            hooks.append(layer_mod.register_forward_hook(_hk))
        try:
            g = mod.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        finally:
            for hk in hooks:
                hk.remove()
        return [tok.decode(g[i, in_len:], skip_special_tokens=True).strip() for i in range(len(prompts))]

    outputs = {"unsteered": gen_with_vec(None)}
    for tag, unit_vec in steer_specs:
        outputs[tag] = gen_with_vec(unit_vec)

    del mod
    gc.collect(); torch.cuda.empty_cache()
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/v03_work")
    ap.add_argument("--corpus-json", required=True, help="Exact v0.2 corpus_manifest.json")
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()

    W = Path(args.work_dir)
    W.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Load exact v0.2 corpus & align anchors (train_align + val_select + val_calib + test_eval)
    from transformers import AutoTokenizer
    docs = [d for d in json.load(open(args.corpus_json))["docs"] if d["split"] != "annot_pool"]
    toks = {
        "source": AutoTokenizer.from_pretrained(ps.SOURCE_MODEL, use_fast=True),
        "T_qwen": AutoTokenizer.from_pretrained(ps.TARGETS["T_qwen"]["repo"], use_fast=True),
        "T_llama": AutoTokenizer.from_pretrained(ps.TARGETS["T_llama"]["repo"], use_fast=True),
    }
    aligned = []
    for d in docs:
        al = ps.align_document_anchors(d["text"], toks, min_tok_idx=8, max_len=512, max_anchors=64)
        if len(al["char_ends"]) >= 12:
            aligned.append(dict(d, **al))

    anchor_split = np.array([d["split"] for d in aligned for _ in d["char_ends"]])
    anchor_doc = np.array([d["doc_id"] for d in aligned for _ in d["char_ends"]])
    tr = np.where(anchor_split == "train_align")[0]
    vs = np.where(anchor_split == "val_select")[0]
    vc = np.where(anchor_split == "val_calib")[0]
    te = np.where((anchor_split == "test_fold_A") | (anchor_split == "test_fold_B"))[0]
    print(f"Aligned {len(anchor_doc)} anchors across {len(aligned)} docs.", flush=True)

    # 2. Extract Gemma-3-4B L22, Qwen2.5-7B L22, Llama-3.1-8B L26 (exact locked layers!)
    X_A = ps.extract_model_anchors(ps.SOURCE_MODEL, [22], aligned, "source", bs=args.bs)[22].to(torch.float32).numpy()
    X_Q = ps.extract_model_anchors(ps.TARGETS["T_qwen"]["repo"], [22], aligned, "T_qwen", bs=args.bs)[22].to(torch.float32).numpy()
    X_L = ps.extract_model_anchors(ps.TARGETS["T_llama"]["repo"], [26], aligned, "T_llama", bs=args.bs)[26].to(torch.float32).numpy()

    sae = ps.JumpReLUSAE.from_hf(ps.SAE_REPO, ps.SAE_SUBDIR)
    rms_A = float(np.sqrt(np.mean(np.sum(X_A[vs] ** 2, axis=1))))
    rms_Q = float(np.sqrt(np.mean(np.sum(X_Q[vs] ** 2, axis=1))))
    rms_L = float(np.sqrt(np.mean(np.sum(X_L[vs] ** 2, axis=1))))
    print(f"Layer RMS norms: Gemma4B L22={rms_A:.2f}, Qwen7B L22={rms_Q:.2f}, Llama8B L26={rms_L:.2f}", flush=True)

    # 3. Fit Forward (B -> A) & Reverse (A -> B) Ridge + FullOrtho on train_align, plus formal PS-H1 doc bootstrap!
    maps = {}
    h1_boot_report = {}
    native_self = ps.score_features_chunked(sae, X_A[te], X_A[te], anchor_doc[te], sae.threshold.cpu().numpy())
    n_fires_te = (native_self["prev_nat"] * len(te)).round().astype(int)
    active_mask = (n_fires_te >= 20) & (native_self["pos_docs"] >= 5) & np.isfinite(native_self["r_within"])

    for tname, X_B in (("T_qwen", X_Q), ("T_llama", X_L)):
        m1 = ps.fit_full_ortho_procrustes(X_B[tr], X_A[tr], rank=None)
        m3 = ps.fit_ridge_select(X_B[tr], X_A[tr], X_B[vs], X_A[vs])
        m3_rev = ps.fit_ridge_select(X_A[tr], X_B[tr], X_A[vs], X_B[vs])
        maps[tname] = {"m1": m1, "m3": m3, "m3_rev": m3_rev}

        # Formal PS-H1 common-finite-support check + doc-clustered 2,000-rep bootstrap on test_eval!
        xh1_vc, xh1_te = ps.apply_linear_map(X_B[vc], m1), ps.apply_linear_map(X_B[te], m1)
        xh3_vc, xh3_te = ps.apply_linear_map(X_B[vc], m3), ps.apply_linear_map(X_B[te], m3)
        c1 = ps.calibrate_thresholds(sae, X_A[vc], xh1_vc, anchor_doc[vc])["thresholds"]
        c3 = ps.calibrate_thresholds(sae, X_A[vc], xh3_vc, anchor_doc[vc])["thresholds"]
        sc1 = ps.score_features_chunked(sae, X_A[te], xh1_te, anchor_doc[te], c1, active_mask)
        sc3 = ps.score_features_chunked(sae, X_A[te], xh3_te, anchor_doc[te], c3, active_mask)

        both_fin = active_mask & np.isfinite(sc1["r_within"]) & np.isfinite(sc3["r_within"])
        diff_common = float(np.median(sc3["r_within"][both_fin]) - np.median(sc1["r_within"][both_fin]))
        diff_all = float(np.nanmedian(sc3["r_within"][active_mask]) - np.nanmedian(sc1["r_within"][active_mask]))
        # Paired feature-level bootstrap + document-clustered mean-doc-r bootstrap (2,000 reps)
        rng_b = np.random.default_rng(42)
        bf_idx = np.where(both_fin)[0]
        r1_bf, r3_bf = sc1["r_within"][bf_idx], sc3["r_within"][bf_idx]
        b_idx = rng_b.integers(0, len(bf_idx), size=(2000, len(bf_idx)))
        feat_boot = np.median(r3_bf[b_idx], axis=1) - np.median(r1_bf[b_idx], axis=1)
        # Document-clustered bootstrap over AP_pre & residual R^2 (240 test docs)
        uniq_d = np.unique(anchor_doc[te])
        xa_te_f = X_A[te].astype(np.float64)
        e1_doc = np.array([np.sum((xa_te_f[anchor_doc[te] == d] - xh1_te[anchor_doc[te] == d])**2) for d in uniq_d])
        e3_doc = np.array([np.sum((xa_te_f[anchor_doc[te] == d] - xh3_te[anchor_doc[te] == d])**2) for d in uniq_d])
        v_doc = np.array([np.sum((xa_te_f[anchor_doc[te] == d] - xa_te_f[anchor_doc[te] == d].mean(0))**2) for d in uniq_d])
        db = rng_b.integers(0, len(uniq_d), size=(2000, len(uniq_d)))
        r2_diff_boot = (1.0 - e3_doc[db].sum(1) / v_doc[db].sum(1)) - (1.0 - e1_doc[db].sum(1) / v_doc[db].sum(1))
        h1_boot_report[tname] = {
            "n_active": int(active_mask.sum()),
            "n_both_finite": int(both_fin.sum()),
            "med_r_ortho_common": round(float(np.median(r1_bf)), 4),
            "med_r_ridge_common": round(float(np.median(r3_bf)), 4),
            "diff_common_finite": round(diff_common, 4),
            "diff_all_finite": round(diff_all, 4),
            "feat_boot_95ci": [round(float(np.quantile(feat_boot, 0.025)), 4), round(float(np.quantile(feat_boot, 0.975)), 4)],
            "doc_boot_r2_diff_95ci": [round(float(np.quantile(r2_diff_boot, 0.025)), 4), round(float(np.quantile(r2_diff_boot, 0.975)), 4)],
            "ap_pre_ortho": round(float(np.nanmedian(sc1["ap_pre"][active_mask])), 4),
            "ap_pre_ridge": round(float(np.nanmedian(sc3["ap_pre"][active_mask])), 4),
        }
        print(f"[PS-H1 Formal | {tname}] common_finite diff={diff_common:+.4f} CI={h1_boot_report[tname]['feat_boot_95ci']} (n={int(both_fin.sum())}) | AP_pre {h1_boot_report[tname]['ap_pre_ortho']:.3f}->{h1_boot_report[tname]['ap_pre_ridge']:.3f}", flush=True)

    # 4. PART A — Semantic Paraphrase vs. Surface-Foil Disambiguation!
    print("\n=== PART A: SEMANTIC PARAPHRASE vs. SURFACE-FOIL DISAMBIGUATION ===", flush=True)
    all_pf_texts = []
    pf_meta = []
    for item in PARAPHRASE_BENCH:
        for txt in item["positives"]:
            all_pf_texts.append(txt); pf_meta.append((item["fid"], item["concept"], 1))
        for txt in item["foils"]:
            all_pf_texts.append(txt); pf_meta.append((item["fid"], item["concept"], 0))

    pf_A = extract_prompt_max_acts(ps.SOURCE_MODEL, 22, all_pf_texts, is_gemma=True)
    pf_Q = extract_prompt_max_acts(ps.TARGETS["T_qwen"]["repo"], 22, all_pf_texts, is_gemma=False)
    pf_L = extract_prompt_max_acts(ps.TARGETS["T_llama"]["repo"], 26, all_pf_texts, is_gemma=False)

    def max_feat_preact(seq_list, mp, fid):
        scores = []
        w_col = sae.w_enc[:, fid].cpu().numpy()
        b_val = float(sae.b_enc[fid].item())
        for H in seq_list:
            Ha = H if mp is None else ps.apply_linear_map(H, mp)
            pa = Ha @ w_col + b_val
            scores.append(float(np.max(pa)))
        return scores

    pf_results = []
    for item in PARAPHRASE_BENCH:
        fid = item["fid"]
        idxs = [i for i, m in enumerate(pf_meta) if m[0] == fid]
        pos_i = [i for i in idxs if pf_meta[i][2] == 1]
        neg_i = [i for i in idxs if pf_meta[i][2] == 0]
        row = {"fid": fid, "concept": item["concept"]}
        for name, seqs, mp in [
            ("native_gemma4b", pf_A, None),
            ("qwen7b_ridge", pf_Q, maps["T_qwen"]["m3"]),
            ("llama8b_ridge", pf_L, maps["T_llama"]["m3"]),
        ]:
            sc_p = max_feat_preact([seqs[i] for i in pos_i], mp, fid)
            sc_n = max_feat_preact([seqs[i] for i in neg_i], mp, fid)
            row[name] = {
                "auroc": round(auroc_simple(sc_p, sc_n), 4),
                "mean_pos": round(float(np.mean(sc_p)), 2),
                "mean_neg": round(float(np.mean(sc_n)), 2),
                "gap": round(float(np.mean(sc_p) - np.mean(sc_n)), 2),
            }
        pf_results.append(row)
        print(f"  #{fid:5d} ({item['concept']:34s}): Gemma AUROC={row['native_gemma4b']['auroc']:.2f} | Qwen AUROC={row['qwen7b_ridge']['auroc']:.2f} (gap={row['qwen7b_ridge']['gap']:+.1f}) | Llama AUROC={row['llama8b_ridge']['auroc']:.2f} (gap={row['llama8b_ridge']['gap']:+.1f})", flush=True)

    # 5. PART B — Native-First Reverse-Ridge Causal Steering (PS-H4)!
    print("\n=== PART B: NATIVE-FIRST REVERSE-RIDGE CAUSAL STEERING (PS-H4) ===", flush=True)
    all_steer_feats = HIGH_FEATURES + LOW_FEATURES
    w_dec_all = sae.w_dec.cpu().numpy()  # (16384, 2560)

    # Build normalized decoder vectors + matched unrelated decoder control (derangement shift +11)
    rng_s = np.random.default_rng(42)
    unrelated_fids = rng_s.choice([j for j in range(16384) if j not in {f["fid"] for f in all_steer_feats}], size=len(all_steer_feats), replace=False)

    # Step B1: Native Gemma-3-4B steering sanity check at dose = 0.25 * RMS on STEER_PILOT_PROMPTS
    gemma_specs = []
    for f, ufid in zip(all_steer_feats, unrelated_fids):
        v = w_dec_all[f["fid"]]
        gemma_specs.append((f"feat_{f['fid']}", v / (np.linalg.norm(v) + 1e-12)))
    gemma_native_out = run_steering_on_model(ps.SOURCE_MODEL, 22, rms_A, gemma_specs, STEER_PILOT_PROMPTS, dose_frac=0.25, is_gemma=True)
    native_incoh = {k: sum(is_incoherent(x) for x in v) / len(v) for k, v in gemma_native_out.items()}
    print(f"Native Gemma-3-4B steering complete (mean incoherence={np.mean(list(native_incoh.values())):.3f})", flush=True)

    # Step B2: Reverse-Ridge target steering on Qwen2.5-7B (L22) & Llama-3.1-8B (L26)
    # Record mapped norm & forward-encoder cosine diagnostics before dose normalization!
    steer_outputs = {"native_gemma4b": gemma_native_out, "targets": {}, "vector_diagnostics": {}}
    for tname, repo, layer_idx, rms_t, dose_t in [
        ("T_qwen", ps.TARGETS["T_qwen"]["repo"], 22, rms_Q, 0.20),
        ("T_llama", ps.TARGETS["T_llama"]["repo"], 26, rms_L, 0.20),
    ]:
        W_rev = maps[tname]["m3_rev"]["W"]  # (2560, d_B)
        W_fwd = maps[tname]["m3"]["W"]      # (d_B, 2560)
        specs = []
        diags = {}
        for f, ufid in zip(all_steer_feats, unrelated_fids):
            fid = f["fid"]
            w_d = w_dec_all[fid]
            v_raw = w_d @ W_rev  # Reverse Ridge target direction
            v_norm = float(np.linalg.norm(v_raw))
            v_unit = v_raw / (v_norm + 1e-12)
            # Forward recovery cosine: does v_unit map back along w_d through W_fwd?
            w_back = v_unit @ W_fwd
            fwd_cos = float(np.dot(w_back, w_d) / (np.linalg.norm(w_back) * np.linalg.norm(w_d) + 1e-12))
            diags[str(fid)] = {"group": f["group"], "mapped_norm": round(v_norm, 4), "fwd_cos": round(fwd_cos, 4)}
            specs.append((f"feat_{fid}", v_unit))
            # Matched unrelated mapped decoder control
            u_raw = w_dec_all[int(ufid)] @ W_rev
            specs.append((f"ctrl_{fid}", u_raw / (np.linalg.norm(u_raw) + 1e-12)))

        outs = run_steering_on_model(repo, layer_idx, rms_t, specs, STEER_EVAL_PROMPTS, dose_frac=dose_t, is_gemma=False)
        incoh = {k: sum(is_incoherent(x) for x in v) / len(v) for k, v in outs.items()}
        print(f"[{tname}] Reverse-Ridge steering complete (dose={dose_t}*RMS, mean incoherence={np.mean(list(incoh.values())):.3f})", flush=True)
        steer_outputs["targets"][tname] = {"dose_frac": dose_t, "layer": layer_idx, "outputs": outs, "incoherence": incoh}
        steer_outputs["vector_diagnostics"][tname] = diags

    summary = {
        "h1_formal_closure": h1_boot_report,
        "paraphrase_vs_foil": pf_results,
        "mean_auroc": {
            m: round(float(np.mean([r[m]["auroc"] for r in pf_results])), 4)
            for m in ("native_gemma4b", "qwen7b_ridge", "llama8b_ridge")
        },
        "features": all_steer_feats,
        "pilot_prompts": STEER_PILOT_PROMPTS,
        "eval_prompts": STEER_EVAL_PROMPTS,
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(W / "v03_summary.json", "w"), indent=2, ensure_ascii=False)
    json.dump(steer_outputs, open(W / "v03_steering_generations.json", "w"), indent=1, ensure_ascii=False)
    print(f"=== V0.3 FRONTIER PRE-FLIGHT COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print("Mean Paraphrase-vs-Foil AUROC:", summary["mean_auroc"], flush=True)


if __name__ == "__main__":
    main()
