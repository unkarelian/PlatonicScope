#!/usr/bin/env python3
"""
Telescoping Universal Concept Genealogy (2019–2026) — Codex-Audited Runner

Sweeps 22 landmark ungated open-weight LLMs (2019 GPT-2 XL -> 2026 Qwen3.5-9B & Gemma-4-E4B-it)
on a SINGLE FROZEN COMMON-ANCHOR INTERSECTION across all tokenizers (eliminating tokenizer drop bias),
with:
  - Exact true-parent Base -> Instruct / Think / R1-Distill lineages (per Codex audit),
  - Identical raw text (NO chat templates),
  - Both val_select CKA-selected layer l* AND fixed 65%-depth sensitivity check,
  - Layer-0 Genealogy across all 8,081 Haiku-5.5-labeled Gemma Scope 2 concepts + Domain Dark Matter,
  - Layer-1 Horizon Extension: Full-Gemma-residualized TopK Delta_2k SAE on Qwen3-8B
    (trained on train_align, checkpoint selected on val_select, discovered on test_fold_A,
    confirmed out-of-sample on test_fold_B!),
  - Disjoint annot_pool top-activating snippet extraction for Haiku 5.5 labeling of newly evolved
    post-Gemma-3 universal Delta_2k features,
  - Automatic per-model HF cache cleanup so 22 models fit comfortably in <25 GB disk.
"""
import argparse
import collections
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sparse_neuralese import (
    GEMMA_LAYER,
    GEMMA_REPO,
    SAE_REPO,
    SAE_SUBDIR,
    JumpReLUSAE,
    apply_linear_map,
    calibrate_thresholds,
    fit_ridge_select,
    paired_bootstrap,
)

# 22-Model Verified Ungated 2019–2026 Roster (with exact true-parent lineages!)
ROSTER = [
    # (short_id, release_date, year_float, hf_repo, family, params_b, regime, parent_id)
    ("gpt2_xl",         "2019-11", 2019.85, "openai-community/gpt2-xl",                "GPT-2",     1.5, "base",     None),
    ("gpt_j_6b",        "2021-06", 2021.45, "EleutherAI/gpt-j-6b",                     "GPT-J",     6.0, "base",     None),
    ("opt_6.7b",        "2022-05", 2022.35, "facebook/opt-6.7b",                       "OPT",       6.7, "base",     None),
    ("pythia_6.9b",     "2023-02", 2023.15, "EleutherAI/pythia-6.9b-deduped",          "Pythia",    6.9, "base",     None),
    ("llama2_7b_base",  "2023-07", 2023.54, "NousResearch/Llama-2-7b-hf",              "Llama-2",   7.0, "base",     None),
    ("llama2_7b_chat",  "2023-07", 2023.55, "NousResearch/Llama-2-7b-chat-hf",         "Llama-2",   7.0, "instruct", "llama2_7b_base"),
    ("mistral_7b_it",   "2023-12", 2023.95, "unsloth/mistral-7b-instruct-v0.2",        "Mistral",   7.2, "instruct", None),
    ("gemma2_9b_it",    "2024-07", 2024.50, "unsloth/gemma-2-9b-it",                   "Gemma-2",   9.2, "instruct", None),
    ("llama31_8b_base", "2024-07", 2024.55, "unsloth/Meta-Llama-3.1-8B",               "Llama-3.1", 8.0, "base",     None),
    ("llama31_8b_it",   "2024-07", 2024.56, "unsloth/Meta-Llama-3.1-8B-Instruct",      "Llama-3.1", 8.0, "instruct", "llama31_8b_base"),
    ("qwen25_7b_base",  "2024-09", 2024.70, "Qwen/Qwen2.5-7B",                         "Qwen2.5",   7.6, "base",     None),
    ("qwen25_7b_it",    "2024-09", 2024.71, "Qwen/Qwen2.5-7B-Instruct",                "Qwen2.5",   7.6, "instruct", "qwen25_7b_base"),
    ("qwen25_math_7b",  "2024-09", 2024.72, "Qwen/Qwen2.5-Math-7B",                    "Qwen2.5",   7.6, "base_math","qwen25_7b_base"),
    ("r1_distill_qwen", "2025-01", 2025.05, "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "Qwen2.5-R1",7.6, "think",    "qwen25_math_7b"),
    ("r1_distill_llama","2025-01", 2025.06, "deepseek-ai/DeepSeek-R1-Distill-Llama-8B","Llama-R1",  8.0, "think",    "llama31_8b_base"),
    ("qwen3_8b_base",   "2025-04", 2025.32, "Qwen/Qwen3-8B-Base",                      "Qwen3",     8.2, "base",     None),
    ("qwen3_8b",        "2025-04", 2025.33, "Qwen/Qwen3-8B",                           "Qwen3",     8.2, "think",    "qwen3_8b_base"),
    ("olmo3_7b_base",   "2025-11", 2025.88, "allenai/Olmo-3-1025-7B",                  "OLMo-3",    7.0, "base",     None),
    ("olmo3_7b_it",     "2025-11", 2025.89, "allenai/Olmo-3-7B-Instruct",              "OLMo-3",    7.0, "instruct", "olmo3_7b_base"),
    ("olmo3_7b_think",  "2025-11", 2025.90, "allenai/Olmo-3-7B-Think",                 "OLMo-3",    7.0, "think",    "olmo3_7b_base"),
    ("qwen35_9b",       "2026-02", 2026.15, "Qwen/Qwen3.5-9B",                         "Qwen3.5",   9.0, "think",    None),
    ("gemma4_e4b_it",   "2026-03", 2026.25, "google/gemma-4-E4B-it",                   "Gemma-4",   8.0, "instruct", None),
]

DOMAINS = ["encyclopedic", "code", "math", "dialogue", "fiction", "multilingual"]
CAND_FRACS = [0.50, 0.58, 0.65, 0.72, 0.80]


def get_text_layers(model):
    """Universal transformer block list resolver across GPT-2, GPT-J, OPT, NeoX, Llama, Mistral, Qwen2/3/3.5, Gemma2/3/4, OLMo2/3."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, list)) and len(obj) >= 8:
            return obj, ".".join(path)
    raise RuntimeError(f"Could not resolve transformer layers for {type(model).__name__}")


def clear_hf_model_cache(repo_id: str, purge_blobs: bool = True):
    """Delete HF cache directory AND content-addressed hub/blobs to keep disk flat (<25 GB across 22 models)."""
    slug = "models--" + repo_id.replace("/", "--")
    for base in [
        Path.home() / ".cache" / "huggingface" / "hub",
        Path(os.environ.get("HF_HOME", "")) / "hub" if os.environ.get("HF_HOME") else None,
    ]:
        if not base:
            continue
        if (base / slug).exists():
            shutil.rmtree(base / slug, ignore_errors=True)
        if purge_blobs and (base / "blobs").exists():
            shutil.rmtree(base / "blobs", ignore_errors=True)
            (base / "blobs").mkdir(exist_ok=True)
    xet_dir = Path.home() / ".cache" / "huggingface" / "xet"
    if purge_blobs and xet_dir.exists():
        shutil.rmtree(xet_dir, ignore_errors=True)


def tokenize_char_ends(tok, text: str, max_tokens: int = 256):
    """Map exact non-empty character-end offsets -> token index (skipping token index < 8)."""
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=max_tokens, add_special_tokens=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    c2i = {}
    for idx, (s, e) in enumerate(offs):
        if idx < 8 or e <= s:
            continue
        # Keep the LAST token ending at char offset e so multi-byte UTF-8 chars in GPT-2/OPT/Pythia align after completion
        c2i[e] = idx
    return ids, c2i


def build_common_anchors(docs: list, tok_gemma, roster_toks: dict, max_anchors: int = 64, max_tokens: int = 256):
    """Build BOTH pairwise Gemma<->model anchor stats AND a single frozen common-anchor intersection across ALL valid models."""
    # First tokenize Gemma once
    g_data = []
    for d in docs:
        g_ids, g_map = tokenize_char_ends(tok_gemma, d["text"], max_tokens=max_tokens)
        g_data.append((g_ids, g_map))

    # Tokenize each model and compute pairwise retention + common char-end intersection
    m_data = {}
    pairwise_ret = {}
    common_sets = [set(g_map.keys()) for _, g_map in g_data]

    for sid, tok in roster_toks.items():
        per_doc = []
        dom_ret = collections.defaultdict(list)
        for di, d in enumerate(docs):
            m_ids, m_map = tokenize_char_ends(tok, d["text"], max_tokens=max_tokens)
            per_doc.append((m_ids, m_map))
            g_keys = set(g_data[di][1].keys())
            if g_keys:
                inter = g_keys & set(m_map.keys())
                dom_ret[d["domain"]].append(len(inter) / len(g_keys))
                common_sets[di] &= set(m_map.keys())
        m_data[sid] = per_doc
        pairwise_ret[sid] = {dom: round(float(np.mean(v)), 4) for dom, v in dom_ret.items()}

    # Subsample deterministically up to max_anchors from the strict common intersection!
    common_docs = []
    common_ret_dom = collections.defaultdict(list)
    dropped_dom = collections.Counter()
    for di, d in enumerate(docs):
        g_keys = g_data[di][1]
        c_ends = sorted(common_sets[di])
        if g_keys:
            common_ret_dom[d["domain"]].append(len(c_ends) / len(g_keys))
        if len(c_ends) < 4:
            dropped_dom[d["domain"]] += 1
            continue
        if len(c_ends) > max_anchors:
            pick = np.linspace(0, len(c_ends) - 1, max_anchors, dtype=int)
            c_ends = [c_ends[k] for k in pick]
        entry = {
            "doc_id": d["doc_id"],
            "domain": d["domain"],
            "split": d["split"],
            "char_ends": c_ends,
            "g_ids": g_data[di][0],
            "g_pos": [g_keys[ce] for ce in c_ends],
        }
        for sid in roster_toks:
            m_ids, m_map = m_data[sid][di]
            entry[f"{sid}_ids"] = m_ids
            entry[f"{sid}_pos"] = [m_map[ce] for ce in c_ends]
        common_docs.append(entry)

    audit = {
        "n_docs_total": len(docs),
        "n_docs_kept_common": len(common_docs),
        "n_anchors_common": sum(len(x["char_ends"]) for x in common_docs),
        "dropped_by_domain": dict(dropped_dom),
        "common_retention_by_domain": {dom: round(float(np.mean(v)), 4) for dom, v in common_ret_dom.items()},
        "pairwise_retention": pairwise_ret,
    }
    print(f"Common-anchor intersection across ALL {len(roster_toks)+1} models: {audit['n_docs_kept_common']}/{len(docs)} docs, {audit['n_anchors_common']} shared anchors", flush=True)
    print(f"  Common retention by domain: {audit['common_retention_by_domain']}", flush=True)
    return common_docs, audit


def within_doc_cka(X: np.ndarray, Y: np.ndarray, doc_ids: np.ndarray) -> float:
    """Fast within-doc centered linear CKA on GPU."""
    Xc = X.astype(np.float32).copy()
    Yc = Y.astype(np.float32).copy()
    for did in np.unique(doc_ids):
        m = doc_ids == did
        if m.sum() > 1:
            Xc[m] -= Xc[m].mean(axis=0, keepdims=True)
            Yc[m] -= Yc[m].mean(axis=0, keepdims=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.from_numpy(Xc).to(dev)
    Yt = torch.from_numpy(Yc).to(dev)
    xy = torch.linalg.norm(Xt.T @ Yt, ord="fro").pow(2)
    xx = torch.linalg.norm(Xt.T @ Xt, ord="fro")
    yy = torch.linalg.norm(Yt.T @ Yt, ord="fro")
    return float((xy / (xx * yy + 1e-12)).item())


@torch.no_grad()
def extract_layers_for_docs(model, layer_idxs: list, docs: list, key_prefix: str, bs: int = 16):
    """Extract multiple candidate layers in a SINGLE batched pass over docs!"""
    layers, layer_path = get_text_layers(model)
    dev = next(model.parameters()).device
    buf = {}
    handles = []
    for li in layer_idxs:
        def make_hook(idx):
            def fn(_m, _inp, out):
                buf[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return fn
        handles.append(layers[li].register_forward_hook(make_hook(li)))

    out_per_layer = {li: [] for li in layer_idxs}
    splits, doc_ids, domains = [], [], []
    # For multimodal ConditionalGeneration models (e.g. Gemma-4), run the text backbone directly
    # so we avoid both 262k LM-head VRAM and transformers 5.x logits_to_keep=1 sequence pruning!
    runner = model
    use_ltk = True
    if layer_path == "model.language_model.layers" and hasattr(model, "model") and hasattr(model.model, "language_model"):
        runner = model.model.language_model
        use_ltk = False
    else:
        try:
            t0_ids = torch.tensor([docs[0][f"{key_prefix}_ids"][:16]], dtype=torch.long, device=dev)
            _ = runner(input_ids=t0_ids, use_cache=False, logits_to_keep=1)
        except (TypeError, ValueError):
            use_ltk = False

    try:
        prepend_bos = 2 if key_prefix == "gemma4_e4b_it" else None
        for i in range(0, len(docs), bs):
            batch = docs[i:i + bs]
            if prepend_bos is not None:
                seqs = [[prepend_bos] + b[f"{key_prefix}_ids"] for b in batch]
            else:
                seqs = [b[f"{key_prefix}_ids"] for b in batch]
            max_l = max(len(s) for s in seqs)
            inp = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
            mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
            for bi, s in enumerate(seqs):
                inp[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                mask[bi, :len(s)] = 1
            if use_ltk:
                _ = runner(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
            else:
                _ = runner(input_ids=inp, attention_mask=mask, use_cache=False)
            for li in layer_idxs:
                H = buf[li]
                for bi, b in enumerate(batch):
                    pos = [p + 1 for p in b[f"{key_prefix}_pos"]] if prepend_bos is not None else b[f"{key_prefix}_pos"]
                    out_per_layer[li].append(H[bi, pos].float().cpu().numpy())
            for b in batch:
                n_p = len(b[f"{key_prefix}_pos"])
                splits.extend([b["split"]] * n_p)
                doc_ids.extend([b["doc_id"]] * n_p)
                domains.extend([b["domain"]] * n_p)
    finally:
        for h in handles:
            h.remove()

    H_dict = {li: np.concatenate(out_per_layer[li], axis=0) for li in layer_idxs}
    return H_dict, np.array(splits), np.array(doc_ids), np.array(domains), layer_path


@torch.no_grad()
def compute_within_doc_r_matrix(Z_true: np.ndarray, Z_pred: np.ndarray, doc_ids: np.ndarray, chunk: int = 2048):
    """Exact within-doc centered Pearson r per feature across all F features on GPU."""
    N, F_dim = Z_true.shape
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uniq, inv = np.unique(doc_ids, return_inverse=True)
    inv_t = torch.from_numpy(inv).to(dev)
    counts = torch.bincount(inv_t).float().clamp(min=1.0).unsqueeze(1)  # [D_docs, 1]
    n_docs = len(uniq)

    r_out = np.full(F_dim, np.nan, dtype=np.float32)
    for s in range(0, F_dim, chunk):
        e = min(F_dim, s + chunk)
        A = torch.from_numpy(Z_true[:, s:e].astype(np.float32)).to(dev)
        B = torch.from_numpy(Z_pred[:, s:e].astype(np.float32)).to(dev)
        # Subtract per-doc means vectorized via scatter_add
        sumA = torch.zeros((n_docs, e - s), device=dev)
        sumB = torch.zeros((n_docs, e - s), device=dev)
        sumA.index_add_(0, inv_t, A)
        sumB.index_add_(0, inv_t, B)
        Ac = A - (sumA / counts)[inv_t]
        Bc = B - (sumB / counts)[inv_t]
        num = (Ac * Bc).sum(dim=0)
        den = torch.sqrt(Ac.pow(2).sum(dim=0) * Bc.pow(2).sum(dim=0))
        valid = den > 1e-8
        rv = torch.full((e - s,), float("nan"), device=dev)
        rv[valid] = (num[valid] / den[valid]).clamp(-1.0, 1.0)
        r_out[s:e] = rv.cpu().numpy()
    return r_out


def compute_domain_dark_matter(H_gemma: np.ndarray, H_target: np.ndarray, splits: np.ndarray, domains: np.ndarray):
    """Bidirectional Domain Dark Matter: 1 - R^2 of Gemma L22 -> Target l* on test_eval per domain."""
    m_tr = splits == "train_align"
    m_vs = splits == "val_select"
    m_te = (splits == "test_fold_A") | (splits == "test_fold_B")
    mp_g2t = fit_ridge_select(H_gemma[m_tr], H_target[m_tr], H_gemma[m_vs], H_target[m_vs])
    Ht_hat = apply_linear_map(H_gemma[m_te], mp_g2t)
    Ht_true = H_target[m_te]
    dm = {}
    for dom in DOMAINS:
        m = domains[m_te] == dom
        if m.sum() < 10:
            continue
        yt = Ht_true[m]
        yp = Ht_hat[m]
        ss_res = float(((yt - yp) ** 2).sum())
        ss_tot = float(((yt - yt.mean(axis=0, keepdims=True)) ** 2).sum())
        dm[dom] = round(ss_res / max(ss_tot, 1e-12), 4)
    return dm, mp_g2t


class TopKDeltaSAE(nn.Module):
    """Fast 2,048-feature TopK residual Delta-SAE (Codex-audited: train on train_align, select on val_select!)."""
    def __init__(self, d_in: int, d_sae: int = 2048, k: int = 32):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(torch.randn(d_in, d_sae) * (1.0 / math.sqrt(d_in)))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(F.normalize(torch.randn(d_sae, d_in), dim=1))

    def encode(self, x):
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        vals, idxs = torch.topk(F.relu(pre), k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idxs, vals)
        return z

    def forward(self, x):
        z = self.encode(x)
        x_hat = z @ F.normalize(self.W_dec, dim=1) + self.b_dec
        return x_hat, z


def train_delta_sae_strict(R_tr: np.ndarray, R_vs: np.ndarray, d_sae: int = 2048, k: int = 32, epochs: int = 18, bs: int = 512):
    """Train TopK Delta_2k strictly on train_align, select best checkpoint strictly on val_select R^2!"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr = torch.from_numpy(R_tr.astype(np.float32)).to(dev)
    X_vs = torch.from_numpy(R_vs.astype(np.float32)).to(dev)
    mu = X_tr.mean(dim=0)
    var_vs = ((X_vs - X_vs.mean(dim=0)) ** 2).sum().item()

    sae = TopKDeltaSAE(X_tr.shape[1], d_sae=d_sae, k=k).to(dev)
    sae.b_dec.data.copy_(mu)
    opt = torch.optim.Adam(sae.parameters(), lr=1.5e-3)
    best_r2 = -1e9
    best_sd = None
    N = X_tr.shape[0]
    t0 = time.time()
    for ep in range(epochs):
        sae.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            xb = X_tr[perm[i:i + bs]]
            opt.zero_grad(set_to_none=True)
            xh, _ = sae(xb)
            loss = F.mse_loss(xh, xb)
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.W_dec.data.copy_(F.normalize(sae.W_dec.data, dim=1))
        sae.eval()
        with torch.no_grad():
            xh_v, _ = sae(X_vs)
            r2_v = 1.0 - float(((X_vs - xh_v) ** 2).sum().item()) / max(var_vs, 1e-12)
        if r2_v > best_r2:
            best_r2 = r2_v
            best_sd = {k_: v_.detach().cpu().clone() for k_, v_ in sae.state_dict().items()}
    sae.load_state_dict({k_: v_.to(dev) for k_, v_ in best_sd.items()})
    sae.eval()
    print(f"  Trained TopK Delta_2k (d_sae={d_sae}, k={k}) in {time.time()-t0:.1f}s | best val_select R2={best_r2:.4f}", flush=True)
    return sae, best_r2


@torch.no_grad()
def encode_delta_batched(sae: TopKDeltaSAE, R: np.ndarray, bs: int = 1024) -> np.ndarray:
    dev = next(sae.parameters()).device
    out = []
    for i in range(0, len(R), bs):
        xb = torch.from_numpy(R[i:i + bs].astype(np.float32)).to(dev)
        out.append(sae.encode(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/genealogy")
    ap.add_argument("--corpus", default="/content/genealogy/corpus_manifest.json")
    ap.add_argument("--labels", default="/content/genealogy/atlas_concept_labels.json")
    ap.add_argument("--taxonomy", default="/content/genealogy/atlas_taxonomy_analysis.json")
    ap.add_argument("--bs", type=int, default=24)
    args = ap.parse_args()

    t_global = time.time()
    wd = Path(args.work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    cache_dir = wd / "hidden_cache"
    cache_dir.mkdir(exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    docs = json.loads(Path(args.corpus).read_text())["docs"]
    labels_doc = json.loads(Path(args.labels).read_text())["features"]
    tax_doc = json.loads(Path(args.taxonomy).read_text())
    active_ids = np.array(sorted(int(k) for k in labels_doc.keys()), dtype=np.int64)
    print(f"Loaded {len(docs)} corpus docs and {len(active_ids)} labeled active Gemma Scope 2 features", flush=True)

    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer
    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None
    import transformers
    print(f"transformers version: {transformers.__version__}", flush=True)

    def load_text_backbone(repo_id: str):
        for cls in [AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel]:
            if cls is None:
                continue
            m = None
            try:
                # Load & cast to bfloat16 on CPU first so fp32 .bin checkpoints (e.g. pythia/gpt-j) never spike 28 GB on GPU!
                m = cls.from_pretrained(repo_id, dtype=torch.bfloat16, low_cpu_mem_usage=True)
                return m.to(device=dev, dtype=torch.bfloat16)
            except torch.cuda.OutOfMemoryError:
                del m; m = None
                gc.collect(); torch.cuda.empty_cache()
                return cls.from_pretrained(repo_id, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto")
            except Exception:
                del m; m = None
                continue
        raise RuntimeError(f"All AutoModel loaders failed for {repo_id}")

    # 1. Preflight all 22 tokenizers + configs BEFORE touching GPU so common anchor set is 100% clean!
    tok_gemma = AutoTokenizer.from_pretrained(GEMMA_REPO)
    valid_roster = []
    roster_toks = {}
    skipped_models = []
    for entry in ROSTER:
        sid, dt, yr, repo, fam, pb, reg, parent = entry
        try:
            cfg = AutoConfig.from_pretrained(repo, trust_remote_code=False)
            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
            # Check fast tokenizer offset_mapping support
            _ = tok("Hello world test.", return_offsets_mapping=True)
            roster_toks[sid] = tok
            valid_roster.append(entry)
            print(f"  [TOK OK]   {sid:18s} ({repo}) type={cfg.model_type}", flush=True)
        except Exception as e:
            skipped_models.append({"id": sid, "repo": repo, "stage": "tokenizer/config", "error": str(e)[:200]})
            print(f"  [TOK SKIP] {sid:18s} ({repo}): {e}", flush=True)

    # Build strict frozen common-anchor intersection across ALL valid models!
    common_docs, anchor_audit = build_common_anchors(docs, tok_gemma, roster_toks, max_anchors=64, max_tokens=256)
    val_sel_docs = [d for d in common_docs if d["split"] == "val_select"]
    annot_docs = [d for d in common_docs if d["split"] == "annot_pool"]

    # 2. Extract frozen Gemma-3-4B L22 activations + native SAE activations on all common anchors!
    print(f"\n=== Stage 0: Frozen Source Backbone ({GEMMA_REPO} L{GEMMA_LAYER}) ===", flush=True)
    sae = JumpReLUSAE.from_hf(SAE_REPO, SAE_SUBDIR, device=dev)
    if (cache_dir / "Hg.npy").exists():
        print("  Resuming Stage 0 Hg.npy from local cache!", flush=True)
        Hg = np.load(cache_dir / "Hg.npy").astype(np.float32)
        splits, doc_ids, domains = [], [], []
        for b in common_docs:
            n_p = len(b["g_pos"])
            splits.extend([b["split"]] * n_p)
            doc_ids.extend([b["doc_id"]] * n_p)
            domains.extend([b["domain"]] * n_p)
        splits, doc_ids, domains = np.array(splits), np.array(doc_ids), np.array(domains)
    else:
        gemma = load_text_backbone(GEMMA_REPO)
        gemma.eval()
        Hg_dict, splits, doc_ids, domains, g_path = extract_layers_for_docs(gemma, [GEMMA_LAYER], common_docs, "g", bs=args.bs)
        Hg = Hg_dict[GEMMA_LAYER]
        del gemma; gc.collect(); torch.cuda.empty_cache()
        clear_hf_model_cache(GEMMA_REPO)
        np.save(cache_dir / "Hg.npy", Hg.astype(np.float16))

    m_tr = splits == "train_align"
    m_vs = splits == "val_select"
    m_vc = splits == "val_calib"
    m_an = splits == "annot_pool"
    m_fa = splits == "test_fold_A"
    m_fb = splits == "test_fold_B"
    m_te = m_fa | m_fb

    # Compute native Gemma-3-4B SAE activations on active_ids for test_fold_A, test_fold_B, and train_align
    @torch.no_grad()
    def sae_encode_active(H_np: np.ndarray, thr_np: np.ndarray) -> np.ndarray:
        W_sub = sae.w_enc[:, active_ids].to(dev, dtype=torch.float32)
        b_sub = sae.b_enc[active_ids].to(dev, dtype=torch.float32)
        th_t = torch.from_numpy(thr_np[active_ids].astype(np.float32)).to(dev)
        out = []
        for i in range(0, len(H_np), 2048):
            hb = torch.from_numpy(H_np[i:i + 2048].astype(np.float32)).to(dev)
            pre = hb @ W_sub + b_sub
            acts = torch.where(pre > th_t[None, :], pre, torch.zeros_like(pre))
            out.append(acts.cpu().numpy())
        return np.concatenate(out, axis=0)

    nat_thr_full = sae.threshold.detach().cpu().numpy().astype(np.float32)
    Z_g_fa = sae_encode_active(Hg[m_fa], nat_thr_full)
    Z_g_fb = sae_encode_active(Hg[m_fb], nat_thr_full)
    Z_g_te = np.concatenate([Z_g_fa, Z_g_fb], axis=0)
    doc_ids_te = np.concatenate([doc_ids[m_fa], doc_ids[m_fb]], axis=0)

    # Pre-save Gemma anchors already saved above
    print(f"  Gemma common anchors: total={len(Hg)}, train={m_tr.sum()}, val_sel={m_vs.sum()}, val_cal={m_vc.sum()}, foldA={m_fa.sum()}, foldB={m_fb.sum()}", flush=True)

    # 3. Sweep every model in valid_roster! (with per-model checkpoint resume!)
    ckpt_dir = wd / "model_ckpts"
    ckpt_dir.mkdir(exist_ok=True)
    model_results = {}
    r_matrix_best = {}    # sid -> float32[8081] on test_eval (foldA+foldB)
    r_matrix_foldA = {}   # sid -> float32[8081] on foldA
    r_matrix_foldB = {}   # sid -> float32[8081] on foldB
    r_matrix_fix65 = {}   # sid -> float32[8081] on fixed 65% depth (Codex sensitivity!)
    completed_roster = []

    for mi, entry in enumerate(valid_roster):
        sid, dt, yr, repo, fam, pb, reg, parent = entry
        t_m = time.time()
        ckpt_json = ckpt_dir / f"{sid}.json"
        ckpt_npz = ckpt_dir / f"{sid}.npz"
        if ckpt_json.exists() and ckpt_npz.exists() and (cache_dir / f"H_{sid}.npy").exists():
            d_c = np.load(ckpt_npz)
            r_matrix_best[sid] = d_c["r_te"]
            r_matrix_foldA[sid] = d_c["r_fa"]
            r_matrix_foldB[sid] = d_c["r_fb"]
            r_matrix_fix65[sid] = d_c["r_f65"]
            model_results[sid] = json.loads(ckpt_json.read_text())
            completed_roster.append(entry)
            print(f"\n=== [{mi+1}/{len(valid_roster)}] {sid} RESUMED FROM CKPT (med_r Q_Univ={model_results[sid]['median_r_q_univ']:.4f}) ===", flush=True)
            continue
        print(f"\n=== [{mi+1}/{len(valid_roster)}] {sid} ({dt} | {repo}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB ===", flush=True)
        mdl = None
        layers = None
        try:
            mdl = load_text_backbone(repo)
            mdl.eval()
            layers, lpath = get_text_layers(mdl)
            n_layers = len(layers)
            del layers; layers = None
            cand_layers = sorted(set(max(1, min(n_layers - 1, int(round(f * n_layers)))) for f in CAND_FRACS))
            fix65_layer = max(1, min(n_layers - 1, int(round(0.65 * n_layers))))
            if fix65_layer not in cand_layers:
                cand_layers = sorted(cand_layers + [fix65_layer])

            # Step A: Fast layer sweep on val_select (120 docs only!)
            H_vs_dict, _, vs_dids, _, _ = extract_layers_for_docs(mdl, cand_layers, val_sel_docs, sid, bs=args.bs)
            ckas = {}
            for li in cand_layers:
                ckas[str(li)] = round(within_doc_cka(H_vs_dict[li], Hg[m_vs], vs_dids), 4)
            best_layer = max(cand_layers, key=lambda li: ckas[str(li)])
            extract_ls = sorted({best_layer, fix65_layer})
            print(f"  layers={n_layers} ({lpath}) | val_select CKAs={ckas} | best=L{best_layer}, fix65=L{fix65_layer}", flush=True)
            del H_vs_dict

            # Step B: Extract best_layer (+ fix65_layer if different) on all common_docs in 1 pass!
            H_all_dict, _, _, _, _ = extract_layers_for_docs(mdl, extract_ls, common_docs, sid, bs=args.bs)
            del mdl; mdl = None
            gc.collect(); torch.cuda.empty_cache()
            clear_hf_model_cache(repo, purge_blobs=True)

            # Save best_layer hidden states compactly for Layer-1 Delta_2k cross-projection!
            H_best = H_all_dict[best_layer]
            np.save(cache_dir / f"H_{sid}.npy", H_best.astype(np.float16))

            def eval_layer(H_m: np.ndarray):
                mp = fit_ridge_select(H_m[m_tr], Hg[m_tr], H_m[m_vs], Hg[m_vs])
                Hg_hat_vc = apply_linear_map(H_m[m_vc], mp)
                cal_out = calibrate_thresholds(sae, Hg[m_vc], Hg_hat_vc, doc_ids[m_vc])
                cal_th = cal_out["thresholds"]
                Z_fa = sae_encode_active(apply_linear_map(H_m[m_fa], mp), cal_th)
                Z_fb = sae_encode_active(apply_linear_map(H_m[m_fb], mp), cal_th)
                r_fa = compute_within_doc_r_matrix(Z_g_fa, Z_fa, doc_ids[m_fa])
                r_fb = compute_within_doc_r_matrix(Z_g_fb, Z_fb, doc_ids[m_fb])
                r_te = compute_within_doc_r_matrix(Z_g_te, np.concatenate([Z_fa, Z_fb], axis=0), doc_ids_te)
                torch.cuda.empty_cache()
                return r_te, r_fa, r_fb, mp

            r_te, r_fa, r_fb, mp_best = eval_layer(H_best)
            if fix65_layer != best_layer:
                r_f65, _, _, _ = eval_layer(H_all_dict[fix65_layer])
            else:
                r_f65 = r_te.copy()

            dm, _ = compute_domain_dark_matter(Hg, H_best, splits, domains)
            q_univ_mask = np.array([labels_doc[str(int(fid))]["quadrant"] == "Q_Universal" for fid in active_ids], dtype=bool)
            m4_mask = np.array([labels_doc[str(int(fid))]["monosemanticity"] >= 4 for fid in active_ids], dtype=bool)

            med_all = float(np.nanmedian(r_te))
            med_qu = float(np.nanmedian(r_te[q_univ_mask]))
            med_qu_f65 = float(np.nanmedian(r_f65[q_univ_mask]))
            med_m4 = float(np.nanmedian(r_te[m4_mask]))
            frac_045 = float(np.nanmean(r_te >= 0.45))

            r_matrix_best[sid] = r_te
            r_matrix_foldA[sid] = r_fa
            r_matrix_foldB[sid] = r_fb
            r_matrix_fix65[sid] = r_f65
            completed_roster.append(entry)

            model_results[sid] = {
                "id": sid, "date": dt, "year": yr, "repo": repo, "family": fam,
                "params_b": pb, "regime": reg, "parent": parent,
                "n_layers": n_layers, "layer_path": lpath, "best_layer": best_layer, "fix65_layer": fix65_layer,
                "val_ckas": ckas,
                "median_r_all": round(med_all, 4),
                "median_r_q_univ": round(med_qu, 4),
                "median_r_q_univ_fix65": round(med_qu_f65, 4),
                "median_r_mono4": round(med_m4, 4),
                "frac_r_ge_045": round(frac_045, 4),
                "n_finite": int(np.isfinite(r_te).sum()),
                "dark_matter_by_domain": dm,
                "mean_dark_matter": round(float(np.mean(list(dm.values()))), 4),
                "elapsed_s": round(time.time() - t_m, 1),
            }
            ckpt_json.write_text(json.dumps(model_results[sid], indent=2))
            np.savez_compressed(ckpt_npz, r_te=r_te, r_fa=r_fa, r_fb=r_fb, r_f65=r_f65)
            print(
                f"  DONE {sid} in {time.time()-t_m:.1f}s | med_r(all)={med_all:.4f} | med_r(Q_Univ)={med_qu:.4f} "
                f"(fix65={med_qu_f65:.4f}) | r>=0.45: {frac_045*100:.1f}% | mean_DM={model_results[sid]['mean_dark_matter']:.3f}",
                flush=True,
            )
            del H_all_dict, H_best; gc.collect()
        except Exception as e:
            skipped_models.append({"id": sid, "repo": repo, "stage": "load/extract", "error": str(e)[:300]})
            print(f"  [ERROR SKIP] {sid}: {e}", flush=True)
            del layers, mdl; layers = None; mdl = None
            gc.collect(); torch.cuda.empty_cache()
            clear_hf_model_cache(repo, purge_blobs=True)

    # =====================================================================
    # STAGE 2: Layer-1 Horizon Extension — Full-Gemma-Residualized Delta_2k on Qwen3-8B!
    # Strict Codex anti-leakage protocol:
    #   - Train Delta_2k on train_align, select checkpoint on val_select
    #   - Discover post-Gemma-3 universal features STRICTLY on test_fold_A
    #   - Confirm out-of-sample STRICTLY on test_fold_B!
    # =====================================================================
    delta_summary = {}
    delta_packets_out = []
    anchor_sid = "qwen3_8b" if "qwen3_8b" in model_results else completed_roster[-1][0]
    print(f"\n=== Stage 2: Layer-1 Post-Gemma-3 Horizon Extension (Full-Gemma Residual Delta_2k on {anchor_sid}) ===", flush=True)
    H_anc = np.load(cache_dir / f"H_{anchor_sid}.npy").astype(np.float32)

    # Full dense Gemma-3-4B L22 -> anchor Ridge fit on train_align (Codex full-Gemma sensitivity!)
    mp_g2anc = fit_ridge_select(Hg[m_tr], H_anc[m_tr], Hg[m_vs], H_anc[m_vs])
    R_anc = H_anc - apply_linear_map(Hg, mp_g2anc)
    # Check explained variance of Gemma on anchor test_eval
    r2_gemma_on_anc = 1.0 - float((R_anc[m_te] ** 2).sum()) / float(((H_anc[m_te] - H_anc[m_te].mean(0, keepdims=True)) ** 2).sum())
    print(f"  Full dense Gemma L22 explains R2={r2_gemma_on_anc:.4f} of {anchor_sid} (residual Dark Matter={1-r2_gemma_on_anc:.4f})", flush=True)

    delta_sae, delta_val_r2 = train_delta_sae_strict(R_anc[m_tr], R_anc[m_vs], d_sae=2048, k=32, epochs=18, bs=512)
    Z_d_fa = encode_delta_batched(delta_sae, R_anc[m_fa])
    Z_d_fb = encode_delta_batched(delta_sae, R_anc[m_fb])
    Z_d_an = encode_delta_batched(delta_sae, R_anc[m_an])

    # Project EVERY OTHER model into R_anc via closed-form Ridge on train_align!
    delta_r_fa = {}
    delta_r_fb = {}
    for entry in completed_roster:
        sid = entry[0]
        if sid == anchor_sid:
            continue
        Hm = np.load(cache_dir / f"H_{sid}.npy").astype(np.float32)
        mp_m2r = fit_ridge_select(Hm[m_tr], R_anc[m_tr], Hm[m_vs], R_anc[m_vs])
        Zm_fa = encode_delta_batched(delta_sae, apply_linear_map(Hm[m_fa], mp_m2r))
        Zm_fb = encode_delta_batched(delta_sae, apply_linear_map(Hm[m_fb], mp_m2r))
        delta_r_fa[sid] = compute_within_doc_r_matrix(Z_d_fa, Zm_fa, doc_ids[m_fa])
        delta_r_fb[sid] = compute_within_doc_r_matrix(Z_d_fb, Zm_fb, doc_ids[m_fb])
        print(f"  Delta_2k projection {sid:18s}: foldA med_r={float(np.nanmedian(delta_r_fa[sid])):.4f} | foldB med_r={float(np.nanmedian(delta_r_fb[sid])):.4f}", flush=True)

    # Strict Fold-A Discovery -> Fold-B Confirmation for CG-H5!
    non_qwen_modern = [s for s in ["r1_distill_llama", "olmo3_7b_think", "olmo3_7b_it", "gemma4_e4b_it"] if s in delta_r_fa]
    early_base = [s for s in ["gpt2_xl", "gpt_j_6b", "opt_6.7b", "pythia_6.9b"] if s in delta_r_fa]
    if len(non_qwen_modern) >= 2 and len(early_base) >= 2:
        mod_fa = np.stack([np.nan_to_num(delta_r_fa[s], nan=0.0) for s in non_qwen_modern], axis=0)
        ear_fa = np.stack([np.nan_to_num(delta_r_fa[s], nan=0.0) for s in early_base], axis=0)
        mod_fb = np.stack([np.nan_to_num(delta_r_fb[s], nan=0.0) for s in non_qwen_modern], axis=0)
        ear_fb = np.stack([np.nan_to_num(delta_r_fb[s], nan=0.0) for s in early_base], axis=0)

        # Discover strictly on Fold A: >=2 distinct non-Qwen 2025-2026 models with r >= 0.40 AND mean early <= 0.25
        n_mod_ge40_fa = (mod_fa >= 0.40).sum(axis=0)
        mean_ear_fa = ear_fa.mean(axis=0)
        disc_ids = np.where((n_mod_ge40_fa >= 2) & (mean_ear_fa <= 0.25))[0]
        # Also track broader "all modern universal" in Delta_2k (>=2 non-Qwen modern with r >= 0.40 regardless of early)
        broad_ids = np.where(n_mod_ge40_fa >= 2)[0]

        # Confirm STRICTLY on held-out Fold B!
        if len(disc_ids) > 0:
            mod_mean_fb = mod_fb[:, disc_ids].mean(axis=0)
            ear_mean_fb = ear_fb[:, disc_ids].mean(axis=0)
            b_h5 = paired_bootstrap(mod_mean_fb - ear_mean_fb)
            n_confirmed_fb = int(((mod_fb[:, disc_ids] >= 0.35).sum(axis=0) >= 2).sum())
        else:
            b_h5 = {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_two": 1.0, "n": 0}
            n_confirmed_fb = 0

        # Also overall Fold-B modern vs early mean across ALL 2048 Delta_2k features
        b_all_delta = paired_bootstrap(mod_fb.mean(axis=0) - ear_fb.mean(axis=0))
        print(
            f"  [CG-H5 STRICT FOLD-A -> FOLD-B] Discovered={len(disc_ids)} (broad={len(broad_ids)}) | "
            f"Confirmed Fold-B (>=2 modern >=0.35)={n_confirmed_fb} | "
            f"Fold-B Modern-Early diff=+{b_h5['mean']:.4f} (95% CI [{b_h5['ci_lo']:.4f}, {b_h5['ci_hi']:.4f}], p={b_h5['p_two']:.4g})",
            flush=True,
        )

        # Extract disjoint annot_pool top activating text snippets for discovered (+ top broad) Delta_2k features!
        # Map annot_pool anchor indices back to raw text windows around char_end!
        an_meta = []
        doc_text_by_id = {d["doc_id"]: d["text"] for d in docs}
        for d in annot_docs:
            txt = doc_text_by_id[d["doc_id"]]
            for ce in d["char_ends"]:
                lo = max(0, ce - 90)
                hi = min(len(txt), ce + 70)
                snip = txt[lo:ce] + " [[*]] " + txt[ce:hi]
                an_meta.append((d["doc_id"], d["domain"], snip))

        # Rank top 150 features to packetize (all disc_ids first, then top broad_ids by Fold-B modern mean)
        priority = list(disc_ids)
        extra = [int(i) for i in np.argsort(-mod_fb.mean(axis=0)) if int(i) not in set(priority)]
        to_packet = (priority + extra)[:150]
        for dfid in to_packet:
            acts_f = Z_d_an[:, int(dfid)]
            nz = np.where(acts_f > 0)[0]
            if len(nz) == 0:
                continue
            top_k = nz[np.argsort(-acts_f[nz])[:8]]
            snips = []
            seen_d = set()
            for ai in top_k:
                did, dom, s = an_meta[int(ai)]
                if did in seen_d:
                    continue
                seen_d.add(did)
                snips.append({"doc_id": int(did), "domain": dom, "act": round(float(acts_f[int(ai)]), 2), "snippet": s})
                if len(snips) >= 6:
                    break
            delta_packets_out.append({
                "delta_fid": int(dfid),
                "is_post_gemma3_discovered": bool(int(dfid) in set(disc_ids.tolist())),
                "foldB_modern_mean_r": round(float(mod_fb[:, int(dfid)].mean()), 4),
                "foldB_early_mean_r": round(float(ear_fb[:, int(dfid)].mean()), 4),
                "foldB_per_model": {s: round(float(np.nan_to_num(delta_r_fb[s][int(dfid)], nan=0.0)), 3) for s in delta_r_fb},
                "annot_pool_snips": snips,
            })

        delta_summary = {
            "anchor_model": anchor_sid,
            "full_gemma_r2_on_anchor": round(r2_gemma_on_anc, 4),
            "delta_sae_val_r2": round(delta_val_r2, 4),
            "non_qwen_modern_models": non_qwen_modern,
            "early_base_models": early_base,
            "n_discovered_foldA": int(len(disc_ids)),
            "n_broad_universal_foldA": int(len(broad_ids)),
            "n_confirmed_foldB_ge035": n_confirmed_fb,
            "foldB_discovered_modern_vs_early": b_h5,
            "foldB_all2048_modern_vs_early": b_all_delta,
            "per_model_foldB_median_r": {s: round(float(np.nanmedian(delta_r_fb[s])), 4) for s in delta_r_fb},
        }

    # =====================================================================
    # STAGE 3: Compute All Genealogy Analyses (CG-H1..H4, Phylogeny, Birth Curves, R1 Convergence)
    # =====================================================================
    from scipy import stats as sp_stats
    sids_ordered = [e[0] for e in completed_roster]
    R_mat = np.stack([r_matrix_best[s] for s in sids_ordered], axis=0)   # [M, 8081]
    R_f65 = np.stack([r_matrix_fix65[s] for s in sids_ordered], axis=0)  # [M, 8081]
    R_fA = np.stack([r_matrix_foldA[s] for s in sids_ordered], axis=0)
    R_fB = np.stack([r_matrix_foldB[s] for s in sids_ordered], axis=0)

    # Save full dense numeric matrices cleanly for offline plotting & interactive viewer!
    np.savez_compressed(
        wd / "concept_genealogy_matrices.npz",
        model_ids=np.array(sids_ordered),
        active_ids=active_ids,
        R_best=R_mat.astype(np.float16),
        R_fix65=R_f65.astype(np.float16),
        R_foldA=R_fA.astype(np.float16),
        R_foldB=R_fB.astype(np.float16),
    )

    # CG-H1: Fixed 6B-9B scale (2021-2026, excluding 1.5B GPT-2 XL) historical correlation
    scale_idx = [i for i, e in enumerate(completed_roster) if e[5] >= 5.5]
    yrs_6b = [completed_roster[i][2] for i in scale_idx]
    qu_best_6b = [model_results[sids_ordered[i]]["median_r_q_univ"] for i in scale_idx]
    qu_f65_6b = [model_results[sids_ordered[i]]["median_r_q_univ_fix65"] for i in scale_idx]
    rho_h1, p_h1 = sp_stats.spearmanr(yrs_6b, qu_best_6b)
    rho_h1_f65, p_h1_f65 = sp_stats.spearmanr(yrs_6b, qu_f65_6b)

    # By abstraction tier & by domain trajectories across all models
    abs_cats = sorted(set(labels_doc[str(int(fid))]["abstraction"] for fid in active_ids))
    dom_cats = sorted(set(labels_doc[str(int(fid))]["domain"] for fid in active_ids))
    traj_by_abs = {}
    for cat in abs_cats:
        cm = np.array([labels_doc[str(int(fid))]["abstraction"] == cat for fid in active_ids], dtype=bool)
        traj_by_abs[cat] = {
            s: round(float(np.nanmedian(r_matrix_best[s][cm])), 4) for s in sids_ordered
        }
    traj_by_dom = {}
    for cat in dom_cats:
        cm = np.array([labels_doc[str(int(fid))]["domain"] == cat for fid in active_ids], dtype=bool)
        traj_by_dom[cat] = {
            s: round(float(np.nanmedian(r_matrix_best[s][cm])), 4) for s in sids_ordered
        }

    # Sub-cluster trajectories (54 sub-clusters!)
    sub_map = tax_doc["feature_subclusters"]
    sub_cats = sorted(set(sub_map.get(str(int(fid)), "") for fid in active_ids) - {""})
    traj_by_sub = {}
    for sc in sub_cats:
        cm = np.array([sub_map.get(str(int(fid)), "") == sc for fid in active_ids], dtype=bool)
        if cm.sum() >= 10:
            traj_by_sub[sc] = {s: round(float(np.nanmedian(r_matrix_best[s][cm])), 4) for s in sids_ordered}

    # CG-H3: Exact True-Parent Base -> Post-Trained deltas!
    post_pairs = [
        ("llama2_base_to_chat",   "llama2_7b_base",  "llama2_7b_chat"),
        ("llama31_base_to_it",    "llama31_8b_base", "llama31_8b_it"),
        ("llama31_base_to_r1",    "llama31_8b_base", "r1_distill_llama"),
        ("qwen25_base_to_it",     "qwen25_7b_base",  "qwen25_7b_it"),
        ("qwen25math_to_r1",      "qwen25_math_7b",  "r1_distill_qwen"),
        ("qwen3_base_to_think",   "qwen3_8b_base",   "qwen3_8b"),
        ("olmo3_base_to_it",      "olmo3_7b_base",   "olmo3_7b_it"),
        ("olmo3_base_to_think",   "olmo3_7b_base",   "olmo3_7b_think"),
    ]
    disc_mask = np.array([labels_doc[str(int(fid))]["domain"] == "dialogue_assistant" or labels_doc[str(int(fid))]["abstraction"] == "discourse_pragmatic" for fid in active_ids], dtype=bool)
    syn_mask = np.array([labels_doc[str(int(fid))]["abstraction"] == "syntax_format" for fid in active_ids], dtype=bool)
    ref_mask = np.array([sub_map.get(str(int(fid)), "") == "Assistant refusals of harmful requests" for fid in active_ids], dtype=bool)
    cm_mask = np.array([labels_doc[str(int(fid))]["abstraction"] == "code_math_formal" for fid in active_ids], dtype=bool)

    pair_deltas = {}
    for pname, b_id, p_id in post_pairs:
        if b_id not in r_matrix_best or p_id not in r_matrix_best:
            continue
        dr = r_matrix_best[p_id] - r_matrix_best[b_id]
        # Top 10 features gained and lost
        fin = np.where(np.isfinite(dr))[0]
        top_up = fin[np.argsort(-dr[fin])[:10]]
        top_dn = fin[np.argsort(dr[fin])[:10]]
        pair_deltas[pname] = {
            "base": b_id, "post": p_id,
            "mean_dr_all": round(float(np.nanmean(dr)), 4),
            "mean_dr_dialogue_disc": round(float(np.nanmean(dr[disc_mask])), 4),
            "mean_dr_refusals": round(float(np.nanmean(dr[ref_mask])), 4) if ref_mask.any() else None,
            "mean_dr_code_math": round(float(np.nanmean(dr[cm_mask])), 4),
            "mean_dr_syntax": round(float(np.nanmean(dr[syn_mask])), 4),
            "top_gained": [
                {"fid": int(active_ids[j]), "dr": round(float(dr[j]), 3), "label": labels_doc[str(int(active_ids[j]))]["label"], "sub": sub_map.get(str(int(active_ids[j])), "")}
                for j in top_up
            ],
            "top_lost": [
                {"fid": int(active_ids[j]), "dr": round(float(dr[j]), 3), "label": labels_doc[str(int(active_ids[j]))]["label"], "sub": sub_map.get(str(int(active_ids[j])), "")}
                for j in top_dn
            ],
        }

    # CG-H4: Cross-Family Reasoning Distillation Convergence (TRUE parents: R1-Qwen - Qwen2.5-Math vs R1-Llama - Llama-3.1-Base!)
    h4_res = {}
    if all(k in r_matrix_best for k in ("r1_distill_qwen", "qwen25_math_7b", "r1_distill_llama", "llama31_8b_base")):
        dq = r_matrix_best["r1_distill_qwen"] - r_matrix_best["qwen25_math_7b"]
        dl = r_matrix_best["r1_distill_llama"] - r_matrix_best["llama31_8b_base"]
        fin = np.isfinite(dq) & np.isfinite(dl)
        rho_h4, p_h4 = sp_stats.spearmanr(dq[fin], dl[fin])
        # Also cross-fold (Fold A Qwen shift vs Fold B Llama shift!) for strict zero-shared-doc verification!
        dq_A = r_matrix_foldA["r1_distill_qwen"] - r_matrix_foldA["qwen25_math_7b"]
        dl_B = r_matrix_foldB["r1_distill_llama"] - r_matrix_foldB["llama31_8b_base"]
        fin_ab = np.isfinite(dq_A) & np.isfinite(dl_B)
        rho_h4_cf, p_h4_cf = sp_stats.spearmanr(dq_A[fin_ab], dl_B[fin_ab])
        # Top jointly amplified concepts across BOTH R1-Qwen and R1-Llama!
        joint_up = np.where(fin & (dq > 0) & (dl > 0))[0]
        top_joint = joint_up[np.argsort(-(dq[joint_up] + dl[joint_up]))[:20]]
        h4_res = {
            "spearman_full": round(float(rho_h4), 4), "p_full": float(f"{p_h4:.3e}"), "n_finite": int(fin.sum()),
            "spearman_crossfold_AB": round(float(rho_h4_cf), 4), "p_crossfold_AB": float(f"{p_h4_cf:.3e}"),
            "top_jointly_amplified": [
                {"fid": int(active_ids[j]), "dr_qwen": round(float(dq[j]), 3), "dr_llama": round(float(dl[j]), 3),
                 "label": labels_doc[str(int(active_ids[j]))]["label"], "abs": labels_doc[str(int(active_ids[j]))]["abstraction"],
                 "sub": sub_map.get(str(int(active_ids[j])), "")}
                for j in top_joint
            ],
        }

    # Phylogenetic Similarity Matrix (Spearman rho across all 8,081 & across Mono>=4 features!)
    m4_mask = np.array([labels_doc[str(int(fid))]["monosemanticity"] >= 4 for fid in active_ids], dtype=bool)
    M = len(sids_ordered)
    phylo_all = np.eye(M, dtype=float)
    phylo_m4 = np.eye(M, dtype=float)
    for i in range(M):
        for j in range(i + 1, M):
            a, b = R_mat[i], R_mat[j]
            f1 = np.isfinite(a) & np.isfinite(b)
            r1 = float(sp_stats.spearmanr(a[f1], b[f1])[0]) if f1.sum() > 50 else 0.0
            f2 = f1 & m4_mask
            r2 = float(sp_stats.spearmanr(a[f2], b[f2])[0]) if f2.sum() > 50 else 0.0
            phylo_all[i, j] = phylo_all[j, i] = round(r1, 4)
            phylo_m4[i, j] = phylo_m4[j, i] = round(r2, 4)

    summary = {
        "n_models_completed": len(completed_roster),
        "models_ordered": sids_ordered,
        "skipped_models": skipped_models,
        "anchor_audit": anchor_audit,
        "models": model_results,
        "CG_H1_historical_convergence": {
            "n_models_6b_plus": len(scale_idx),
            "spearman_year_vs_quniv_best": round(float(rho_h1), 4),
            "p_best": float(f"{p_h1:.3e}"),
            "spearman_year_vs_quniv_fix65": round(float(rho_h1_f65), 4),
            "p_fix65": float(f"{p_h1_f65:.3e}"),
        },
        "trajectories_by_abstraction": traj_by_abs,
        "trajectories_by_domain": traj_by_dom,
        "trajectories_by_subcluster": traj_by_sub,
        "CG_H3_post_training_deltas": pair_deltas,
        "CG_H4_r1_distill_convergence": h4_res,
        "CG_H5_horizon_delta2k": delta_summary,
        "phylogeny_spearman_all": phylo_all.tolist(),
        "phylogeny_spearman_mono4": phylo_m4.tolist(),
        "elapsed_total_s": round(time.time() - t_global, 1),
    }

    (wd / "concept_genealogy_summary.json").write_text(json.dumps(summary, indent=2))
    (wd / "delta2k_annot_packets.json").write_text(json.dumps(delta_packets_out, indent=2, ensure_ascii=False))
    print(f"\n=== TELESCOPING CONCEPT GENEALOGY COMPLETE ({time.time()-t_global:.1f}s) ===", flush=True)
    print(f"Models completed: {len(completed_roster)}/{len(ROSTER)} (skipped={len(skipped_models)})", flush=True)
    print(f"CG-H1 (6B-9B era convergence): best rho={rho_h1:.4f} (p={p_h1:.3e}) | fix65 rho={rho_h1_f65:.4f} (p={p_h1_f65:.3e})", flush=True)
    if h4_res:
        print(f"CG-H4 (R1-Distill Qwen vs Llama true-parent shift): full rho={h4_res['spearman_full']:.4f} | cross-fold rho={h4_res['spearman_crossfold_AB']:.4f} (p={h4_res['p_crossfold_AB']})", flush=True)
    if delta_summary:
        print(f"CG-H5 (Post-Gemma-3 Delta_2k): discovered={delta_summary['n_discovered_foldA']} | confirmed_foldB={delta_summary['n_confirmed_foldB_ge035']} | Fold-B lift={delta_summary['foldB_discovered_modern_vs_early']}", flush=True)


if __name__ == "__main__":
    main()
