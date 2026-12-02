#!/usr/bin/env python3
"""SparseNeuralese v0.3 — Targeted Fix for Reader Collapse, 16-Way Hard-Negative Retrieval,
8-vs-24 Slot Capacity, Clean 2x2 Universal Mask Transfer, and Concept Surgery.

Implements PREREG_SPARSE_NEURALESE_V03.md:
  1. 4 clean single-format domains (news, wiki, code, science [sciq only]):
     6,000 train / 200 dev / 300 test with stride-1 exact 6-gram deduplication (<0.25)
     against upstream PlatonicScope corpus_manifest.json and within dataset.
  2. Uniform, template-free, source-grounded target summaries generated once by frozen
     Qwen2.5-7B-Instruct reading full plaintext passages.
  3. RMS-normalized SparseReaderAdapter + pure-PyTorch LoRA (r=16, q/k/v/o) trained
     STRICTLY on Gemma-3-4B packets, checkpoint-selected by free-running dev content-word F1.
  4. Reader-health canary: A2_Keywords8_LoRA (same Qwen LoRA on exact 8 English tokens).
  5. Exact 16-way same-domain length-matched hard-negative summary retrieval across all arms.
  6. 8-slot vs 24-slot capacity comparison under identical reader architecture.
  7. Clean 2x2 Sender x Mask H3 comparison (625 vs 625 matched cohort) on retrieval & generation.
  8. Non-circular SN3-H5 concept surgery (n=80) on zero-shot Llama 8-slot packets.

Run `--unit-test` on CPU before GPU execution.
"""
import argparse
import collections
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_sparse_neuralese import (
    CONCEPT_PROBES,
    GEMMA_LAYER,
    GEMMA_REPO,
    LLAMA_LAYER,
    LLAMA_REPO,
    LOG_CAP,
    QWEN_REPO,
    SAE_REPO,
    SAE_SUBDIR,
    STOPWORDS,
    JumpReLUSAE,
    align_pair_docs,
    apply_linear_map,
    assign_tokens_to_spans,
    build_matched_random_ablation,
    calibrate_thresholds,
    clean_sentences,
    compute_auroc,
    corrupt_packets_train,
    extract_8_text_token_ids,
    extract_anchors_for_model,
    extract_probe_doc_max,
    fit_chunk_max_scales,
    fit_ridge_select,
    fit_tfidf_idf,
    get_layers,
    make_domain_length_derangement,
    max_pool_spans,
    norm_prefix,
    normalize_and_sparsify_packet,
    packet_correspondence_metrics,
    paired_bootstrap,
    quick_verify_r_within,
    word_shingles,
)

DOMAINS_V03 = ["news", "wiki", "code", "science"]
SPLIT_PER_DOMAIN_V03 = {"train": 1500, "dev": 50, "test": 75}


# ===================================================================== Stride-1 Exact Deduplicator
class ExactDeduplicator:
    """Stride-1 exact-prefix + 6-gram Jaccard (< threshold) deduplicator (fixes v0.2 stride-2 miss)."""
    def __init__(self, jaccard_thresh=0.25):
        self.thresh = jaccard_thresh
        self.prefixes = set()
        self.shingle_sets = []
        self.inv_index = collections.defaultdict(list)

    def _is_dup(self, pfx, sh):
        if pfx in self.prefixes or not sh:
            return True
        counts = collections.Counter()
        for g in sh:
            for doc_i in self.inv_index.get(g, ()):
                counts[doc_i] += 1
        n_sh = len(sh)
        for doc_i, inter in counts.items():
            union = n_sh + len(self.shingle_sets[doc_i]) - inter
            if union > 0 and (inter / union) >= self.thresh:
                return True
        return False

    def add_if_unique(self, text):
        pfx = norm_prefix(text)
        sh = word_shingles(text)
        if self._is_dup(pfx, sh):
            return False
        idx = len(self.shingle_sets)
        self.prefixes.add(pfx)
        self.shingle_sets.append(sh)
        for g in sh:
            self.inv_index[g].append(idx)
        return True

    def add_blocked(self, text):
        pfx = norm_prefix(text)
        sh = word_shingles(text)
        idx = len(self.shingle_sets)
        self.prefixes.add(pfx)
        self.shingle_sets.append(sh)
        for g in sh:
            self.inv_index[g].append(idx)


def content_word_f1(pred, ref):
    """Non-stopword lexical F1 for free-running checkpoint selection."""
    pw = {w for w in re.findall(r"[a-z0-9]{3,}", (pred or "").lower()) if w not in STOPWORDS}
    rw = {w for w in re.findall(r"[a-z0-9]{3,}", (ref or "").lower()) if w not in STOPWORDS}
    if not pw or not rw:
        return 0.0
    inter = len(pw & rw)
    if inter == 0:
        return 0.0
    p = inter / len(pw)
    r = inter / len(rw)
    return 2.0 * p * r / (p + r)


# ===================================================================== RMS-Normalized Adapter & Pure-PyTorch LoRA
class RMSNormSparseReaderAdapter(nn.Module):
    """RMS-clamped Layer-0 Reader Adapter: guarantees output RMS stays near Qwen's native embed_rms."""
    def __init__(self, d_in, d_model=3584, hidden=1536, num_slots=8, embed_rms=0.01364):
        super().__init__()
        self.embed_rms = float(embed_rms)
        self.fc1 = nn.Linear(d_in, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.pos_emb = nn.Parameter(torch.randn(num_slots, d_model) * 0.02)
        self.rms_gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, z):
        h = self.ln(F.gelu(self.fc1(z)))
        e = self.fc2(h) + self.pos_emb[None, :, :]
        rms = e.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        gain = self.rms_gain.clamp(0.5, 2.5)
        return (e / rms) * (self.embed_rms * gain)


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA wrapper (zero PEFT/torchao dependency, exact zero-init B, clean reset!)."""
    def __init__(self, base_linear, r=16, alpha=32.0, dropout=0.05):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout)
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base_linear.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, r), dtype=torch.float32, device=dev))
        self.enabled = True
        self.reset_lora()

    def reset_lora(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        x_f = self.drop(x.float())
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_qwen_lora(qwen, r=16, alpha=32.0, dropout=0.05, target_names=("q_proj", "k_proj", "v_proj", "o_proj")):
    lora_modules = []
    for layer in get_layers(qwen):
        attn = layer.self_attn
        for name in target_names:
            if hasattr(attn, name):
                orig = getattr(attn, name)
                if isinstance(orig, nn.Linear):
                    wrapped = LoRALinear(orig, r=r, alpha=alpha, dropout=dropout)
                    setattr(attn, name, wrapped)
                    lora_modules.append(wrapped)
    return lora_modules


def set_lora_enabled(lora_modules, enabled: bool):
    for m in lora_modules:
        m.enabled = enabled


def reset_lora_modules(lora_modules, seed=42):
    torch.manual_seed(seed)
    for m in lora_modules:
        m.reset_lora()
        m.enabled = True


def get_lora_state_cpu(lora_modules):
    return [(m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for m in lora_modules]


def load_lora_state_cpu(lora_modules, state):
    for m, (a, b) in zip(lora_modules, state):
        m.lora_A.data.copy_(a.to(m.lora_A.device))
        m.lora_B.data.copy_(b.to(m.lora_B.device))


# ===================================================================== Multi-Span GPU Extractor (8 & 24 in 1 pass!)
@torch.no_grad()
def extract_multi_span_chunk_max(
    model, tok, layer_idx, texts, sae, feat_ids_np, thresholds_np,
    slot_counts=(8, 24), ridge_mp=None, max_tokens=384, bs=24,
):
    """Extract chunk-max activations for multiple slot counts in a SINGLE forward pass per text!"""
    layers = get_layers(model)
    buf = {}
    def hook_fn(_m, _inp, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
    handle = layers[layer_idx].register_forward_hook(hook_fn)
    dev = next(model.parameters()).device

    feat_ids_t = torch.tensor(feat_ids_np, dtype=torch.long, device=sae.device)
    th_t = torch.tensor(thresholds_np, dtype=torch.float32, device=sae.device)
    if ridge_mp is not None:
        mu_B = torch.tensor(ridge_mp["mu_B"], dtype=torch.float32, device=sae.device)
        mu_A = torch.tensor(ridge_mp["mu_A"], dtype=torch.float32, device=sae.device)
        W_r = torch.tensor(ridge_mp["W"], dtype=torch.float32, device=sae.device)
    else:
        mu_B = mu_A = W_r = None

    N = len(texts)
    d_m = len(feat_ids_np)
    outs = {K: np.zeros((N, K, d_m), dtype=np.float16) for K in slot_counts}

    for i in range(0, N, bs):
        bt = texts[i:i + bs]
        enc = tok(
            bt, return_offsets_mapping=True, padding=True, truncation=True,
            max_length=max_tokens, add_special_tokens=True, return_tensors="pt",
        )
        inp = enc["input_ids"].to(dev)
        mask = enc["attention_mask"].to(dev)
        offsets_batch = enc["offset_mapping"]
        _ = model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
        H = buf["h"]
        for bi, txt in enumerate(bt):
            vlen = int(mask[bi].sum().item())
            h_doc = H[bi, :vlen].to(sae.device, dtype=torch.float32)
            if ridge_mp is not None:
                h_doc = mu_A[None, :] + (h_doc - mu_B[None, :]) @ W_r
            acts = sae.encode_masked_gpu(h_doc, feat_ids_t, th_t).cpu().numpy()
            offs = offsets_batch[bi][:vlen].tolist()
            for K in slot_counts:
                sids = assign_tokens_to_spans(offs, len(txt), num_slots=K, min_tok_idx=8)
                outs[K][i + bi] = max_pool_spans(acts, sids, num_slots=K).astype(np.float16)

    handle.remove()
    return outs


def build_packets_fp16(cm_fp16, idx_sub, scales_sub, top_m=64, cap=LOG_CAP):
    N, K, _ = cm_fp16.shape
    P = np.zeros((N, K, len(idx_sub)), dtype=np.float16)
    for i in range(N):
        P[i] = normalize_and_sparsify_packet(
            cm_fp16[i][:, idx_sub].astype(np.float32), scales_sub, top_m=top_m, cap=cap,
        ).astype(np.float16)
    return P


# ===================================================================== Dataset Builder (4 Single-Format Domains)
def build_v03_passages(upstream_manifest_path, out_path, seed=42):
    if os.path.exists(out_path):
        print(f"[data] Loading cached v0.3 passages from {out_path}", flush=True)
        return json.load(open(out_path))

    from datasets import load_dataset
    rng = random.Random(seed)
    dedup = ExactDeduplicator(jaccard_thresh=0.25)

    up = json.load(open(upstream_manifest_path))
    for d in up["docs"]:
        dedup.add_blocked(d["text"])
    print(f"[data] Blocked {len(up['docs'])} upstream PlatonicScope docs (stride-1 exact dedup).", flush=True)

    need = sum(SPLIT_PER_DOMAIN_V03.values())  # 1,625 per domain

    def take_stream(it, parser_fn, target_n, domain_name):
        rows = []
        scanned = 0
        for r in it:
            scanned += 1
            passage = parser_fn(r)
            if not passage:
                continue
            pw = passage.split()
            if len(pw) < 55:
                continue
            if len(pw) > 260:
                passage = " ".join(pw[:260])
            if not dedup.add_if_unique(passage):
                continue
            rows.append({"domain": domain_name, "passage": passage})
            if len(rows) >= target_n:
                break
        print(f"[data] {domain_name}: collected {len(rows)}/{target_n} (scanned {scanned})", flush=True)
        assert len(rows) >= target_n, f"Shortfall in {domain_name}: {len(rows)} < {target_n}"
        return rows

    def parse_news(r):
        art = re.sub(r"^\([^)]{1,30}\)\s*--\s*", "", (r.get("article") or "").strip())
        return re.sub(r"\s+", " ", art)

    def parse_wiki(r):
        txt = (r.get("text") or "").strip()
        paras = [p.strip() for p in re.split(r"\n+", txt) if len(p.strip()) > 60]
        if len(paras) < 3:
            return None
        return re.sub(r"\s+", " ", " ".join(paras[1:6]))

    def parse_code(r):
        code = (r.get("output") or "").strip()
        if len(code) < 180:
            return None
        code = re.sub(r"^```[a-zA-Z]*\n?", "", code)
        return re.sub(r"\n?```$", "", code).strip()

    def parse_science(r):
        sup = re.sub(r"\s+", " ", (r.get("support") or "").strip())
        return sup if len(sup.split()) >= 55 else None

    news_rows = take_stream(load_dataset("abisee/cnn_dailymail", "3.0.0", split="train", streaming=True), parse_news, need, "news")
    wiki_rows = take_stream(load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True), parse_wiki, need, "wiki")
    code_rows = take_stream(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True), parse_code, need, "code")
    sci_rows = take_stream(load_dataset("allenai/sciq", split="train", streaming=True), parse_science, need, "science")

    splits = {"train": [], "dev": [], "test": []}
    for dom_rows in (news_rows, wiki_rows, code_rows, sci_rows):
        rng.shuffle(dom_rows)
        ptr = 0
        for sp in ("train", "dev", "test"):
            cnt = SPLIT_PER_DOMAIN_V03[sp]
            splits[sp].extend(dom_rows[ptr:ptr + cnt])
            ptr += cnt

    for sp in splits:
        rng.shuffle(splits[sp])
        for idx, it in enumerate(splits[sp]):
            it["id"] = f"{sp}_{idx:04d}"

    data = {"seed": seed, "splits": splits}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(data, open(out_path, "w"), ensure_ascii=False)
    print(f"[data] Saved v0.3 raw passages { {k: len(v) for k, v in splits.items()} } -> {out_path}", flush=True)
    return data


@torch.no_grad()
def generate_uniform_qwen_summaries(qwen, qwen_tok, dataset, out_path, bs=128):
    """Generate uniform, template-free, source-grounded 1-2 sentence summaries via frozen Qwen."""
    if os.path.exists(out_path):
        print(f"[data] Loading cached Qwen self-summaries from {out_path}", flush=True)
        return json.load(open(out_path))

    qwen_tok.padding_side = "left"
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    eos_id = qwen_tok.encode("<|im_end|>", add_special_tokens=False)[0]
    dev = next(qwen.parameters()).device

    all_items = []
    for sp in ("train", "dev", "test"):
        for it in dataset["splits"][sp]:
            all_items.append(it)

    prompts = []
    for it in all_items:
        p = (
            "<|im_start|>system\nYou are a concise, factual summarizer.<|im_end|>\n"
            "<|im_start|>user\nWrite one concise, factual 1-2 sentence summary (20-40 words) capturing the main topic and key specifics of this passage. "
            "Start directly with the subject; do not start with 'This passage' or 'NEW:'.\n\n"
            f"{it['passage'][:1400]}<|im_end|>\n<|im_start|>assistant\n"
        )
        prompts.append(p)

    t0 = time.time()
    summaries = []
    for i in range(0, len(prompts), bs):
        bp = prompts[i:i + bs]
        enc = qwen_tok(bp, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(dev)
        inp_len = enc["input_ids"].shape[1]
        out = qwen.generate(
            **enc,
            max_new_tokens=56,
            do_sample=False,
            eos_token_id=[eos_id, qwen_tok.eos_token_id],
            pad_token_id=qwen_tok.pad_token_id,
        )
        for row in out:
            txt = qwen_tok.decode(row[inp_len:].tolist(), skip_special_tokens=True).strip()
            txt = clean_sentences(txt, max_sents=2, max_words=48)
            summaries.append(txt)
        if (i // bs) % 10 == 0 or (i + bs) >= len(prompts):
            print(f"[self-summ] {min(len(prompts), i + bs)}/{len(prompts)} ({time.time()-t0:.1f}s) | ex: {summaries[-1][:85]!r}", flush=True)

    for it, s in zip(all_items, summaries):
        it["summary"] = s

    json.dump(dataset, open(out_path, "w"), ensure_ascii=False)
    print(f"[self-summ] Saved uniform self-summaries -> {out_path}", flush=True)
    return dataset


# ===================================================================== Qwen Prompt, Training & Retrieval
def build_qwen_prompt_parts_v03(qwen_tok):
    prefix_str = (
        "<|im_start|>system\nYou are a concise, factual summarizer.<|im_end|>\n"
        "<|im_start|>user\nHidden passage representation:\n<|neuralese|>"
    )
    suffix_str = (
        "</|neuralese|>\nWrite a concise, factual 1-2 sentence summary starting directly with the main subject.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    prefix_ids = qwen_tok.encode(prefix_str, add_special_tokens=False)
    suffix_ids = qwen_tok.encode(suffix_str, add_special_tokens=False)
    eos_id = qwen_tok.encode("<|im_end|>", add_special_tokens=False)[0]
    return prefix_ids, suffix_ids, eos_id


def tokenize_targets(items, qwen_tok, eos_id, max_target_len=72):
    targs = []
    for it in items:
        ids = qwen_tok.encode(it["summary"].strip(), add_special_tokens=False)[:max_target_len - 1]
        ids.append(eos_id)
        targs.append(ids)
    return targs


def make_batch_embeds_and_labels(qwen_embed, prefix_emb, suffix_emb, slot_embeds, target_id_list, pad_id, dev):
    B = len(target_id_list)
    Lp, Ls = prefix_emb.shape[0], suffix_emb.shape[0]
    K = 0 if slot_embeds is None else slot_embeds.shape[1]
    ctx_len = Lp + K + Ls
    max_t = max(len(t) for t in target_id_list)
    total_len = ctx_len + max_t
    d_model = prefix_emb.shape[1]
    dtype = prefix_emb.dtype

    embeds = torch.zeros((B, total_len, d_model), dtype=dtype, device=dev)
    attn = torch.zeros((B, total_len), dtype=torch.long, device=dev)
    labels = torch.full((B, total_len), -100, dtype=torch.long, device=dev)

    embeds[:, :Lp, :] = prefix_emb[None, :, :]
    if slot_embeds is not None:
        embeds[:, Lp:Lp + K, :] = slot_embeds.to(dtype)
    embeds[:, Lp + K:ctx_len, :] = suffix_emb[None, :, :]
    attn[:, :ctx_len] = 1

    pad_emb = qwen_embed(torch.tensor([pad_id], device=dev))[0].to(dtype)
    for bi, tids in enumerate(target_id_list):
        t_len = len(tids)
        t_tensor = torch.tensor(tids, dtype=torch.long, device=dev)
        embeds[bi, ctx_len:ctx_len + t_len, :] = qwen_embed(t_tensor).to(dtype)
        attn[bi, ctx_len:ctx_len + t_len] = 1
        labels[bi, ctx_len:ctx_len + t_len] = t_tensor
        if t_len < max_t:
            embeds[bi, ctx_len + t_len:, :] = pad_emb
    return embeds, attn, labels


@torch.no_grad()
def evaluate_nll_per_item(qwen, qwen_embed, prefix_emb, suffix_emb, target_id_list, pad_id, slot_fn, n_items, bs=32):
    dev = prefix_emb.device
    nlls = np.zeros(n_items, dtype=np.float64)
    for i in range(0, n_items, bs):
        j = min(n_items, i + bs)
        slots = slot_fn(i, j)
        embeds, attn, labels = make_batch_embeds_and_labels(
            qwen_embed, prefix_emb, suffix_emb, slots, target_id_list[i:j], pad_id, dev,
        )
        out = qwen(inputs_embeds=embeds, attention_mask=attn, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1),
            ignore_index=-100, reduction="none",
        ).reshape(shift_labels.shape)
        valid = (shift_labels != -100).float()
        doc_nll = (loss_tok * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        nlls[i:j] = doc_nll.cpu().numpy()
    return nlls


@torch.no_grad()
def generate_summaries(qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, slot_fn, n_items, bs=64, max_new_tokens=60):
    dev = prefix_emb.device
    dtype = prefix_emb.dtype
    gens = []
    for i in range(0, n_items, bs):
        j = min(n_items, i + bs)
        b = j - i
        slots = slot_fn(i, j)
        if slots is None:
            prompt_emb = torch.cat([prefix_emb[None, :, :].expand(b, -1, -1), suffix_emb[None, :, :].expand(b, -1, -1)], dim=1)
        else:
            prompt_emb = torch.cat([prefix_emb[None, :, :].expand(b, -1, -1), slots.to(dtype), suffix_emb[None, :, :].expand(b, -1, -1)], dim=1)
        attn = torch.ones((b, prompt_emb.shape[1]), dtype=torch.long, device=dev)
        out_ids = qwen.generate(
            inputs_embeds=prompt_emb,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=[eos_id, qwen_tok.eos_token_id],
            pad_token_id=qwen_tok.eos_token_id,
        )
        for row in out_ids:
            gens.append(qwen_tok.decode(row.tolist(), skip_special_tokens=True).strip())
    return gens


def build_hard_neg_candidates(items, n_neg=15):
    """For each item i, return [i] + n_neg same-domain nearest-length distractor indices."""
    by_dom = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_dom[it["domain"]].append((len(it["passage"]), i))
    cands = [None] * len(items)
    for dom, pairs in by_dom.items():
        pairs.sort()
        idxs = [i for _, i in pairs]
        m = len(idxs)
        assert m > n_neg, f"Need > {n_neg} items in {dom}"
        for pos, orig_i in enumerate(idxs):
            # Nearest neighbors in sorted length list (excluding self)
            others = sorted([j for j in range(m) if j != pos], key=lambda j: (abs(j - pos), j))[:n_neg]
            cands[orig_i] = [orig_i] + [idxs[j] for j in others]
    return cands


@torch.no_grad()
def evaluate_16way_retrieval(
    qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id,
    slot_fn_single_batch, cand_matrix, bs=64,
):
    """Exact 16-way same-domain hard-negative summary retrieval.
    cand_matrix[i] = [true_idx, neg1, ..., neg15]."""
    dev = prefix_emb.device
    N = len(cand_matrix)
    C = len(cand_matrix[0])
    # Flatten (N * C) pairs: (item_i, cand_target_idx)
    item_ids = []
    targ_list = []
    for i in range(N):
        for c_idx in cand_matrix[i]:
            item_ids.append(i)
            targ_list.append(test_targs[c_idx])

    scores = np.zeros(len(item_ids), dtype=np.float64)
    for s in range(0, len(item_ids), bs):
        e = min(len(item_ids), s + bs)
        batch_i = item_ids[s:e]
        slots = slot_fn_single_batch(batch_i)
        embeds, attn, labels = make_batch_embeds_and_labels(
            qwen_embed, prefix_emb, suffix_emb, slots, targ_list[s:e], pad_id, dev,
        )
        out = qwen(inputs_embeds=embeds, attention_mask=attn, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1),
            ignore_index=-100, reduction="none",
        ).reshape(shift_labels.shape)
        valid = (shift_labels != -100).float()
        scores[s:e] = ((loss_tok * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)).cpu().numpy()

    scores = scores.reshape(N, C)  # col 0 is true summary!
    true_nll = scores[:, 0]
    neg_nlls = scores[:, 1:]
    # Rank of col 0 (1 = best / lowest NLL)
    ranks = 1 + np.sum(neg_nlls <= true_nll[:, None], axis=1)
    top1 = (ranks == 1).astype(np.float64)
    top3 = (ranks <= 3).astype(np.float64)
    mrr = 1.0 / ranks.astype(np.float64)
    margin_mean = neg_nlls.mean(axis=1) - true_nll
    margin_hardest = neg_nlls.min(axis=1) - true_nll
    return {
        "top1_mean": float(top1.mean()),
        "top3_mean": float(top3.mean()),
        "mrr_mean": float(mrr.mean()),
        "margin_vs_mean_neg": float(margin_mean.mean()),
        "margin_vs_hardest_neg": float(margin_hardest.mean()),
        "per_item_top1": top1.tolist(),
        "per_item_mrr": mrr.tolist(),
        "per_item_true_nll": [round(float(x), 5) for x in true_nll],
        "per_item_margin": [round(float(x), 5) for x in margin_mean],
        "scores_16": [[round(float(v), 4) for v in row] for row in scores],
    }


def train_reader_with_lora(
    adapter, lora_modules, qwen, qwen_tok, qwen_embed, prefix_emb, suffix_emb, eos_id,
    train_inputs, train_targets, dev_inputs, dev_items, dev_targets, pad_id,
    is_sparse=True, epochs=3, bs=24, lr_adapter=3e-4, lr_lora=1e-4, seed=42, tag="reader",
):
    """Train RMS-clamped SparseReaderAdapter (if is_sparse) + Qwen LoRA, selecting best epoch by free-running dev F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = prefix_emb.device

    reset_lora_modules(lora_modules, seed=seed)
    param_groups = [{"params": [p for m in lora_modules for p in (m.lora_A, m.lora_B)], "lr": lr_lora, "weight_decay": 0.01}]
    if adapter is not None:
        adapter = adapter.to(dev)
        param_groups.append({"params": list(adapter.parameters()), "lr": lr_adapter, "weight_decay": 0.01})

    opt = torch.optim.AdamW(param_groups)
    n_tr = len(train_targets)
    steps_per_ep = math.ceil(n_tr / bs)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.06 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def dev_slot_fn(i, j):
        if is_sparse:
            z = torch.as_tensor(dev_inputs[i:j], dtype=torch.float32, device=dev)
            return adapter(z)
        else:
            tids = torch.as_tensor(dev_inputs[i:j], dtype=torch.long, device=dev)
            return qwen_embed(tids)

    def eval_dev():
        if adapter is not None:
            adapter.eval()
        for m in lora_modules:
            m.eval()
        dev_nll = float(evaluate_nll_per_item(
            qwen, qwen_embed, prefix_emb, suffix_emb, dev_targets, pad_id, dev_slot_fn, len(dev_targets), bs=32,
        ).mean())
        gens = generate_summaries(
            qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, dev_slot_fn, len(dev_targets), bs=64, max_new_tokens=56,
        )
        f1 = float(np.mean([content_word_f1(g, it["summary"]) for g, it in zip(gens, dev_items)]))
        return dev_nll, f1, gens[0]

    best_f1 = -1.0
    best_ad_state = None
    best_lora_state = None
    ep0_nll, ep0_f1, ep0_ex = eval_dev()
    print(f"[train:{tag}] ep0 dev_nll={ep0_nll:.4f} dev_F1={ep0_f1:.4f} | ex0: {ep0_ex[:80]!r}", flush=True)
    # Keep ep0 as fallback for Keywords8_LoRA if training ever degraded free-running F1!
    if not is_sparse:
        best_f1 = ep0_f1
        best_lora_state = get_lora_state_cpu(lora_modules)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        if adapter is not None:
            adapter.train()
        for m in lora_modules:
            m.train()
        order = np.random.permutation(n_tr)
        tr_loss_sum = 0.0
        nb = 0
        for s in range(0, n_tr, bs):
            idx = order[s:s + bs]
            if is_sparse:
                z = torch.as_tensor(train_inputs[idx], dtype=torch.float32, device=dev)
                z = corrupt_packets_train(z, feat_drop=0.15, noise_std=0.15)
                slots = adapter(z)
            else:
                tids = torch.as_tensor(train_inputs[idx], dtype=torch.long, device=dev)
                slots = qwen_embed(tids)
            targs = [train_targets[k] for k in idx]
            embeds, attn, labels = make_batch_embeds_and_labels(
                qwen_embed, prefix_emb, suffix_emb, slots, targs, pad_id, dev,
            )
            out = qwen(inputs_embeds=embeds, attention_mask=attn, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            all_p = [p for g in param_groups for p in g["params"]]
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())
            nb += 1

        dev_nll, dev_f1, ex0 = eval_dev()
        mark = ""
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_lora_state = get_lora_state_cpu(lora_modules)
            if adapter is not None:
                best_ad_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            mark = " *best_F1*"
        print(
            f"[train:{tag}] ep{ep}/{epochs} tr_nll={tr_loss_sum/max(1,nb):.4f} dev_nll={dev_nll:.4f} "
            f"dev_F1={dev_f1:.4f}{mark} ({time.time()-t0:.1f}s) | ex0: {ex0[:75]!r}",
            flush=True,
        )

    load_lora_state_cpu(lora_modules, best_lora_state)
    for m in lora_modules:
        m.eval()
    if adapter is not None and best_ad_state is not None:
        adapter.load_state_dict({k: v.to(dev) for k, v in best_ad_state.items()})
        adapter.eval()
    return adapter, best_lora_state, best_f1


# ===================================================================== CPU Unit Tests
def run_unit_tests():
    print("Running SparseNeuralese v0.3 CPU unit tests...", flush=True)
    # 1. Stride-1 ExactDeduplicator catches 0.26 Jaccard
    ed = ExactDeduplicator(jaccard_thresh=0.25)
    a = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi"
    b = "alpha beta gamma delta epsilon zeta eta theta one two three four five six seven eight"
    assert ed.add_if_unique(a) is True
    # Check Jaccard of a & b: 11 shingles each, 3 shared -> 3 / 19 = 0.158 (<0.25)
    c = "alpha beta gamma delta epsilon zeta eta theta iota kappa one two three four five six"
    # 11 shingles each, 5 shared -> 5 / 17 = 0.294 (>=0.25)
    assert ed.add_if_unique(c) is False, "ExactDeduplicator must catch >=0.25 Jaccard!"
    assert ed.add_if_unique(b) is True

    # 2. RMSNormSparseReaderAdapter clamps RMS strictly to [0.5, 2.5] * embed_rms
    ad = RMSNormSparseReaderAdapter(d_in=4298, d_model=128, hidden=64, num_slots=8, embed_rms=0.01364)
    z = torch.randn(4, 8, 4298) * 100.0
    out = ad(z)
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.full_like(rms, 0.01364), atol=1e-4), f"RMS mismatch: {rms}"
    ad.rms_gain.data.fill_(99.0)
    out2 = ad(z)
    rms2 = out2.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms2, torch.full_like(rms2, 0.01364 * 2.5), atol=1e-4), "RMS gain clamp failed!"

    # 3. Pure-PyTorch LoRALinear exact identity at init + clean toggle + clean reset
    base = nn.Linear(64, 32)
    x = torch.randn(2, 5, 64)
    y0 = base(x)
    ll = LoRALinear(base, r=8, alpha=16.0)
    assert torch.allclose(ll(x), y0, atol=1e-6), "LoRA must be exact identity at init!"
    ll.lora_B.data.fill_(0.5)
    assert not torch.allclose(ll(x), y0, atol=1e-4)
    ll.enabled = False
    assert torch.allclose(ll(x), y0, atol=1e-6), "Disabling LoRA must restore exact base linear!"
    ll.reset_lora()
    ll.enabled = True
    assert torch.allclose(ll(x), y0, atol=1e-6), "Resetting LoRA must restore exact identity!"

    # 4. 16-way hard-negative candidate builder (strictly same-domain, no self in negs)
    fake = [{"domain": DOMAINS_V03[i % 4], "passage": "w " * (60 + i)} for i in range(120)]
    cm = build_hard_neg_candidates(fake, n_neg=15)
    for i, row in enumerate(cm):
        assert len(row) == 16 and row[0] == i and len(set(row)) == 16
        assert all(fake[j]["domain"] == fake[i]["domain"] for j in row)

    # 5. Content-word F1
    assert content_word_f1("Apple II home computer 1977", "The Apple II is an 8-bit home computer.") > 0.5
    assert content_word_f1("The elephant walked slowly", "Python binary search tree implementation") == 0.0
    print("ALL 5 v0.3 CPU UNIT TESTS PASSED!", flush=True)


# ===================================================================== Main GPU Pipeline
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--work-dir", default="/content/sn_v03")
    ap.add_argument("--masks-json", default="/content/sn/feature_masks.json")
    ap.add_argument("--upstream-manifest", default="/content/sn/corpus_manifest.json")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    t_global = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    work = Path(args.work_dir)
    res_dir = work / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    masks = json.load(open(args.masks_json))
    q_univ_ids = np.array(masks["q_universal_ids"], dtype=np.int64)
    h3_univ_ids = np.array(masks["h3_univ_matched_ids"], dtype=np.int64)
    h3_nonuniv_ids = np.array(masks["h3_nonuniv_matched_ids"], dtype=np.int64)
    union_ids = np.array(sorted(set(q_univ_ids.tolist()) | set(h3_univ_ids.tolist()) | set(h3_nonuniv_ids.tolist())), dtype=np.int64)
    id_to_union = {int(fid): idx for idx, fid in enumerate(union_ids)}
    idx_q_univ = np.array([id_to_union[int(fid)] for fid in q_univ_ids], dtype=np.int64)
    idx_h3_univ = np.array([id_to_union[int(fid)] for fid in h3_univ_ids], dtype=np.int64)
    idx_h3_nonuniv = np.array([id_to_union[int(fid)] for fid in h3_nonuniv_ids], dtype=np.int64)

    from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration

    # ===================================================================== STAGE 0: DATASET + QWEN SELF-SUMMARIES
    raw_ds = build_v03_passages(args.upstream_manifest, str(work / "v03_passages_raw.json"), seed=args.seed)
    summ_path = str(work / "v03_dataset_selfsumm.json")
    if not os.path.exists(summ_path):
        print(f"\n[stage0] Loading frozen {QWEN_REPO} to generate 6,500 uniform self-summaries...", flush=True)
        qwen_tok = AutoTokenizer.from_pretrained(QWEN_REPO)
        qwen = AutoModelForCausalLM.from_pretrained(QWEN_REPO, torch_dtype=torch.bfloat16, device_map="auto")
        qwen.eval()
        dataset = generate_uniform_qwen_summaries(qwen, qwen_tok, raw_ds, summ_path, bs=128)
        del qwen
        gc.collect()
        torch.cuda.empty_cache()
    else:
        dataset = json.load(open(summ_path))

    train_items = dataset["splits"]["train"]
    dev_items = dataset["splits"]["dev"]
    test_items = dataset["splits"]["test"]

    # Upstream docs & SN-H5 probes
    up_docs = json.load(open(args.upstream_manifest))["docs"]
    val_calib_texts = [d["text"] for d in up_docs if d["split"] == "val_calib"]

    probe_names = list(CONCEPT_PROBES.keys())
    probe_texts, probe_slices = [], {}
    for cname in probe_names:
        s0 = len(probe_texts)
        probe_texts.extend(CONCEPT_PROBES[cname]["pos"])
        s1 = len(probe_texts)
        probe_texts.extend(CONCEPT_PROBES[cname]["neg"])
        probe_slices[cname] = (s0, s1, len(probe_texts))

    tok_gemma = AutoTokenizer.from_pretrained(GEMMA_REPO)
    tok_llama = AutoTokenizer.from_pretrained(LLAMA_REPO)
    tok_gemma.padding_side = "right"
    tok_llama.padding_side = "right"
    if tok_gemma.pad_token is None:
        tok_gemma.pad_token = tok_gemma.eos_token
    if tok_llama.pad_token is None:
        tok_llama.pad_token = tok_llama.eos_token

    aligned_docs = align_pair_docs(up_docs, tok_gemma, tok_llama, max_anchors=80, max_tokens=256)
    sae = JumpReLUSAE.from_hf(device="cuda")
    native_th = sae.threshold.cpu().numpy()

    # ===================================================================== STAGE 1A: GEMMA-3-4B (8 & 24 slots!)
    print(f"\n[stage1A] Loading {GEMMA_REPO}...", flush=True)
    t1 = time.time()
    gemma = Gemma3ForConditionalGeneration.from_pretrained(GEMMA_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    gemma.eval()

    X_gemma_up, up_splits, up_doc_ids = extract_anchors_for_model(gemma, GEMMA_LAYER, aligned_docs, "g", bs=24)
    cm_g_vc = extract_multi_span_chunk_max(gemma, tok_gemma, GEMMA_LAYER, val_calib_texts, sae, union_ids, native_th, (8, 24), bs=24)
    scales_g_8, _ = fit_chunk_max_scales(cm_g_vc[8].astype(np.float32).reshape(-1, len(union_ids)))
    scales_g_24, _ = fit_chunk_max_scales(cm_g_vc[24].astype(np.float32).reshape(-1, len(union_ids)))

    print("[stage1A] Extracting Gemma 8-slot & 24-slot packets (6,500 passages)...", flush=True)
    cm_g_tr = extract_multi_span_chunk_max(gemma, tok_gemma, GEMMA_LAYER, [x["passage"] for x in train_items], sae, union_ids, native_th, (8, 24), bs=24)
    cm_g_dv = extract_multi_span_chunk_max(gemma, tok_gemma, GEMMA_LAYER, [x["passage"] for x in dev_items], sae, union_ids, native_th, (8, 24), bs=24)
    cm_g_te = extract_multi_span_chunk_max(gemma, tok_gemma, GEMMA_LAYER, [x["passage"] for x in test_items], sae, union_ids, native_th, (8, 24), bs=24)
    probe_g = extract_probe_doc_max(gemma, tok_gemma, GEMMA_LAYER, probe_texts, sae, q_univ_ids, native_th, bs=24)
    print(f"[stage1A] Gemma done in {time.time()-t1:.1f}s!", flush=True)
    del gemma, cm_g_vc
    gc.collect()
    torch.cuda.empty_cache()

    # ===================================================================== STAGE 1B: LLAMA-3.1-8B (dev & test ONLY!)
    print(f"\n[stage1B] Loading {LLAMA_REPO}...", flush=True)
    t2 = time.time()
    llama = AutoModelForCausalLM.from_pretrained(LLAMA_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    llama.eval()

    X_llama_up, _, _ = extract_anchors_for_model(llama, LLAMA_LAYER, aligned_docs, "l", bs=24)
    m_tr, m_vs, m_vc = up_splits == "train_align", up_splits == "val_select", up_splits == "val_calib"
    ridge_mp = fit_ridge_select(X_llama_up[m_tr], X_gemma_up[m_tr], X_llama_up[m_vs], X_gemma_up[m_vs])
    cal_out = calibrate_thresholds(sae, X_gemma_up[m_vc], apply_linear_map(X_llama_up[m_vc], ridge_mp), up_doc_ids[m_vc])
    llama_th = cal_out["thresholds"]
    del X_gemma_up, X_llama_up
    gc.collect()

    cm_l_vc = extract_multi_span_chunk_max(llama, tok_llama, LLAMA_LAYER, val_calib_texts, sae, union_ids, llama_th, (8, 24), ridge_mp=ridge_mp, bs=24)
    scales_l_8, _ = fit_chunk_max_scales(cm_l_vc[8].astype(np.float32).reshape(-1, len(union_ids)))
    scales_l_24, _ = fit_chunk_max_scales(cm_l_vc[24].astype(np.float32).reshape(-1, len(union_ids)))

    cm_l_dv = extract_multi_span_chunk_max(llama, tok_llama, LLAMA_LAYER, [x["passage"] for x in dev_items], sae, union_ids, llama_th, (8, 24), ridge_mp=ridge_mp, bs=24)
    cm_l_te = extract_multi_span_chunk_max(llama, tok_llama, LLAMA_LAYER, [x["passage"] for x in test_items], sae, union_ids, llama_th, (8, 24), ridge_mp=ridge_mp, bs=24)
    probe_l = extract_probe_doc_max(llama, tok_llama, LLAMA_LAYER, probe_texts, sae, q_univ_ids, llama_th, ridge_mp=ridge_mp, bs=24)
    print(f"[stage1B] Llama done in {time.time()-t2:.1f}s!", flush=True)
    del llama, sae, cm_l_vc
    gc.collect()
    torch.cuda.empty_cache()

    # Build sparse fp16 packets
    P_g_tr_8 = build_packets_fp16(cm_g_tr[8], idx_q_univ, scales_g_8[idx_q_univ], top_m=64)
    P_g_dv_8 = build_packets_fp16(cm_g_dv[8], idx_q_univ, scales_g_8[idx_q_univ], top_m=64)
    P_g_te_8 = build_packets_fp16(cm_g_te[8], idx_q_univ, scales_g_8[idx_q_univ], top_m=64)
    P_l_dv_8 = build_packets_fp16(cm_l_dv[8], idx_q_univ, scales_l_8[idx_q_univ], top_m=64)
    P_l_te_8 = build_packets_fp16(cm_l_te[8], idx_q_univ, scales_l_8[idx_q_univ], top_m=64)

    P_g_tr_24 = build_packets_fp16(cm_g_tr[24], idx_q_univ, scales_g_24[idx_q_univ], top_m=64)
    P_g_dv_24 = build_packets_fp16(cm_g_dv[24], idx_q_univ, scales_g_24[idx_q_univ], top_m=64)
    P_g_te_24 = build_packets_fp16(cm_g_te[24], idx_q_univ, scales_g_24[idx_q_univ], top_m=64)
    P_l_dv_24 = build_packets_fp16(cm_l_dv[24], idx_q_univ, scales_l_24[idx_q_univ], top_m=64)
    P_l_te_24 = build_packets_fp16(cm_l_te[24], idx_q_univ, scales_l_24[idx_q_univ], top_m=64)

    P_g_tr_u625 = build_packets_fp16(cm_g_tr[8], idx_h3_univ, scales_g_8[idx_h3_univ], top_m=64)
    P_g_dv_u625 = build_packets_fp16(cm_g_dv[8], idx_h3_univ, scales_g_8[idx_h3_univ], top_m=64)
    P_g_te_u625 = build_packets_fp16(cm_g_te[8], idx_h3_univ, scales_g_8[idx_h3_univ], top_m=64)
    P_l_te_u625 = build_packets_fp16(cm_l_te[8], idx_h3_univ, scales_l_8[idx_h3_univ], top_m=64)

    P_g_tr_nu625 = build_packets_fp16(cm_g_tr[8], idx_h3_nonuniv, scales_g_8[idx_h3_nonuniv], top_m=64)
    P_g_dv_nu625 = build_packets_fp16(cm_g_dv[8], idx_h3_nonuniv, scales_g_8[idx_h3_nonuniv], top_m=64)
    P_g_te_nu625 = build_packets_fp16(cm_g_te[8], idx_h3_nonuniv, scales_g_8[idx_h3_nonuniv], top_m=64)
    P_l_te_nu625 = build_packets_fp16(cm_l_te[8], idx_h3_nonuniv, scales_l_8[idx_h3_nonuniv], top_m=64)

    del cm_g_tr, cm_g_dv, cm_g_te, cm_l_dv, cm_l_te
    gc.collect()

    # Preflight gate on BOTH 8-slot and 24-slot
    gate8 = packet_correspondence_metrics(P_g_dv_8.astype(np.float32), P_l_dv_8.astype(np.float32), dev_items)
    gate24 = packet_correspondence_metrics(P_g_dv_24.astype(np.float32), P_l_dv_24.astype(np.float32), dev_items)
    json.dump({"gate8": gate8, "gate24": gate24}, open(res_dir / "preflight_gate_v03.json", "w"), indent=2)
    print(f"\n[PREFLIGHT v0.3] 8-slot cos={gate8['same_slot_cosine_mean']:.4f} (adv {gate8['cosine_advantage']['mean']:+.4f}, pass={gate8['gate_pass']}) | "
          f"24-slot cos={gate24['same_slot_cosine_mean']:.4f} (adv {gate24['cosine_advantage']['mean']:+.4f}, empty={gate24['llama_empty_slot_rate']:.3f})", flush=True)

    # Lock SN3-H5 concept clusters & 80 zero-peeking Llama 8-slot cases BEFORE Qwen
    concept_clusters = {}
    for cname in probe_names:
        s0, s1, s2 = probe_slices[cname]
        scored = []
        for loc_j in range(len(q_univ_ids)):
            gp, gn = probe_g[s0:s1, loc_j], probe_g[s1:s2, loc_j]
            lp, ln = probe_l[s0:s1, loc_j], probe_l[s1:s2, loc_j]
            if float(lp.mean()) <= 0.0 or float(gp.mean()) <= 0.0:
                continue
            auc_g, auc_l = compute_auroc(gp, gn), compute_auroc(lp, ln)
            gap_l = float(lp.mean() - ln.mean())
            if auc_g >= 0.85 and auc_l >= 0.85 and gap_l > 0.0:
                scored.append({"local_idx": int(loc_j), "fid": int(q_univ_ids[loc_j]), "auroc_gemma": auc_g, "auroc_llama": auc_l, "gap_llama": gap_l})
        scored.sort(key=lambda x: (-x["auroc_llama"], -x["auroc_gemma"], -x["gap_llama"]))
        concept_clusters[cname] = {"description": CONCEPT_PROBES[cname]["description"], "n_verified": len(scored), "top5": scored[:5], "full_cluster": scored[:20]}

    candidate_cases = []
    for cname in probe_names:
        cl_loc = [x["local_idx"] for x in concept_clusters[cname]["full_cluster"]]
        t5_loc = [x["local_idx"] for x in concept_clusters[cname]["top5"]]
        if len(t5_loc) < 3:
            continue
        per_doc = []
        for ti in range(len(test_items)):
            pkt = P_l_te_8[ti].astype(np.float32)
            mass_cl = float(pkt[:, cl_loc].sum())
            if int((pkt[:, t5_loc] > 0).sum()) >= 1 and int((pkt[:, cl_loc] > 0).sum()) >= 2 and mass_cl > 0.5:
                per_doc.append((mass_cl, ti))
        per_doc.sort(reverse=True)
        for rank, (mass_cl, ti) in enumerate(per_doc[:25]):
            candidate_cases.append({"concept": cname, "rank_in_concept": rank, "test_idx": ti, "item_id": test_items[ti]["id"], "domain": test_items[ti]["domain"], "cluster_mass": mass_cl})
    candidate_cases.sort(key=lambda x: (x["rank_in_concept"], -x["cluster_mass"]))
    h5_cases, used_ti = [], set()
    for c in candidate_cases:
        if c["test_idx"] not in used_ti:
            used_ti.add(c["test_idx"])
            h5_cases.append(c)
            if len(h5_cases) >= 80:
                break
    print(f"[SN3-H5] Locked {len(h5_cases)} cases: {dict(collections.Counter(c['concept'] for c in h5_cases))}", flush=True)

    # ===================================================================== STAGE 2: QWEN + PURE-PYTORCH LORA TRAINING & EVAL
    print(f"\n[stage2] Loading {QWEN_REPO} + attaching pure-PyTorch LoRA (r=16, q/k/v/o)...", flush=True)
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_REPO)
    qwen = AutoModelForCausalLM.from_pretrained(QWEN_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    lora_modules = attach_qwen_lora(qwen, r=16, alpha=32.0, dropout=0.05)
    n_lora_params = sum(m.lora_A.numel() + m.lora_B.numel() for m in lora_modules)
    print(f"[stage2] Attached {len(lora_modules)} LoRA modules ({n_lora_params/1e6:.2f}M trainable params)", flush=True)

    dev = next(qwen.parameters()).device
    qwen_embed = qwen.get_input_embeddings()
    d_model = qwen.config.hidden_size
    embed_rms = float(qwen_embed.weight.detach().float().pow(2).mean().sqrt().item())
    prefix_ids, suffix_ids, eos_id = build_qwen_prompt_parts_v03(qwen_tok)
    pad_id = qwen_tok.eos_token_id
    with torch.no_grad():
        prefix_emb = qwen_embed(torch.tensor(prefix_ids, dtype=torch.long, device=dev)).detach()
        suffix_emb = qwen_embed(torch.tensor(suffix_ids, dtype=torch.long, device=dev)).detach()

    train_targs = tokenize_targets(train_items, qwen_tok, eos_id)
    dev_targs = tokenize_targets(dev_items, qwen_tok, eos_id)
    test_targs = tokenize_targets(test_items, qwen_tok, eos_id)

    idf, def_idf = fit_tfidf_idf([x["passage"] for x in train_items])
    first8_te = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "first8") for x in test_items], dtype=np.int64)
    kw8_tr = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "keywords8") for x in train_items], dtype=np.int64)
    kw8_dv = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "keywords8") for x in dev_items], dtype=np.int64)
    kw8_te = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "keywords8") for x in test_items], dtype=np.int64)

    n_te = len(test_items)
    derang0 = make_domain_length_derangement(test_items, seed=101)
    cand_matrix = build_hard_neg_candidates(test_items, n_neg=15)

    all_gens = {}
    all_retr = {}
    all_nlls = {}

    def make_text_fn(arr):
        return lambda i, j: qwen_embed(torch.as_tensor(arr[i:j], dtype=torch.long, device=dev))

    def make_text_idx_fn(arr):
        return lambda idx_list: qwen_embed(torch.as_tensor(arr[idx_list], dtype=torch.long, device=dev))

    def make_sparse_fn(adapter, arr):
        return lambda i, j: adapter(torch.as_tensor(arr[i:j], dtype=torch.float32, device=dev))

    def make_sparse_idx_fn(adapter, arr):
        return lambda idx_list: adapter(torch.as_tensor(arr[idx_list], dtype=torch.float32, device=dev))

    # --- RAW TEXT BASELINES + EMPIRICAL NULL A0_NoContext (LoRA disabled!) ---
    set_lora_enabled(lora_modules, False)
    all_retr["A0_NoContext"] = evaluate_16way_retrieval(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, lambda idx_list: None, cand_matrix)
    print(f"[eval] {'A0_NoContext':24s} | Retr@1={all_retr['A0_NoContext']['top1_mean']*100:5.1f}% (empirical baseline-likelihood null)", flush=True)
    for name, arr in (("A2_First8_raw", first8_te), ("A2_Keywords8_raw", kw8_te)):
        all_nlls[name] = evaluate_nll_per_item(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_text_fn(arr), n_te)
        all_retr[name] = evaluate_16way_retrieval(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_text_idx_fn(arr), cand_matrix)
        all_gens[name] = generate_summaries(qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, make_text_fn(arr), n_te)
        print(f"[eval] {name:24s} | NLL={all_nlls[name].mean():.4f} | Retr@1={all_retr[name]['top1_mean']*100:5.1f}% | ex0={all_gens[name][0][:75]!r}", flush=True)

    # --- ARM 1: READER-HEALTH CANARY (A2_Keywords8_LoRA) ---
    _, _, _ = train_reader_with_lora(
        None, lora_modules, qwen, qwen_tok, qwen_embed, prefix_emb, suffix_emb, eos_id,
        kw8_tr, train_targs, kw8_dv, dev_items, dev_targs, pad_id,
        is_sparse=False, epochs=args.epochs, bs=args.bs, lr_lora=1e-4, seed=args.seed, tag="A2_Keywords8_LoRA",
    )
    all_nlls["A2_Keywords8_LoRA"] = evaluate_nll_per_item(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_text_fn(kw8_te), n_te)
    all_retr["A2_Keywords8_LoRA"] = evaluate_16way_retrieval(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_text_idx_fn(kw8_te), cand_matrix)
    all_gens["A2_Keywords8_LoRA"] = generate_summaries(qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, make_text_fn(kw8_te), n_te)
    print(f"[eval] {'A2_Keywords8_LoRA':24s} | NLL={all_nlls['A2_Keywords8_LoRA'].mean():.4f} | Retr@1={all_retr['A2_Keywords8_LoRA']['top1_mean']*100:5.1f}% | ex0={all_gens['A2_Keywords8_LoRA'][0][:75]!r}", flush=True)

    # --- ARM 2: MAIN 8-SLOT Q_UNIVERSAL READER (+ SN3-H5 SURGERY!) ---
    ad_8 = RMSNormSparseReaderAdapter(len(q_univ_ids), d_model=d_model, hidden=1536, num_slots=8, embed_rms=embed_rms)
    ad_8, _, _ = train_reader_with_lora(
        ad_8, lora_modules, qwen, qwen_tok, qwen_embed, prefix_emb, suffix_emb, eos_id,
        P_g_tr_8, train_targs, P_g_dv_8, dev_items, dev_targs, pad_id,
        is_sparse=True, epochs=args.epochs, bs=args.bs, lr_adapter=3e-4, lr_lora=1e-4, seed=args.seed, tag="Main_8slot_QUniv",
    )
    for name, arr, do_retr in (
        ("A1_Shuffled_Gemma_8slot", P_g_te_8[derang0], True),
        ("A1_Shuffled_Llama_8slot", P_l_te_8[derang0], True),
        ("A3_Gemma_8slot", P_g_te_8, True),
        ("A4_Llama_ZeroShot_8slot", P_l_te_8, True),
    ):
        all_nlls[name] = evaluate_nll_per_item(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_fn(ad_8, arr), n_te)
        if do_retr:
            all_retr[name] = evaluate_16way_retrieval(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_idx_fn(ad_8, arr), cand_matrix)
        all_gens[name] = generate_summaries(qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, make_sparse_fn(ad_8, arr), n_te)
        r_str = f"{all_retr[name]['top1_mean']*100:5.1f}%" if do_retr else "  n/a "
        print(f"[eval] {name:24s} | NLL={all_nlls[name].mean():.4f} | Retr@1={r_str} | ex0={all_gens[name][0][:75]!r}", flush=True)

    # SN3-H5 Concept Surgery on A4_Llama_ZeroShot_8slot right while its LoRA is loaded!
    print(f"\n[stage3-H5] Running SN3-H5 concept surgery on A4_Llama_ZeroShot_8slot (n={len(h5_cases)})...", flush=True)
    prev_vec = np.array([masks["q_universal_prev_nat"][str(int(fid))] for fid in q_univ_ids], dtype=np.float64)
    rng_h5 = random.Random(args.seed + 77)
    pk_uned = np.zeros((len(h5_cases), 8, len(q_univ_ids)), dtype=np.float32)
    pk_t5, pk_rt5, pk_cl, pk_rcl = [np.zeros_like(pk_uned) for _ in range(4)]
    for ci, case in enumerate(h5_cases):
        pkt = P_l_te_8[case["test_idx"]].astype(np.float32)
        cname = case["concept"]
        t5_loc = [x["local_idx"] for x in concept_clusters[cname]["top5"]]
        cl_loc = [x["local_idx"] for x in concept_clusters[cname]["full_cluster"]]
        abl_t5, abl_rt5, n_t5 = build_matched_random_ablation(pkt, t5_loc, prev_vec, rng_h5)
        abl_cl, abl_rcl, n_cl = build_matched_random_ablation(pkt, cl_loc, prev_vec, rng_h5)
        pk_uned[ci], pk_t5[ci], pk_rt5[ci], pk_cl[ci], pk_rcl[ci] = pkt, abl_t5, abl_rt5, abl_cl, abl_rcl
        case["n_entries_removed_top5"] = int(n_t5)
        case["n_entries_removed_cluster"] = int(n_cl)
        case["concept_description"] = concept_clusters[cname]["description"]

    surg_gens = {}
    for sname, arr in (
        ("unedited", pk_uned), ("top5_ablated", pk_t5), ("random_top5_ablated", pk_rt5),
        ("cluster_ablated", pk_cl), ("random_cluster_ablated", pk_rcl),
    ):
        surg_gens[sname] = generate_summaries(qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, make_sparse_fn(ad_8, arr), len(h5_cases), bs=64, max_new_tokens=60)
    surg_records = []
    for ci, case in enumerate(h5_cases):
        ti = case["test_idx"]
        rec = dict(case, passage=test_items[ti]["passage"], gold_summary=test_items[ti]["summary"],
                   outputs={sn: surg_gens[sn][ci] for sn in surg_gens})
        surg_records.append(rec)
    json.dump(surg_records, open(res_dir / "surgery_generations_v03.json", "w"), ensure_ascii=False)
    del ad_8
    gc.collect()

    # --- ARM 3: WIDER 24-SLOT Q_UNIVERSAL READER ---
    ad_24 = RMSNormSparseReaderAdapter(len(q_univ_ids), d_model=d_model, hidden=1536, num_slots=24, embed_rms=embed_rms)
    ad_24, _, _ = train_reader_with_lora(
        ad_24, lora_modules, qwen, qwen_tok, qwen_embed, prefix_emb, suffix_emb, eos_id,
        P_g_tr_24, train_targs, P_g_dv_24, dev_items, dev_targs, pad_id,
        is_sparse=True, epochs=args.epochs, bs=args.bs, lr_adapter=3e-4, lr_lora=1e-4, seed=args.seed, tag="Main_24slot_QUniv",
    )
    for name, arr in (("A3_Gemma_24slot", P_g_te_24), ("A4_Llama_ZeroShot_24slot", P_l_te_24)):
        all_nlls[name] = evaluate_nll_per_item(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_fn(ad_24, arr), n_te)
        all_retr[name] = evaluate_16way_retrieval(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_idx_fn(ad_24, arr), cand_matrix)
        all_gens[name] = generate_summaries(qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, make_sparse_fn(ad_24, arr), n_te)
        print(f"[eval] {name:24s} | NLL={all_nlls[name].mean():.4f} | Retr@1={all_retr[name]['top1_mean']*100:5.1f}% | ex0={all_gens[name][0][:75]!r}", flush=True)
    del ad_24
    gc.collect()

    # --- ARM 4 & 5: CLEAN 2x2 H3 MATCHED COHORT (Univ625 vs NonUniv625 at 8 slots) ---
    for mask_tag, P_tr, P_dv, P_g_te, P_l_te in (
        ("Univ625", P_g_tr_u625, P_g_dv_u625, P_g_te_u625, P_l_te_u625),
        ("NonUniv625", P_g_tr_nu625, P_g_dv_nu625, P_g_te_nu625, P_l_te_nu625),
    ):
        ad_h3 = RMSNormSparseReaderAdapter(P_tr.shape[2], d_model=d_model, hidden=1536, num_slots=8, embed_rms=embed_rms)
        ad_h3, _, _ = train_reader_with_lora(
            ad_h3, lora_modules, qwen, qwen_tok, qwen_embed, prefix_emb, suffix_emb, eos_id,
            P_tr, train_targs, P_dv, dev_items, dev_targs, pad_id,
            is_sparse=True, epochs=args.epochs, bs=args.bs, lr_adapter=3e-4, lr_lora=1e-4, seed=args.seed, tag=f"H3_{mask_tag}",
        )
        for s_tag, arr, do_retr in (
            (f"H3_Gemma_{mask_tag}", P_g_te, True),
            (f"H3_ShufGemma_{mask_tag}", P_g_te[derang0], True),
            (f"H3_Llama_{mask_tag}", P_l_te, True),
            (f"H3_ShufLlama_{mask_tag}", P_l_te[derang0], True),
        ):
            all_nlls[s_tag] = evaluate_nll_per_item(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_fn(ad_h3, arr), n_te)
            if do_retr:
                all_retr[s_tag] = evaluate_16way_retrieval(qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_idx_fn(ad_h3, arr), cand_matrix)
            all_gens[s_tag] = generate_summaries(qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, make_sparse_fn(ad_h3, arr), n_te)
            r_str = f"{all_retr[s_tag]['top1_mean']*100:5.1f}%" if do_retr else "  n/a "
            print(f"[eval] {s_tag:24s} | NLL={all_nlls[s_tag].mean():.4f} | Retr@1={r_str} | ex0={all_gens[s_tag][0][:75]!r}", flush=True)
        del ad_h3
        gc.collect()

    # Save all quantitative metrics & generations
    metrics_out = {
        "nll_means": {k: float(v.mean()) for k, v in all_nlls.items()},
        "nll_per_item": {k: [round(float(x), 5) for x in v] for k, v in all_nlls.items()},
        "retrieval": all_retr,
    }
    json.dump(metrics_out, open(res_dir / "summary_metrics_v03.json", "w"), indent=2)

    gen_records = []
    for i, it in enumerate(test_items):
        gen_records.append({
            "idx": i,
            "id": it["id"],
            "domain": it["domain"],
            "passage": it["passage"],
            "gold_summary": it["summary"],
            "first8_text": qwen_tok.decode(first8_te[i].tolist()),
            "keywords8_text": qwen_tok.decode(kw8_te[i].tolist()),
            "outputs": {arm: all_gens[arm][i] for arm in all_gens},
        })
    json.dump(gen_records, open(res_dir / "test_generations_v03.json", "w"), ensure_ascii=False)

    print(f"\n[DONE] SparseNeuralese v0.3 GPU run finished in {(time.time()-t_global)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
