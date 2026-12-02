#!/usr/bin/env python3
"""
SparseNeuralese v0.4 — Track A: Shared-Prompt Mixture-of-Models (MoM) on MMLU-Pro (10-Way Hard Reasoning)

Tests whether multiple model families (Llama-3.1-8B + Gemma-3-4B -> Qwen2.5-7B Solver) collaborating
via single-forward-pass SAE-IDF Universal Neuralese packets beat:
  1. Every individual model solo (zero-shot & task-matched Qwen_Solo_LoRA),
  2. Shuffled-packet causal audit (Zhang & Emu 2607.26773),
  3. Single-pass Logit Ensembling (0.5 P_Qwen + 0.5 P_Llama and 3-way Q+L+G),
  4. Text Collaboration baselines (matched 24-token hint & full 128-token CoT, accuracy + latency),
AND tests Zero-Shot Drop-In Teammate generalization (train Qwen ONLY on Gemma packets -> test with unseen Llama!).

Uses Haiku-5.5-curated pruned Mono>=3 universal vocabulary (3,087 features) + SAE-IDF rarity weighting.
"""
import argparse
import collections
import gc
import json
import math
import os
import random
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
    LLAMA_LAYER,
    LLAMA_REPO,
    QWEN_REPO,
    SAE_REPO,
    SAE_SUBDIR,
    JumpReLUSAE,
    align_pair_docs,
    apply_linear_map,
    calibrate_thresholds,
    extract_anchors_for_model,
    fit_ridge_select,
    get_layers,
    paired_bootstrap,
)
from run_sparse_neuralese_v03 import LoRALinear, attach_qwen_lora

LETTERS = list("ABCDEFGHIJ")
NUM_SLOTS = 8          # 7 chunk-max spans over prompt + 1 final decision-token slot!
TOP_M = 64
LOG_CAP = 4.0
QWEN_LAYER = 22


def seed_all(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_mmlu_pro_splits(n_train=3200, n_dev=400, n_test=1000, seed=2026):
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = collections.defaultdict(list)
    for idx, row in enumerate(ds):
        opts = row["options"]
        ans_idx = int(row["answer_index"])
        if len(opts) < 4 or len(opts) > 10 or ans_idx < 0 or ans_idx >= len(opts):
            continue
        by_cat[row["category"]].append({
            "qid": int(row.get("question_id", idx)),
            "category": row["category"],
            "question": row["question"].strip(),
            "options": [str(o).strip() for o in opts],
            "answer_index": ans_idx,
            "answer_letter": LETTERS[ans_idx],
        })

    rng = random.Random(seed)
    train, dev, test = [], [], []
    cats = sorted(by_cat.keys())
    tot_avail = sum(len(by_cat[c]) for c in cats)
    tot_req = n_train + n_dev + n_test
    for c in cats:
        items = by_cat[c]
        rng.shuffle(items)
        frac = len(items) / tot_avail
        kc = min(len(items), max(10, round(tot_req * frac)))
        k_test = max(5, round(kc * n_test / tot_req))
        k_dev = max(3, round(kc * n_dev / tot_req))
        k_train = min(len(items) - k_test - k_dev, max(10, kc - k_test - k_dev))
        test.extend(items[:k_test])
        dev.extend(items[k_test:k_test + k_dev])
        train.extend(items[k_test + k_dev:k_test + k_dev + k_train])

    rng.shuffle(train); rng.shuffle(dev); rng.shuffle(test)
    train, dev, test = train[:n_train], dev[:n_dev], test[:n_test]
    print(f"Loaded MMLU-Pro stratified across {len(cats)} subjects: train={len(train)}, dev={len(dev)}, test={len(test)}", flush=True)
    return train, dev, test


def format_mcq_body(item: dict, extra_hint: str = None) -> str:
    opt_lines = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(item["options"]))
    max_let = LETTERS[len(item["options"]) - 1]
    body = f"Question ({item['category']}):\n{item['question']}\n\nOptions:\n{opt_lines}\n"
    if extra_hint:
        body += f"\nColleague's note:\n{extra_hint.strip()}\n"
    body += f"\nAnswer with ONLY the single letter (A-{max_let}).\nAnswer:"
    return body


def format_prompt_for_model(tok, body: str, model_kind: str) -> str:
    if model_kind == "qwen":
        return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    elif model_kind == "llama":
        return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{body}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    elif model_kind == "gemma":
        return f"<bos><start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"
    return body


def get_letter_token_ids(tok) -> list:
    ids = []
    for ch in LETTERS:
        enc = tok.encode(ch, add_special_tokens=False)
        ids.append(enc[-1])
    return ids


@torch.no_grad()
def extract_packets_and_logits(
    model, tok, model_kind: str, layer_idx: int, items: list, sae: JumpReLUSAE,
    feat_ids_np: np.ndarray, thresholds_np: np.ndarray, ridge_mp=None,
    max_tokens: int = 512, bs: int = 24,
):
    """Single batched BF16 forward pass per item -> BOTH 10-way answer logits AND 8-slot raw activations!
    Slot 0..6: 7 equal chunk-max spans over prompt tokens.
    Slot 7: exact final decision-token hidden state (right before answering!).
    """
    dev = next(model.parameters()).device
    layers = get_layers(model)
    buf = {}
    def hook_fn(_m, _inp, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
    handle = layers[layer_idx].register_forward_hook(hook_fn)

    W_enc_sub = sae.w_enc[:, feat_ids_np].to(device=dev, dtype=torch.float32)
    b_enc_sub = sae.b_enc[feat_ids_np].to(device=dev, dtype=torch.float32)
    thr_t = torch.from_numpy(thresholds_np).to(device=dev, dtype=torch.float32)
    letter_ids = torch.tensor(get_letter_token_ids(tok), device=dev, dtype=torch.long)

    if ridge_mp is not None:
        mu_B = torch.from_numpy(ridge_mp["mu_B"]).to(device=dev, dtype=torch.float32)
        mu_A = torch.from_numpy(ridge_mp["mu_A"]).to(device=dev, dtype=torch.float32)
        W_r = torch.from_numpy(ridge_mp["W"]).to(device=dev, dtype=torch.float32)

    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    N = len(items)
    D = len(feat_ids_np)
    raw_slots = np.zeros((N, NUM_SLOTS, D), dtype=np.float16)
    logits_10 = np.zeros((N, 10), dtype=np.float32)

    t0 = time.time()
    try:
        for i in range(0, N, bs):
            batch = items[i:i + bs]
            prompts = [format_prompt_for_model(tok, format_mcq_body(it), model_kind) for it in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_tokens, add_special_tokens=False)
            input_ids = enc["input_ids"].to(dev)
            attn = enc["attention_mask"].to(dev)
            out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            h_batch = buf["h"].float()
            lens = attn.sum(dim=1).tolist()

            for bi, L in enumerate(lens):
                L = int(L)
                last_idx = max(0, L - 1)
                # 10-way answer logits at final prompt position
                lg = out.logits[bi, last_idx, letter_ids].float().cpu().numpy()
                # Mask invalid options beyond len(options)
                n_opt = len(batch[bi]["options"])
                if n_opt < 10:
                    lg[n_opt:] = -1e9
                logits_10[i + bi] = lg

                h = h_batch[bi, :L, :]
                if ridge_mp is not None:
                    h = (h - mu_B) @ W_r + mu_A
                pre = h @ W_enc_sub + b_enc_sub
                acts = torch.where(pre > thr_t[None, :], pre, torch.zeros_like(pre))

                # Slot 7 = final decision-token state
                raw_slots[i + bi, NUM_SLOTS - 1] = acts[last_idx].to(torch.float16).cpu().numpy()
                # Slots 0..6 = 7 chunk-max spans over content tokens (skip first 4 boilerplate tokens)
                start = min(4, max(0, L - 7))
                body_acts = acts[start:L]
                T = body_acts.shape[0]
                for si in range(NUM_SLOTS - 1):
                    lo = (si * T) // (NUM_SLOTS - 1)
                    hi = max(lo + 1, ((si + 1) * T) // (NUM_SLOTS - 1))
                    hi = min(hi, T)
                    if lo < hi:
                        raw_slots[i + bi, si] = body_acts[lo:hi].max(dim=0).values.to(torch.float16).cpu().numpy()
    finally:
        handle.remove()

    elapsed = time.time() - t0
    print(f"  Extracted {model_kind} ({N} items) in {elapsed:.1f}s ({1000*elapsed/N:.1f} ms/item)", flush=True)
    return raw_slots, logits_10, elapsed


def sparsify_sae_idf(raw_slots: np.ndarray, scales: np.ndarray, idf_weights: np.ndarray, top_m: int = TOP_M, use_idf: bool = True):
    """Normalize by train p95 scale, cap with log1p, and pick top_m per slot ranked by SAE-IDF!"""
    N, K, D = raw_slots.shape
    out = np.zeros((N, K, D), dtype=np.float16)
    inv_sc = (1.0 / np.maximum(scales, 1e-4)).astype(np.float32)
    idf_f = idf_weights.astype(np.float32) if use_idf else np.ones(D, dtype=np.float32)
    # Normalize IDF to mean 1 so scale stays comparable
    idf_f = idf_f / max(float(idf_f.mean()), 1e-6)
    for i in range(N):
        x = raw_slots[i].astype(np.float32) * inv_sc[None, :]
        x = np.minimum(np.log1p(np.maximum(x, 0.0)), LOG_CAP)
        rank_score = x * idf_f[None, :]
        if top_m < D:
            # Top-m indices per slot by SAE-IDF score
            part = np.argpartition(rank_score, -top_m, axis=1)[:, -top_m:]
            rows = np.arange(K)[:, None]
            kept = np.zeros_like(x)
            kept[rows, part] = (x * idf_f[None, :])[rows, part]
            # L2-normalize each non-zero slot to stable unit norm (scaled by sqrt(top_m/16))
            norms = np.linalg.norm(kept, axis=1, keepdims=True)
            kept = np.where(norms > 1e-6, kept / np.maximum(norms, 1e-6), 0.0)
            out[i] = kept.astype(np.float16)
        else:
            out[i] = (x * idf_f[None, :]).astype(np.float16)
    return out


def fit_p95_scales(raw_slots_train: np.ndarray) -> np.ndarray:
    flat = raw_slots_train.reshape(-1, raw_slots_train.shape[-1]).astype(np.float32)
    D = flat.shape[1]
    scales = np.ones(D, dtype=np.float32)
    for j in range(D):
        nz = flat[:, j]
        nz = nz[nz > 0]
        if len(nz) >= 5:
            scales[j] = max(float(np.percentile(nz, 95)), 1e-3)
        elif len(nz) > 0:
            scales[j] = max(float(nz.max()), 1e-3)
    return scales


def eval_logits_metrics(logits: np.ndarray, items: list):
    preds = logits.argmax(axis=1)
    gold = np.array([it["answer_index"] for it in items], dtype=np.int64)
    acc = float((preds == gold).mean())
    # Softmax NLL
    m = logits.max(axis=1, keepdims=True)
    ex = np.exp(logits - m)
    probs = ex / ex.sum(axis=1, keepdims=True)
    nll = float(-np.log(np.clip(probs[np.arange(len(gold)), gold], 1e-12, 1.0)).mean())
    return {"acc": round(acc, 4), "nll": round(nll, 4), "correct": (preds == gold).astype(int).tolist()}


@torch.no_grad()
def run_text_collab_baseline(llama, llama_tok, qwen, qwen_tok, test_items: list, max_new_tokens: int, bs: int = 48):
    """Llama generates concise reasoning/hint -> Qwen reads Question + Llama's text note and outputs 10-way logits."""
    dev = next(llama.parameters()).device
    llama_tok.padding_side = "left"
    if llama_tok.pad_token_id is None:
        llama_tok.pad_token = llama_tok.eos_token

    hints = []
    t0 = time.time()
    for i in range(0, len(test_items), bs):
        batch = test_items[i:i + bs]
        prompts = []
        for it in batch:
            opt_lines = "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(it["options"]))
            if max_new_tokens <= 32:
                u = f"Question ({it['category']}):\n{it['question']}\n\nOptions:\n{opt_lines}\n\nIn ONE concise sentence (<=20 words), give the key fact or reasoning step and your best option letter:"
            else:
                u = f"Question ({it['category']}):\n{it['question']}\n\nOptions:\n{opt_lines}\n\nBriefly reason step-by-step (<=100 words) and state your best option letter:"
            prompts.append(format_prompt_for_model(llama_tok, u, "llama"))
        enc = llama_tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False).to(dev)
        out_ids = llama.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=llama_tok.eos_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for bi in range(len(batch)):
            gen = llama_tok.decode(out_ids[bi, in_len:], skip_special_tokens=True).strip()
            hints.append(gen)
    gen_time = time.time() - t0

    # Score Qwen reading Question + Llama's hint
    qwen_tok.padding_side = "right"
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    letter_ids = torch.tensor(get_letter_token_ids(qwen_tok), device=dev, dtype=torch.long)
    logits = np.zeros((len(test_items), 10), dtype=np.float32)
    t1 = time.time()
    for i in range(0, len(test_items), 24):
        batch = test_items[i:i + 24]
        prompts = [format_prompt_for_model(qwen_tok, format_mcq_body(batch[j], extra_hint=hints[i + j]), "qwen") for j in range(len(batch))]
        enc = qwen_tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640, add_special_tokens=False).to(dev)
        out = qwen(**enc, use_cache=False)
        lens = enc["attention_mask"].sum(dim=1).tolist()
        for bi, L in enumerate(lens):
            lg = out.logits[bi, int(L) - 1, letter_ids].float().cpu().numpy()
            if len(batch[bi]["options"]) < 10:
                lg[len(batch[bi]["options"]):] = -1e9
            logits[i + bi] = lg
    qwen_time = time.time() - t1
    met = eval_logits_metrics(logits, test_items)
    met["gen_time_s"] = round(gen_time, 1)
    met["total_time_s"] = round(gen_time + qwen_time, 1)
    met["ms_per_item"] = round(1000.0 * (gen_time + qwen_time) / len(test_items), 1)
    print(f"  Text collab ({max_new_tokens} tok): acc={met['acc']:.4f}, nll={met['nll']:.4f}, latency={met['ms_per_item']:.1f} ms/q (gen={gen_time:.1f}s)", flush=True)
    return met, hints


class MoMAdapter(nn.Module):
    """RMS-clamped Layer-0 Adapter mapping sparse universal packets into Qwen2.5-7B soft prompt slots."""
    def __init__(self, d_in: int, d_model: int = 3584, hidden: int = 1024, n_slots: int = 8, n_senders: int = 1, embed_rms: float = 0.01364):
        super().__init__()
        self.embed_rms = float(embed_rms)
        self.n_slots = n_slots
        self.n_senders = n_senders
        self.fc1 = nn.Linear(d_in, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.pos_emb = nn.Parameter(torch.randn(n_slots * n_senders, d_model) * 0.02)
        self.rms_gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, z):
        # z: [B, S, D]
        h = self.ln(F.gelu(self.fc1(z)))
        e = self.fc2(h) + self.pos_emb[None, :z.shape[1], :]
        cur_rms = torch.sqrt(e.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        gain = self.rms_gain.clamp(0.25, 2.5)
        return e * (self.embed_rms * gain / cur_rms)


def train_and_eval_qwen_reader(
    qwen_base_state: dict, qwen, qwen_tok,
    train_items, dev_items, test_items,
    P_train, P_dev, eval_packet_dict: dict,
    use_packets: bool, n_senders: int = 1, epochs: int = 3, bs: int = 16, lr: float = 2e-4,
    packet_dropout: float = 0.15, tag: str = "arm",
):
    """Train fresh Qwen LoRA (+ optional MoMAdapter) on 10-way MCQ loss, select best dev checkpoint, evaluate all test arms."""
    dev = next(qwen.parameters()).device
    # Reset LoRA weights cleanly
    for name, mod in qwen.named_modules():
        if isinstance(mod, LoRALinear):
            nn.init.kaiming_uniform_(mod.lora_A, a=math.sqrt(5))
            nn.init.zeros_(mod.lora_B)

    qwen_embed = qwen.get_input_embeddings()
    with torch.no_grad():
        embed_rms = float(qwen_embed.weight.float().pow(2).mean().sqrt().item())
    letter_ids = torch.tensor(get_letter_token_ids(qwen_tok), device=dev, dtype=torch.long)

    # Pre-tokenize prompt prefix + body + suffix once
    qwen_tok.padding_side = "right"
    if qwen_tok.pad_token_id is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    prefix_ids = qwen_tok.encode("<|im_start|>user\nColleague neuralese thought: ", add_special_tokens=False)
    mid_prefix = torch.tensor(prefix_ids, device=dev, dtype=torch.long)

    def encode_split(items):
        out = []
        for it in items:
            body = format_mcq_body(it)
            if use_packets:
                tail = f"\n\n{body}<|im_end|>\n<|im_start|>assistant\n"
            else:
                tail = format_prompt_for_model(qwen_tok, body, "qwen")
            ids = qwen_tok.encode(tail, add_special_tokens=False)[:480]
            out.append((ids, it["answer_index"], len(it["options"])))
        return out

    tr_enc = encode_split(train_items)
    dv_enc = encode_split(dev_items)
    ts_enc = encode_split(test_items)

    adapter = None
    params = [p for n, p in qwen.named_parameters() if p.requires_grad]
    if use_packets:
        D = P_train.shape[-1]
        S_tot = P_train.shape[1]
        adapter = MoMAdapter(D, d_model=qwen.config.hidden_size, hidden=1024, n_slots=NUM_SLOTS, n_senders=n_senders, embed_rms=embed_rms).to(dev)
        params += list(adapter.parameters())

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = epochs * math.ceil(len(tr_enc) / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))
    dtype = next(qwen.parameters()).dtype
    pad_emb = qwen_embed(torch.tensor([qwen_tok.pad_token_id], device=dev))[0].to(dtype)
    pref_emb = qwen_embed(mid_prefix).to(dtype)

    def forward_batch(enc_batch, pkts_np=None, drop_prob=0.0):
        B = len(enc_batch)
        if use_packets:
            z = torch.from_numpy(pkts_np.astype(np.float32)).to(dev)
            if drop_prob > 0.0:
                keep = (torch.rand(B, 1, 1, device=dev) >= drop_prob).float()
                z = z * keep
            slots = adapter(z).to(dtype)  # [B, S, d_model]
            S = slots.shape[1]
            P_len = pref_emb.shape[0]
            max_tail = max(len(x[0]) for x in enc_batch)
            tot_len = P_len + S + max_tail
            embeds = pad_emb.view(1, 1, -1).expand(B, tot_len, -1).clone()
            attn = torch.zeros((B, tot_len), device=dev, dtype=torch.long)
            last_pos = []
            for bi, (tids, _, _) in enumerate(enc_batch):
                L = len(tids)
                embeds[bi, :P_len] = pref_emb
                embeds[bi, P_len:P_len + S] = slots[bi]
                embeds[bi, P_len + S:P_len + S + L] = qwen_embed(torch.tensor(tids, device=dev)).to(dtype)
                attn[bi, :P_len + S + L] = 1
                last_pos.append(P_len + S + L - 1)
        else:
            max_tail = max(len(x[0]) for x in enc_batch)
            embeds = pad_emb.view(1, 1, -1).expand(B, max_tail, -1).clone()
            attn = torch.zeros((B, max_tail), device=dev, dtype=torch.long)
            last_pos = []
            for bi, (tids, _, _) in enumerate(enc_batch):
                L = len(tids)
                embeds[bi, :L] = qwen_embed(torch.tensor(tids, device=dev)).to(dtype)
                attn[bi, :L] = 1
                last_pos.append(L - 1)
        out = qwen(inputs_embeds=embeds, attention_mask=attn, use_cache=False)
        lp = torch.tensor(last_pos, device=dev, dtype=torch.long)
        lg = out.logits[torch.arange(B, device=dev), lp][:, letter_ids].float()
        # Mask invalid option positions
        for bi, (_, _, n_opt) in enumerate(enc_batch):
            if n_opt < 10:
                lg[bi, n_opt:] = -1e4
        return lg

    @torch.no_grad()
    def eval_split(enc_list, pkts_np=None):
        qwen.eval()
        if adapter is not None:
            adapter.eval()
        all_lg = []
        t0 = time.time()
        for i in range(0, len(enc_list), 24):
            eb = enc_list[i:i + 24]
            pb = pkts_np[i:i + 24] if pkts_np is not None else None
            lg = forward_batch(eb, pb, drop_prob=0.0)
            all_lg.append(lg.cpu().numpy())
        el = time.time() - t0
        return np.concatenate(all_lg, axis=0), el

    best_dev_acc = -1.0
    best_lora = None
    best_adp = None
    t_start = time.time()

    for ep in range(epochs):
        qwen.train()
        if adapter is not None:
            adapter.train()
        order = list(range(len(tr_enc)))
        random.shuffle(order)
        loss_sum = 0.0
        n_steps = 0
        for i in range(0, len(order), bs):
            idxs = order[i:i + bs]
            eb = [tr_enc[j] for j in idxs]
            pb = P_train[idxs] if use_packets else None
            y = torch.tensor([x[1] for x in eb], device=dev, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            lg = forward_batch(eb, pb, drop_prob=packet_dropout if use_packets else 0.0)
            loss = F.cross_entropy(lg, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_steps += 1
        dv_lg, _ = eval_split(dv_enc, P_dev if use_packets else None)
        dv_met = eval_logits_metrics(dv_lg, dev_items)
        print(f"  [{tag}] ep {ep+1}/{epochs} train_loss={loss_sum/n_steps:.4f} dev_acc={dv_met['acc']:.4f} dev_nll={dv_met['nll']:.4f}", flush=True)
        if dv_met["acc"] > best_dev_acc:
            best_dev_acc = dv_met["acc"]
            best_lora = {k: v.detach().cpu().clone() for k, v in qwen.state_dict().items() if "lora_" in k}
            best_adp = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()} if adapter else None

    # Restore best dev checkpoint
    cur_sd = qwen.state_dict()
    cur_sd.update({k: v.to(dev) for k, v in best_lora.items()})
    qwen.load_state_dict(cur_sd, strict=False)
    if adapter is not None and best_adp is not None:
        adapter.load_state_dict({k: v.to(dev) for k, v in best_adp.items()})

    results = {"best_dev_acc": best_dev_acc, "train_time_s": round(time.time() - t_start, 1), "arms": {}}
    test_logits_out = {}
    for arm_name, pkts_test in eval_packet_dict.items():
        ts_lg, el = eval_split(ts_enc, pkts_test if use_packets else None)
        met = eval_logits_metrics(ts_lg, test_items)
        met["eval_time_s"] = round(el, 1)
        met["ms_per_item"] = round(1000.0 * el / len(test_items), 1)
        results["arms"][arm_name] = met
        test_logits_out[arm_name] = ts_lg
        print(f"  [{tag} -> {arm_name}] test_acc={met['acc']:.4f} test_nll={met['nll']:.4f} ({met['ms_per_item']:.1f} ms/q)", flush=True)

    return results, test_logits_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/mom_a")
    ap.add_argument("--corpus", default="/content/mom_a/corpus_manifest.json")
    ap.add_argument("--masks", default="/content/mom_a/v04_universal_masks.json")
    ap.add_argument("--n-train", type=int, default=3200)
    ap.add_argument("--n-dev", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    seed_all(2026)
    t_global = time.time()
    wd = Path(args.work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    masks_doc = json.loads(Path(args.masks).read_text())
    feat_ids = np.array(masks_doc["pruned_m3_ids"], dtype=np.int64)
    idf_weights = np.array([masks_doc["idf_by_fid"][str(fid)] for fid in feat_ids], dtype=np.float32)
    meta_compact = masks_doc["meta_compact"]
    print(f"Using Haiku-5.5 pruned Mono>=3 universal mask: D={len(feat_ids)} features (with SAE-IDF weights)", flush=True)

    # 1. Load MMLU-Pro stratified splits
    train_items, dev_items, test_items = load_mmlu_pro_splits(args.n_train, args.n_dev, args.n_test)
    all_items = train_items + dev_items + test_items
    N_tr, N_dv, N_ts = len(train_items), len(dev_items), len(test_items)

    # 2. Load Gemma-3-4B + SAE, extract alignment anchors + MMLU-Pro packets & logits
    from transformers import AutoModelForCausalLM, AutoTokenizer
    corpus_docs = json.loads(Path(args.corpus).read_text())["docs"]
    align_docs = [d for d in corpus_docs if d["split"] in ("train_align", "val_select", "val_calib")]
    print(f"\n=== Stage 1: Gemma-3-4B-IT + Gemma Scope 2 SAE ({len(align_docs)} align docs) ===", flush=True)
    tok_gemma = AutoTokenizer.from_pretrained(GEMMA_REPO)
    tok_llama = AutoTokenizer.from_pretrained(LLAMA_REPO)
    tok_qwen = AutoTokenizer.from_pretrained(QWEN_REPO)

    sae = JumpReLUSAE.from_hf(SAE_REPO, SAE_SUBDIR, device=dev)
    nat_thr = sae.threshold[feat_ids].detach().cpu().numpy().astype(np.float32)

    pairs_gl = align_pair_docs(align_docs, tok_gemma, tok_llama, max_anchors=64, max_tokens=256)
    gemma = AutoModelForCausalLM.from_pretrained(GEMMA_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    gemma.eval()
    Hg_align, up_splits, up_doc_ids = extract_anchors_for_model(gemma, GEMMA_LAYER, pairs_gl, "g", bs=24)
    raw_g_all, logits_g_all, t_g = extract_packets_and_logits(
        gemma, tok_gemma, "gemma", GEMMA_LAYER, all_items, sae, feat_ids, nat_thr, ridge_mp=None, bs=24
    )
    del gemma; gc.collect(); torch.cuda.empty_cache()

    # 3. Load Llama-3.1-8B, fit closed-form Ridge + calibrated thresholds, extract packets & logits
    print(f"\n=== Stage 2: Llama-3.1-8B-Instruct Ridge Fit + MMLU-Pro Extraction ===", flush=True)
    llama = AutoModelForCausalLM.from_pretrained(LLAMA_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    llama.eval()
    Hl_align, _, _ = extract_anchors_for_model(llama, LLAMA_LAYER, pairs_gl, "l", bs=24)
    tr_m = up_splits == "train_align"
    vr_m = up_splits == "val_select"
    vc_m = up_splits == "val_calib"
    ridge_l2g = fit_ridge_select(Hl_align[tr_m], Hg_align[tr_m], Hl_align[vr_m], Hg_align[vr_m])
    Hg_hat_vc = apply_linear_map(Hl_align[vc_m], ridge_l2g)
    cal_out = calibrate_thresholds(sae, Hg_align[vc_m], Hg_hat_vc, up_doc_ids[vc_m])
    cal_thr_l = cal_out["thresholds"][feat_ids].astype(np.float32)
    print(f"  Llama->Gemma Ridge: best_lam={ridge_l2g.get('lam')}, val_R2={ridge_l2g.get('val_r2', 0.0):.4f}", flush=True)
    del Hg_align, Hl_align; gc.collect()

    raw_l_all, logits_l_all, t_l = extract_packets_and_logits(
        llama, tok_llama, "llama", LLAMA_LAYER, all_items, sae, feat_ids, cal_thr_l, ridge_mp=ridge_l2g, bs=24
    )

    # Also generate Llama text hints on the 1,000 test items right while Llama is in VRAM!
    # Wait: keep Llama loaded only for generating hints, then free Llama before loading Qwen!
    print(f"\n=== Stage 2B: Generating Llama-3.1-8B Text Hints (24-tok & 128-tok) on {N_ts} Test Questions ===", flush=True)
    llama_tok_l = tok_llama
    llama_tok_l.padding_side = "left"
    if llama_tok_l.pad_token_id is None:
        llama_tok_l.pad_token = llama_tok_l.eos_token

    def gen_llama_hints(max_new_toks, bs_gen=64):
        hints = []
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, N_ts, bs_gen):
                batch = test_items[i:i + bs_gen]
                prompts = []
                for it in batch:
                    opt_lines = "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(it["options"]))
                    if max_new_toks <= 32:
                        u = f"Question ({it['category']}):\n{it['question']}\n\nOptions:\n{opt_lines}\n\nIn ONE concise sentence (<=20 words), give the key fact or reasoning step and your best option letter:"
                    else:
                        u = f"Question ({it['category']}):\n{it['question']}\n\nOptions:\n{opt_lines}\n\nBriefly reason step-by-step (<=100 words) and state your best option letter:"
                    prompts.append(format_prompt_for_model(llama_tok_l, u, "llama"))
                enc = llama_tok_l(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False).to(dev)
                out_ids = llama.generate(**enc, max_new_tokens=max_new_toks, do_sample=False, pad_token_id=llama_tok_l.eos_token_id)
                in_len = enc["input_ids"].shape[1]
                for bi in range(len(batch)):
                    hints.append(llama_tok_l.decode(out_ids[bi, in_len:], skip_special_tokens=True).strip())
        el = time.time() - t0
        print(f"  Generated {N_ts} Llama hints (max_new={max_new_toks}) in {el:.1f}s ({1000*el/N_ts:.1f} ms/q)", flush=True)
        return hints, el

    hints_24, t_gen24 = gen_llama_hints(24, bs_gen=64)
    hints_128, t_gen128 = gen_llama_hints(128, bs_gen=64)
    del llama; gc.collect(); torch.cuda.empty_cache()

    # 4. Sparsify Gemma & Llama packets with SAE-IDF (fit p95 scales strictly on train split!)
    sc_g = fit_p95_scales(raw_g_all[:N_tr])
    sc_l = fit_p95_scales(raw_l_all[:N_tr])
    P_g_all = sparsify_sae_idf(raw_g_all, sc_g, idf_weights, top_m=TOP_M, use_idf=True)
    P_l_all = sparsify_sae_idf(raw_l_all, sc_l, idf_weights, top_m=TOP_M, use_idf=True)
    # Also compute packet correspondence sanity check on test
    g_ts_f = P_g_all[N_tr + N_dv:].astype(np.float32)
    l_ts_f = P_l_all[N_tr + N_dv:].astype(np.float32)
    cos_same = float((g_ts_f * l_ts_f).sum(axis=2).mean())
    perm_ts = np.roll(np.arange(N_ts), 17)
    cos_wrong = float((g_ts_f * l_ts_f[perm_ts]).sum(axis=2).mean())
    print(f"  Packet correspondence (Gemma vs Llama, SAE-IDF Mono>=3): same_cos={cos_same:.4f} vs wrong_cos={cos_wrong:.4f}", flush=True)

    # Free raw_g/raw_l
    del raw_g_all, raw_l_all; gc.collect()

    # 5. Load Qwen2.5-7B-Instruct: solo zero-shot logits + text-collab baselines!
    print(f"\n=== Stage 3: Qwen2.5-7B-Instruct Solo + Logit Ensemble + Text Collab Baselines ===", flush=True)
    qwen = AutoModelForCausalLM.from_pretrained(QWEN_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    qwen.eval()

    @torch.no_grad()
    def extract_qwen_zero_shot_logits(items_list):
        tok_qwen.padding_side = "right"
        if tok_qwen.pad_token_id is None:
            tok_qwen.pad_token = tok_qwen.eos_token
        letter_ids = torch.tensor(get_letter_token_ids(tok_qwen), device=dev, dtype=torch.long)
        lg_out = np.zeros((len(items_list), 10), dtype=np.float32)
        t0 = time.time()
        for i in range(0, len(items_list), 24):
            batch = items_list[i:i + 24]
            prompts = [format_prompt_for_model(tok_qwen, format_mcq_body(it), "qwen") for it in batch]
            enc = tok_qwen(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False).to(dev)
            out = qwen(**enc, use_cache=False)
            lens = enc["attention_mask"].sum(dim=1).tolist()
            for bi, L in enumerate(lens):
                lg = out.logits[bi, int(L) - 1, letter_ids].float().cpu().numpy()
                if len(batch[bi]["options"]) < 10:
                    lg[len(batch[bi]["options"]):] = -1e9
                lg_out[i + bi] = lg
        return lg_out, time.time() - t0

    lg_q_ts, t_q = extract_qwen_zero_shot_logits(test_items)

    # Evaluate solo zero-shot & logit ensembles on test
    lg_g_ts = logits_g_all[N_tr + N_dv:]
    lg_l_ts = logits_l_all[N_tr + N_dv:]

    def to_probs(lg):
        m = lg.max(axis=1, keepdims=True)
        e = np.exp(lg - m)
        return e / e.sum(axis=1, keepdims=True)

    met_solo_g = eval_logits_metrics(lg_g_ts, test_items)
    met_solo_l = eval_logits_metrics(lg_l_ts, test_items)
    met_solo_q = eval_logits_metrics(lg_q_ts, test_items)
    met_ens_ql = eval_logits_metrics(np.log(np.clip(0.5 * to_probs(lg_q_ts) + 0.5 * to_probs(lg_l_ts), 1e-12, 1.0)), test_items)
    met_ens_qlg = eval_logits_metrics(np.log(np.clip((to_probs(lg_q_ts) + to_probs(lg_l_ts) + to_probs(lg_g_ts)) / 3.0, 1e-12, 1.0)), test_items)

    c_q = np.array(met_solo_q["correct"])
    c_l = np.array(met_solo_l["correct"])
    c_g = np.array(met_solo_g["correct"])
    oracle_ql = float(((c_q + c_l) > 0).mean())
    oracle_qlg = float(((c_q + c_l + c_g) > 0).mean())
    llama_rescues_qwen = int(((c_q == 0) & (c_l == 1)).sum())
    gemma_rescues_qwen = int(((c_q == 0) & (c_g == 1)).sum())
    print(f"  SOLO ZERO-SHOT: Qwen={met_solo_q['acc']:.4f} | Llama={met_solo_l['acc']:.4f} | Gemma={met_solo_g['acc']:.4f}", flush=True)
    print(f"  LOGIT ENSEMBLE: Q+L={met_ens_ql['acc']:.4f} | Q+L+G={met_ens_qlg['acc']:.4f} | ORACLE Q∪L={oracle_ql:.4f} (+{llama_rescues_qwen} rescues) | Q∪L∪G={oracle_qlg:.4f}", flush=True)

    # Score Qwen zero-shot reading Llama's 24-tok and 128-tok text hints
    def eval_qwen_with_hints(hints_list, gen_el, label):
        tok_qwen.padding_side = "right"
        if tok_qwen.pad_token_id is None:
            tok_qwen.pad_token = tok_qwen.eos_token
        letter_ids = torch.tensor(get_letter_token_ids(tok_qwen), device=dev, dtype=torch.long)
        lg_out = np.zeros((N_ts, 10), dtype=np.float32)
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, N_ts, 24):
                batch = test_items[i:i + 24]
                prompts = [format_prompt_for_model(tok_qwen, format_mcq_body(batch[j], extra_hint=hints_list[i + j]), "qwen") for j in range(len(batch))]
                enc = tok_qwen(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640, add_special_tokens=False).to(dev)
                out = qwen(**enc, use_cache=False)
                lens = enc["attention_mask"].sum(dim=1).tolist()
                for bi, L in enumerate(lens):
                    lg = out.logits[bi, int(L) - 1, letter_ids].float().cpu().numpy()
                    if len(batch[bi]["options"]) < 10:
                        lg[len(batch[bi]["options"]):] = -1e9
                    lg_out[i + bi] = lg
        q_el = time.time() - t0
        m = eval_logits_metrics(lg_out, test_items)
        m["gen_time_s"] = round(gen_el, 1)
        m["total_time_s"] = round(gen_el + q_el, 1)
        m["ms_per_item"] = round(1000.0 * (gen_el + q_el) / N_ts, 1)
        print(f"  TEXT COLLAB ({label}): acc={m['acc']:.4f} nll={m['nll']:.4f} latency={m['ms_per_item']:.1f} ms/q (gen={gen_el:.1f}s)", flush=True)
        return m

    met_text24 = eval_qwen_with_hints(hints_24, t_gen24, "Llama_24tok->Qwen")
    met_text128 = eval_qwen_with_hints(hints_128, t_gen128, "Llama_128tok->Qwen")

    # 6. Attach LoRA to Qwen and run all 4 controlled training arms!
    print(f"\n=== Stage 4: Training Controlled Qwen2.5-7B MoM-Neuralese Readers ({args.epochs} epochs each) ===", flush=True)
    for p in qwen.parameters():
        p.requires_grad = False
    attach_qwen_lora(qwen, r=16, alpha=32)

    P_g_tr, P_g_dv, P_g_ts = P_g_all[:N_tr], P_g_all[N_tr:N_tr + N_dv], P_g_all[N_tr + N_dv:]
    P_l_tr, P_l_dv, P_l_ts = P_l_all[:N_tr], P_l_all[N_tr:N_tr + N_dv], P_l_all[N_tr + N_dv:]
    P_g_ts_shuf = P_g_ts[perm_ts]
    P_l_ts_shuf = P_l_ts[perm_ts]

    # Arm 1: Solo_Qwen_LoRA (no packets — isolates pure task adaptation!)
    res_solo_lora, lg_solo_lora = train_and_eval_qwen_reader(
        {}, qwen, tok_qwen, train_items, dev_items, test_items,
        None, None, {"Solo_Qwen_LoRA": None},
        use_packets=False, epochs=args.epochs, tag="Arm1_Solo_LoRA",
    )

    # Arm 2: MoM_GemmaTrained -> Zero-Shot Unseen Llama Teammate!
    P_avg_ts = (0.5 * P_g_ts.astype(np.float32) + 0.5 * P_l_ts.astype(np.float32)).astype(np.float16)
    res_gemma_tr, lg_gemma_tr = train_and_eval_qwen_reader(
        {}, qwen, tok_qwen, train_items, dev_items, test_items,
        P_g_tr, P_g_dv, {
            "Gemma_InDist": P_g_ts,
            "Llama_ZeroShot": P_l_ts,
            "DualAvg_ZeroShot": P_avg_ts,
            "Llama_Shuffled_Audit": P_l_ts_shuf,
            "Zeroed_Packet": np.zeros_like(P_l_ts),
        },
        use_packets=True, n_senders=1, epochs=args.epochs, tag="Arm2_GemmaTrained_ZeroShotLlama",
    )

    # Arm 3: MoM_LlamaNative (Llama -> Qwen)
    res_llama_tr, lg_llama_tr = train_and_eval_qwen_reader(
        {}, qwen, tok_qwen, train_items, dev_items, test_items,
        P_l_tr, P_l_dv, {
            "Llama_InDist": P_l_ts,
            "Gemma_ZeroShot": P_g_ts,
            "Llama_Shuffled_Audit": P_l_ts_shuf,
            "Zeroed_Packet": np.zeros_like(P_l_ts),
        },
        use_packets=True, n_senders=1, epochs=args.epochs, tag="Arm3_LlamaNative",
    )

    # Arm 4: MoM_Dual_Team (16 slots = [Llama_8, Gemma_8]!)
    P_dual_tr = np.concatenate([P_l_tr, P_g_tr], axis=1)
    P_dual_dv = np.concatenate([P_l_dv, P_g_dv], axis=1)
    res_dual, lg_dual = train_and_eval_qwen_reader(
        {}, qwen, tok_qwen, train_items, dev_items, test_items,
        P_dual_tr, P_dual_dv, {
            "Dual_Both": np.concatenate([P_l_ts, P_g_ts], axis=1),
            "Dual_OnlyLlama": np.concatenate([P_l_ts, P_g_ts_shuf], axis=1),
            "Dual_OnlyGemma": np.concatenate([P_l_ts_shuf, P_g_ts], axis=1),
            "Dual_BothShuffled": np.concatenate([P_l_ts_shuf, P_g_ts_shuf], axis=1),
        },
        use_packets=True, n_senders=2, epochs=args.epochs, tag="Arm4_Dual_Team",
    )

    # 7. Paired Bootstrap Tests + Interpretable Flip Analysis!
    def boot_diff(a_corr, b_corr):
        a = np.array(a_corr, dtype=float)
        b = np.array(b_corr, dtype=float)
        res = paired_bootstrap(a - b)
        return {"diff": round(float(res["mean"]), 4), "ci95": [round(float(res["ci_lo"]), 4), round(float(res["ci_hi"]), 4)], "p": round(float(res["p_two"]), 5)}

    c_solo_lora = res_solo_lora["arms"]["Solo_Qwen_LoRA"]["correct"]
    c_zs_llama = res_gemma_tr["arms"]["Llama_ZeroShot"]["correct"]
    c_zs_shuf = res_gemma_tr["arms"]["Llama_Shuffled_Audit"]["correct"]
    c_ln_llama = res_llama_tr["arms"]["Llama_InDist"]["correct"]
    c_ln_shuf = res_llama_tr["arms"]["Llama_Shuffled_Audit"]["correct"]
    c_dual_both = res_dual["arms"]["Dual_Both"]["correct"]
    c_dual_shuf = res_dual["arms"]["Dual_BothShuffled"]["correct"]

    stats_summary = {
        "Llama_ZeroShot_vs_Shuffled": boot_diff(c_zs_llama, c_zs_shuf),
        "Llama_ZeroShot_vs_SoloLoRA": boot_diff(c_zs_llama, c_solo_lora),
        "Llama_Native_vs_Shuffled": boot_diff(c_ln_llama, c_ln_shuf),
        "Llama_Native_vs_SoloLoRA": boot_diff(c_ln_llama, c_solo_lora),
        "Dual_Both_vs_BothShuffled": boot_diff(c_dual_both, c_dual_shuf),
        "Dual_Both_vs_SoloLoRA": boot_diff(c_dual_both, c_solo_lora),
        "Dual_Both_vs_LogitEnsQL": boot_diff(c_dual_both, met_ens_ql["correct"]),
        "Dual_Both_vs_Text24": boot_diff(c_dual_both, met_text24["correct"]),
        "Dual_Both_vs_Text128": boot_diff(c_dual_both, met_text128["correct"]),
    }

    # Interpretable flip spotlight: questions where Solo_Qwen_LoRA was WRONG and Dual_Both was RIGHT
    flips = []
    for idx in range(N_ts):
        if c_solo_lora[idx] == 0 and c_dual_both[idx] == 1:
            # Top 6 universal concepts firing in Llama's decision slot (Slot 7)
            s7 = P_l_ts[idx, NUM_SLOTS - 1].astype(np.float32)
            top_j = np.argsort(s7)[-6:][::-1]
            top_concepts = [
                {"fid": int(feat_ids[j]), "val": round(float(s7[j]), 3), **meta_compact[str(int(feat_ids[j]))]}
                for j in top_j if s7[j] > 0
            ]
            flips.append({
                "idx": idx,
                "category": test_items[idx]["category"],
                "question": test_items[idx]["question"][:180],
                "gold": test_items[idx]["answer_letter"],
                "solo_lora_pred": LETTERS[int(lg_solo_lora["Solo_Qwen_LoRA"][idx].argmax())],
                "dual_pred": LETTERS[int(lg_dual["Dual_Both"][idx].argmax())],
                "llama_solo_right": bool(c_l[idx]),
                "top_llama_concepts_slot7": top_concepts,
            })

    # Per-category accuracy breakdown
    by_cat = {}
    for cat in sorted(set(it["category"] for it in test_items)):
        m = [i for i, it in enumerate(test_items) if it["category"] == cat]
        by_cat[cat] = {
            "n": len(m),
            "solo_qwen": round(float(np.mean([met_solo_q["correct"][i] for i in m])), 4),
            "solo_llama": round(float(np.mean([met_solo_l["correct"][i] for i in m])), 4),
            "solo_lora": round(float(np.mean([c_solo_lora[i] for i in m])), 4),
            "dual_both": round(float(np.mean([c_dual_both[i] for i in m])), 4),
            "dual_shuf": round(float(np.mean([c_dual_shuf[i] for i in m])), 4),
            "text_128": round(float(np.mean([met_text128["correct"][i] for i in m])), 4),
        }

    # Strip bulky per-item correct lists before saving final summary
    def slim(d):
        return {k: v for k, v in d.items() if k != "correct"}

    final = {
        "benchmark": "TIGER-Lab/MMLU-Pro (10-way hard reasoning)",
        "splits": {"train": N_tr, "dev": N_dv, "test": N_ts},
        "vocabulary": {"mask": "pruned_m3_SAE_IDF", "n_features": int(len(feat_ids)), "num_slots_per_sender": NUM_SLOTS, "top_m": TOP_M},
        "packet_correspondence": {"same_cos": round(cos_same, 4), "wrong_cos": round(cos_wrong, 4)},
        "helper_prefill_ms_per_q": {"gemma": round(1000.0 * t_g / len(all_items), 1), "llama": round(1000.0 * t_l / len(all_items), 1)},
        "baselines": {
            "Solo_Gemma_ZeroShot": slim(met_solo_g),
            "Solo_Llama_ZeroShot": slim(met_solo_l),
            "Solo_Qwen_ZeroShot": slim(met_solo_q),
            "Logit_Ensemble_QL": slim(met_ens_ql),
            "Logit_Ensemble_QLG": slim(met_ens_qlg),
            "Oracle_QL": round(oracle_ql, 4),
            "Oracle_QLG": round(oracle_qlg, 4),
            "Text_Llama24_to_Qwen": slim(met_text24),
            "Text_Llama128_to_Qwen": slim(met_text128),
        },
        "trained_arms": {
            "Arm1_Solo_Qwen_LoRA": {k: (slim(v) if k == "Solo_Qwen_LoRA" else v) for k, v in res_solo_lora["arms"].items()},
            "Arm2_GemmaTrained_ZeroShotLlama": {k: slim(v) for k, v in res_gemma_tr["arms"].items()},
            "Arm3_LlamaNative": {k: slim(v) for k, v in res_llama_tr["arms"].items()},
            "Arm4_Dual_Team": {k: slim(v) for k, v in res_dual["arms"].items()},
        },
        "paired_bootstrap_tests": stats_summary,
        "by_category": by_cat,
        "n_flips_solo_wrong_to_dual_right": len(flips),
        "sample_flips": flips[:25],
        "elapsed_total_s": round(time.time() - t_global, 1),
    }
    out_p = wd / "mom_shared_mmlupro_results.json"
    out_p.write_text(json.dumps(final, indent=2))
    print("\n=== FINAL SUMMARY (Track A: MMLU-Pro MoM-Neuralese) ===", flush=True)
    print(json.dumps({k: v for k, v in final.items() if k not in ("by_category", "sample_flips")}, indent=2), flush=True)
    print(f"Saved {out_p} in {time.time() - t_global:.1f}s", flush=True)


if __name__ == "__main__":
    main()
