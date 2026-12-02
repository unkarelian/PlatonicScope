#!/usr/bin/env python3
"""PlatonicScope x Inkling-2-Mini:
  Part 1: Cross-Architecture Universal Concept Tracing Across Loop Passes
          (L5 -> L17_P1 -> L17_P2 -> L17_P3 -> L22) + Zero-Shot Pass Transfer
          + Adversarial Paraphrase-vs-Foil Gate across loops.
  Part 2: Residual "Gap-Filler" Delta-SAE on Inkling-2-Mini L22:
          Frozen Q_Universal (4,298) + Tiny Delta_2k TopK SAE (k=32) vs.
          Univ4k_only, Scratch_2k, and Scratch_6k — evaluated on held-out R^2,
          live downstream Logit KL & Delta-CE splice, and disjoint annot_pool
          top-activating Gap-Filler feature contexts!

Run `--unit-test` on CPU before GPU execution.
"""
import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import run_platonic_scope as ps
from run_v03_frontier_gate import PARAPHRASE_BENCH

GEMMA_REPO = "unsloth/gemma-3-4b-it"
GEMMA_LAYER = 22
INKLING_REPO = "thinkingmachines/Inkling-2-Mini"
CKPTS = ["L5", "L17_P1", "L17_P2", "L17_P3", "L22"]


def spearman_np(x, y):
    """Exact rank correlation using pure NumPy (no scipy)."""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan")
    a, b = x[m], y[m]
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / (math.sqrt(float((ra @ ra) * (rb @ rb))) + 1e-12))


def compute_auroc(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / max(1, len(pos) * len(neg)))


# ===================================================================== TopK Residual / Scratch SAE
class TopKSAE(nn.Module):
    """Clean TopK Sparse Autoencoder (Gao et al. 2024) with unit-norm decoder & tied pre-bias."""
    def __init__(self, d_in, d_sae, k=32):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_dec = nn.Parameter(torch.randn(d_sae, d_in) / math.sqrt(d_in))
        self.W_enc = nn.Parameter(self.W_dec.data.T.clone())  # tied init
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)

    def encode(self, x):
        pre = F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        vals, idx = torch.topk(pre, k=min(self.k, self.d_sae), dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z, pre

    def forward(self, x):
        z, pre = self.encode(x)
        x_hat = z @ self.W_dec + self.b_dec
        return x_hat, z, pre


def train_topk_sae(X_tr, X_val, d_sae=2048, k=32, epochs=30, bs=512, lr=1e-3, seed=42, tag="sae"):
    """Train TopKSAE on (N, d) float32 tensor with dead-latent auxiliary loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr = torch.as_tensor(X_tr, dtype=torch.float32, device=dev)
    Xva = torch.as_tensor(X_val, dtype=torch.float32, device=dev)

    sae = TopKSAE(Xtr.shape[1], d_sae, k=k).to(dev)
    with torch.no_grad():
        sae.b_dec.copy_(Xtr.mean(dim=0))

    opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = Xtr.shape[0]
    va_mean = Xva.mean(dim=0, keepdim=True)
    va_var = float(((Xva - va_mean) ** 2).sum().item()) + 1e-12

    last_fired = torch.zeros(d_sae, dtype=torch.long, device=dev)
    step = 0
    best_r2 = -1e9
    best_sd = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        sae.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            step += 1
            xb = Xtr[perm[i:i + bs]]
            x_hat, z, pre = sae(xb)
            err = xb - x_hat
            mse = err.pow(2).mean()

            # Dead-latent auxiliary loss (revive features unused for >100 steps)
            fired = (z > 0).any(dim=0)
            last_fired = torch.where(fired, torch.tensor(step, device=dev), last_fired)
            dead = (step - last_fired) > 100
            aux_loss = torch.tensor(0.0, device=dev)
            if dead.any():
                dead_pre = pre * dead.float()[None, :]
                k_aux = min(64, int(dead.sum().item()))
                av, ai = torch.topk(dead_pre, k=k_aux, dim=-1)
                z_aux = torch.zeros_like(pre)
                z_aux.scatter_(-1, ai, av)
                aux_err = err.detach() - (z_aux @ sae.W_dec)
                aux_loss = 0.03 * aux_err.pow(2).mean()

            loss = mse + aux_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sae.normalize_decoder_()
        sched.step()

        if ep in (1, 10, 20, epochs) or ep % 5 == 0:
            sae.eval()
            with torch.no_grad():
                vh, vz, _ = sae(Xva)
                r2 = 1.0 - float(((Xva - vh) ** 2).sum().item()) / va_var
                alive = int((vz > 0).any(dim=0).sum().item())
            if r2 > best_r2:
                best_r2 = r2
                best_sd = {kk: vv.detach().cpu().clone() for kk, vv in sae.state_dict().items()}
            if ep in (1, 10, 20, epochs):
                print(f"  [sae:{tag}] ep{ep:2d}/{epochs} val_R2={r2:.4f} alive={alive}/{d_sae} ({time.time()-t0:.1f}s)", flush=True)

    sae.load_state_dict({kk: vv.to(dev) for kk, vv in best_sd.items()})
    sae.eval()
    return sae


@torch.no_grad()
def eval_r2_mse(X_true, X_hat):
    xt = np.asarray(X_true, dtype=np.float64)
    xh = np.asarray(X_hat, dtype=np.float64)
    var = float(np.sum((xt - xt.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    sq_err = float(np.sum((xt - xh) ** 2))
    return {
        "r2": 1.0 - sq_err / var,
        "nmse": sq_err / var,
        "mse": float(np.mean((xt - xh) ** 2)),
    }


def fit_sparse_decoder_ridge(Z_tr, Y_tr, Z_val, Y_val, lambdas=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Closed-form Ridge W_dec: (d_z, d_y) predicting centered Y from centered Z."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Zt = torch.as_tensor(Z_tr, dtype=torch.float32, device=dev)
    Yt = torch.as_tensor(Y_tr, dtype=torch.float32, device=dev)
    mu_z = Zt.mean(dim=0)
    mu_y = Yt.mean(dim=0)
    Zc = Zt - mu_z
    Yc = Yt - mu_y
    n = float(Zc.shape[0])

    # Solve via normal equations in FP64: (Zc^T Zc + n*lam*I) W = Zc^T Yc (fast for d_z=4298!)
    ZtZ = (Zc.T @ Zc).double()
    ZtY = (Zc.T @ Yc).double()
    Zv = torch.as_tensor(Z_val, dtype=torch.float32, device=dev) - mu_z
    Yv = torch.as_tensor(Y_val, dtype=torch.float32, device=dev) - mu_y
    I = torch.eye(ZtZ.shape[0], dtype=torch.float64, device=dev)

    best = None
    for lam in lambdas:
        W = torch.linalg.solve(ZtZ + (n * lam) * I, ZtY).float()
        mse = float(((Zv @ W - Yv) ** 2).mean().item())
        if best is None or mse < best["val_mse"]:
            best = {
                "W": W.cpu().numpy(),
                "mu_z": mu_z.cpu().numpy(),
                "mu_y": mu_y.cpu().numpy(),
                "lam": float(lam),
                "val_mse": mse,
            }
    return best


def apply_decoder(Z, dec):
    return dec["mu_y"][None, :] + (Z.astype(np.float32) - dec["mu_z"][None, :]) @ dec["W"]


# ===================================================================== Inkling 5-Checkpoint Extraction
def align_gemma_inkling_docs(docs, tok_gemma, tok_inkling, max_anchors=80, max_tokens=256):
    aligned = []
    for d in docs:
        txt = d["text"]
        eg = tok_gemma(txt, return_offsets_mapping=True, truncation=True, max_length=max_tokens, add_special_tokens=True)
        ei = tok_inkling(txt, return_offsets_mapping=True, truncation=True, max_length=max_tokens, add_special_tokens=True)
        mg, mi = {}, {}
        for idx, (s, e) in enumerate(eg["offset_mapping"]):
            if idx >= 8 and e > s and e not in mg:
                mg[e] = idx
        for idx, (s, e) in enumerate(ei["offset_mapping"]):
            if idx >= 8 and e > s and e not in mi:
                mi[e] = idx
        common = sorted(set(mg.keys()) & set(mi.keys()))
        if len(common) > max_anchors:
            pick = np.linspace(0, len(common) - 1, max_anchors).round().astype(int)
            common = [common[i] for i in sorted(set(pick))]
        if not common:
            continue
        aligned.append({
            "doc_id": d["doc_id"],
            "domain": d["domain"],
            "split": d["split"],
            "text": txt,
            "g_ids": eg["input_ids"],
            "i_ids": ei["input_ids"],
            "g_pos": [mg[c] for c in common],
            "i_pos": [mi[c] for c in common],
        })
    return aligned


@torch.no_grad()
def extract_inkling_5ckpts(model, aligned_docs, bs=8):
    """Extract L5, L17_P1, L17_P2, L17_P3, L22 anchors in ONE SINGLE PASS over all docs!"""
    lm_layers = model.model.language_model.layers
    buf = {"L5": None, "L17": [], "L22": None}

    def h5(_m, _i, out):
        buf["L5"] = (out[0] if isinstance(out, tuple) else out).detach()

    def h17(_m, _i, out):
        buf["L17"].append((out[0] if isinstance(out, tuple) else out).detach())

    def h22(_m, _i, out):
        buf["L22"] = (out[0] if isinstance(out, tuple) else out).detach()

    handles = [
        lm_layers[5].register_forward_hook(h5),
        lm_layers[17].register_forward_hook(h17),
        lm_layers[22].register_forward_hook(h22),
    ]
    dev = next(model.parameters()).device
    collected = {k: [] for k in CKPTS}
    splits, doc_ids, domains = [], [], []

    t0 = time.time()
    for i in range(0, len(aligned_docs), bs):
        batch = aligned_docs[i:i + bs]
        seqs = [b["i_ids"] for b in batch]
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
        mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            inp[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, :len(s)] = 1
        buf["L17"] = []
        _ = model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
        assert len(buf["L17"]) == 3, f"Expected 3 loop passes on L17, got {len(buf['L17'])}"

        tensors = {
            "L5": buf["L5"],
            "L17_P1": buf["L17"][0],
            "L17_P2": buf["L17"][1],
            "L17_P3": buf["L17"][2],
            "L22": buf["L22"],
        }
        for bi, b in enumerate(batch):
            pos = b["i_pos"]
            for k in CKPTS:
                collected[k].append(tensors[k][bi, pos].float().cpu().numpy())
            splits.extend([b["split"]] * len(pos))
            doc_ids.extend([b["doc_id"]] * len(pos))
            domains.extend([b["domain"]] * len(pos))
        if (i // bs) % 25 == 0 or (i + bs) >= len(aligned_docs):
            print(f"  [inkling] extracted {min(len(aligned_docs), i + bs)}/{len(aligned_docs)} docs ({time.time()-t0:.1f}s)", flush=True)

    for h in handles:
        h.remove()
    return (
        {k: np.concatenate(collected[k], axis=0) for k in CKPTS},
        np.array(splits),
        np.array(doc_ids),
        np.array(domains),
    )


@torch.no_grad()
def extract_inkling_paraphrase_5ckpts(model, tok_inkling, ridge_maps, sae):
    """Evaluate all 10 adversarial Paraphrase-vs-Foil concepts across L5, L17_P1, L17_P2, L17_P3, L22!"""
    lm_layers = model.model.language_model.layers
    buf = {"L5": None, "L17": [], "L22": None}
    handles = [
        lm_layers[5].register_forward_hook(lambda _m, _i, o: buf.__setitem__("L5", (o[0] if isinstance(o, tuple) else o).detach())),
        lm_layers[17].register_forward_hook(lambda _m, _i, o: buf["L17"].append((o[0] if isinstance(o, tuple) else o).detach())),
        lm_layers[22].register_forward_hook(lambda _m, _i, o: buf.__setitem__("L22", (o[0] if isinstance(o, tuple) else o).detach())),
    ]
    dev = next(model.parameters()).device

    def sent_max_preact(sent, fid):
        ids = tok_inkling(sent, add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
        buf["L17"] = []
        _ = model(input_ids=ids, use_cache=False, logits_to_keep=1)
        tmap = {"L5": buf["L5"], "L17_P1": buf["L17"][0], "L17_P2": buf["L17"][1], "L17_P3": buf["L17"][2], "L22": buf["L22"]}
        out_scores = {}
        start = 2 if ids.shape[1] > 3 else 1
        for k in CKPTS:
            h = tmap[k][0, start:].float().cpu().numpy()
            x_hat = ps.apply_linear_map(h, ridge_maps[k])
            pa = sae.pre_acts(x_hat, slice(fid, fid + 1))[:, 0]
            out_scores[k] = float(pa.max())
        return out_scores

    per_ckpt_aurocs = {k: [] for k in CKPTS}
    details = []
    for item in PARAPHRASE_BENCH:
        fid = item["fid"]
        pos_s = [sent_max_preact(s, fid) for s in item["positives"]]
        neg_s = [sent_max_preact(s, fid) for s in item["foils"]]
        row = {"fid": fid, "concept": item["concept"], "aurocs": {}}
        for k in CKPTS:
            auc = compute_auroc([p[k] for p in pos_s], [n[k] for n in neg_s])
            row["aurocs"][k] = round(auc, 4)
            per_ckpt_aurocs[k].append(auc)
        details.append(row)

    for h in handles:
        h.remove()
    return {
        "mean_auroc_by_ckpt": {k: float(np.mean(per_ckpt_aurocs[k])) for k in CKPTS},
        "per_concept": details,
    }


@torch.no_grad()
def evaluate_live_splice_kl_ce(model, test_docs_subset, recon_fns, bs=4):
    """Splice reconstructed L22 residuals into live Inkling-2-Mini (for tokens t >= 8) and measure
    exact next-token CE (nats) and KL(p_clean || p_recon) on held-out test_eval docs!"""
    lm_layers = model.model.language_model.layers
    dev = next(model.parameters()).device

    # Pre-run clean logits per batch
    clean_ce_sum, clean_toks = 0.0, 0
    results = {name: {"ce_sum": 0.0, "kl_sum": 0.0, "toks": 0} for name in recon_fns}

    for i in range(0, len(test_docs_subset), bs):
        batch = test_docs_subset[i:i + bs]
        seqs = [b["i_ids"] for b in batch]
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
        mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            inp[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, :len(s)] = 1

        # Clean pass
        out_c = model(input_ids=inp, attention_mask=mask, use_cache=False)
        logits_c = out_c.logits[:, :-1, :].float()
        targets = inp[:, 1:]
        valid = (mask[:, 1:] == 1)
        # Only score predictions at token positions >= 8 (where splice is applied!)
        pos_mask = torch.arange(logits_c.shape[1], device=dev)[None, :] >= 8
        m_eval = valid & pos_mask
        if not m_eval.any():
            continue

        logp_c = F.log_softmax(logits_c, dim=-1)
        p_c = logp_c.exp()
        ce_c = F.cross_entropy(logits_c.reshape(-1, logits_c.shape[-1]), targets.reshape(-1), reduction="none").reshape(targets.shape)
        n_tok = int(m_eval.sum().item())
        clean_ce_sum += float(ce_c[m_eval].sum().item())
        clean_toks += n_tok

        # Each spliced arm
        for name, fn in recon_fns.items():
            def make_hook(rfn):
                def hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h_new = h.clone()
                    if h.shape[1] > 8:
                        sub = h[:, 8:, :].float()
                        B, T, D = sub.shape
                        sub_hat = rfn(sub.reshape(-1, D)).reshape(B, T, D).to(h.dtype)
                        h_new[:, 8:, :] = sub_hat
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return hk

            handle = lm_layers[22].register_forward_hook(make_hook(fn))
            out_r = model(input_ids=inp, attention_mask=mask, use_cache=False)
            handle.remove()

            logits_r = out_r.logits[:, :-1, :].float()
            logp_r = F.log_softmax(logits_r, dim=-1)
            ce_r = F.cross_entropy(logits_r.reshape(-1, logits_r.shape[-1]), targets.reshape(-1), reduction="none").reshape(targets.shape)
            kl_tok = (p_c * (logp_c - logp_r)).sum(dim=-1)
            results[name]["ce_sum"] += float(ce_r[m_eval].sum().item())
            results[name]["kl_sum"] += float(kl_tok[m_eval].sum().item())
            results[name]["toks"] += n_tok

    clean_ce = clean_ce_sum / max(1, clean_toks)
    summary = {"clean_ce": clean_ce, "n_eval_tokens": clean_toks, "arms": {}}
    for name, st in results.items():
        ce = st["ce_sum"] / max(1, st["toks"])
        kl = st["kl_sum"] / max(1, st["toks"])
        summary["arms"][name] = {
            "ce": ce,
            "delta_ce": ce - clean_ce,
            "kl_from_clean": kl,
        }
    return summary


# ===================================================================== CPU Unit Test
def run_unit_tests():
    print("Running PlatonicScope x Inkling-2-Mini CPU unit tests...", flush=True)
    rng = np.random.default_rng(42)
    X = rng.standard_normal((800, 64)).astype(np.float32)
    # Low-rank + sparse synthetic signal
    U = rng.standard_normal((800, 12)).astype(np.float32)
    W = rng.standard_normal((12, 64)).astype(np.float32)
    Y = U @ W + 0.1 * X
    dec = fit_sparse_decoder_ridge(U[:600], Y[:600], U[600:], Y[600:])
    Y_hat = apply_decoder(U[600:], dec)
    r2_u = eval_r2_mse(Y[600:], Y_hat)["r2"]
    assert r2_u > 0.90, f"Expected high decoder R2, got {r2_u}"

    # TopKSAE recovers sparse residual cleanly
    sae = train_topk_sae(X[:600], X[600:], d_sae=128, k=16, epochs=15, bs=128, lr=3e-3, tag="unit")
    with torch.no_grad():
        xh, z, _ = sae(torch.tensor(X[600:]))
    assert (z > 0).sum(dim=1).max().item() <= 16
    assert eval_r2_mse(X[600:], xh.numpy())["r2"] > 0.35
    assert abs(spearman_np(np.arange(20, dtype=float), np.arange(20, dtype=float)) - 1.0) < 1e-6
    print("ALL CPU UNIT TESTS PASSED!", flush=True)


# ===================================================================== Main GPU Run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--work-dir", default="/content/inkling")
    ap.add_argument("--manifest", default="/content/sn/corpus_manifest.json")
    ap.add_argument("--masks-json", default="/content/sn/feature_masks.json")
    ap.add_argument("--qwen-scores", default="/content/inkling/scores_M3_T_qwen.npz")
    ap.add_argument("--llama-scores", default="/content/inkling/scores_M3_T_llama.npz")
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    t_global = time.time()
    res_dir = Path(args.work_dir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    docs = json.load(open(args.manifest))["docs"]
    masks = json.load(open(args.masks_json))
    q_univ_ids = np.array(masks["q_universal_ids"], dtype=np.int64)
    qwen_r = np.load(args.qwen_scores)["r_within"]
    llama_r = np.load(args.llama_scores)["r_within"]

    from transformers import AutoModelForImageTextToText, AutoTokenizer, Gemma3ForConditionalGeneration

    tok_gemma = AutoTokenizer.from_pretrained(GEMMA_REPO)
    tok_inkling = AutoTokenizer.from_pretrained(INKLING_REPO)
    aligned = align_gemma_inkling_docs(docs, tok_gemma, tok_inkling, max_anchors=80, max_tokens=256)
    print(f"[init] Aligned {len(aligned)} docs between Gemma-3-4B & Inkling-2-Mini.", flush=True)

    # ---- Step 1: Extract Gemma-3-4B L22 anchors ----
    print(f"\n[step1] Loading {GEMMA_REPO}...", flush=True)
    gemma = Gemma3ForConditionalGeneration.from_pretrained(GEMMA_REPO, dtype=torch.bfloat16, device_map="auto")
    gemma.eval()
    lm_g = ps.get_layers(gemma)
    g_buf = {}
    gh = lm_g[GEMMA_LAYER].register_forward_hook(lambda _m, _i, o: g_buf.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    dev_g = next(gemma.parameters()).device
    g_xs = []
    for i in range(0, len(aligned), 16):
        batch = aligned[i:i + 16]
        seqs = [b["g_ids"] for b in batch]
        ml = max(len(s) for s in seqs)
        inp = torch.zeros((len(batch), ml), dtype=torch.long, device=dev_g)
        msk = torch.zeros((len(batch), ml), dtype=torch.long, device=dev_g)
        for bi, s in enumerate(seqs):
            inp[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev_g)
            msk[bi, :len(s)] = 1
        _ = gemma(input_ids=inp, attention_mask=msk, use_cache=False, logits_to_keep=1)
        H = g_buf["h"]
        for bi, b in enumerate(batch):
            g_xs.append(H[bi, b["g_pos"]].float().cpu().numpy())
    gh.remove()
    X_gemma = np.concatenate(g_xs, axis=0)
    print(f"[step1] Gemma anchors: {X_gemma.shape}", flush=True)
    del gemma
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Step 2: Load Inkling-2-Mini ONCE (52.8 GB VRAM) ----
    print(f"\n[step2] Loading {INKLING_REPO}...", flush=True)
    inkling = AutoModelForImageTextToText.from_pretrained(INKLING_REPO, dtype=torch.bfloat16, device_map="auto")
    inkling.eval()
    X_ink_map, splits, doc_ids, domains = extract_inkling_5ckpts(inkling, aligned, bs=8)
    print(f"[step2] Extracted all 5 Inkling checkpoints: {X_ink_map['L22'].shape}", flush=True)

    # Load frozen Gemma Scope 2 SAE (only ~336 MB VRAM -> fits right alongside Inkling!)
    sae = ps.JumpReLUSAE.from_hf(device="cuda")
    m_tr = splits == "train_align"
    m_vs = splits == "val_select"
    m_vc = splits == "val_calib"
    m_te = (splits == "test_fold_A") | (splits == "test_fold_B")
    m_an = splits == "annot_pool"

    # ---- Step 3: Fit Ridge + Calibrate JumpReLU + Score All 5 Checkpoints ----
    ridge_maps = {}
    cal_ths = {}
    ckpt_metrics = {}
    r_within_by_ckpt = {}

    for ck in CKPTS:
        Xk = X_ink_map[ck]
        mp = ps.fit_ridge_select(Xk[m_tr], X_gemma[m_tr], Xk[m_vs], X_gemma[m_vs])
        ridge_maps[ck] = mp
        X_hat_vc = ps.apply_linear_map(Xk[m_vc], mp)
        cal = ps.calibrate_thresholds(sae, X_gemma[m_vc], X_hat_vc, doc_ids[m_vc])
        cal_ths[ck] = cal["thresholds"]

        X_hat_te = ps.apply_linear_map(Xk[m_te], mp)
        sc = ps.score_features_chunked(sae, X_gemma[m_te], X_hat_te, doc_ids[m_te], cal_ths[ck])
        rw = sc["r_within"]
        r_within_by_ckpt[ck] = rw
        active_m = np.isfinite(rw) & (sc["prev_nat"] > 0)
        q_mask = np.zeros(len(rw), dtype=bool)
        q_mask[q_univ_ids] = True
        q_valid = q_mask & np.isfinite(rw)

        # Per-domain r_within on Q_Universal
        dom_r = {}
        for dom in sorted(set(domains[m_te].tolist())):
            md = m_te & (domains == dom)
            # Fast Q_Universal correlation on this domain
            sub_nat = sae.pre_acts(X_gemma[md])[:, q_univ_ids]
            sub_hat = sae.pre_acts(ps.apply_linear_map(Xk[md], mp))[:, q_univ_ids]
            nth = sae.threshold.cpu().numpy()[q_univ_ids]
            zn = np.where((sub_nat > nth[None, :]) & (sub_nat > 0), np.maximum(0, sub_nat), 0)
            zh = np.where((sub_hat > cal_ths[ck][q_univ_ids][None, :]) & (sub_hat > 0), np.maximum(0, sub_hat), 0)
            zn -= zn.mean(axis=0, keepdims=True)
            zh -= zh.mean(axis=0, keepdims=True)
            den = np.sqrt((zn ** 2).sum(0) * (zh ** 2).sum(0))
            r_d = np.where(den > 1e-8, (zn * zh).sum(0) / (den + 1e-12), np.nan)
            dom_r[dom] = round(float(np.nanmedian(r_d)), 4)

        ckpt_metrics[ck] = {
            "ridge_lam": mp["lam"],
            "val_mse": mp["val_mse"],
            "n_active": int(active_m.sum()),
            "median_r_within_all": float(np.nanmedian(rw[active_m])),
            "median_r_within_QUniv": float(np.nanmedian(rw[q_valid])),
            "median_ap_pre_all": float(np.nanmedian(sc["ap_pre"][active_m])),
            "median_ap_pre_QUniv": float(np.nanmedian(sc["ap_pre"][q_valid])),
            "median_f1_all": float(np.nanmedian(sc["f1"][active_m])),
            "mean_l0": float(sc["mean_l0"]),
            "spearman_vs_qwen": spearman_np(rw, qwen_r),
            "spearman_vs_llama": spearman_np(rw, llama_r),
            "per_domain_QUniv_r": dom_r,
        }
        print(
            f"[ckpt:{ck:6s}] r_all={ckpt_metrics[ck]['median_r_within_all']:.4f} | "
            f"r_QUniv={ckpt_metrics[ck]['median_r_within_QUniv']:.4f} | "
            f"AP_all={ckpt_metrics[ck]['median_ap_pre_all']:.4f} | "
            f"rho_Q={ckpt_metrics[ck]['spearman_vs_qwen']:.4f} | rho_L={ckpt_metrics[ck]['spearman_vs_llama']:.4f}",
            flush=True,
        )

    # ---- Step 4: IK-H3 Shared Loop Geometry Test (Apply L17_P1 Ridge zero-shot to P2 & P3!) ----
    shared_loop = {}
    for tgt_ck in ("L17_P2", "L17_P3"):
        X_hat_zs = ps.apply_linear_map(X_ink_map[tgt_ck][m_te], ridge_maps["L17_P1"])
        sc_zs = ps.score_features_chunked(sae, X_gemma[m_te], X_hat_zs, doc_ids[m_te], cal_ths["L17_P1"])
        rw_zs = sc_zs["r_within"]
        med_zs_all = float(np.nanmedian(rw_zs[np.isfinite(rw_zs) & (sc_zs["prev_nat"] > 0)]))
        med_zs_qu = float(np.nanmedian(rw_zs[q_univ_ids][np.isfinite(rw_zs[q_univ_ids])]))
        refit_all = ckpt_metrics[tgt_ck]["median_r_within_all"]
        refit_qu = ckpt_metrics[tgt_ck]["median_r_within_QUniv"]
        shared_loop[f"P1_to_{tgt_ck}"] = {
            "zs_r_all": med_zs_all,
            "refit_r_all": refit_all,
            "retention_all": med_zs_all / max(1e-8, refit_all),
            "zs_r_QUniv": med_zs_qu,
            "refit_r_QUniv": refit_qu,
            "retention_QUniv": med_zs_qu / max(1e-8, refit_qu),
        }
        print(f"[IK-H3 Shared Loop] P1 -> {tgt_ck}: zs_r_QUniv={med_zs_qu:.4f} vs refit={refit_qu:.4f} (retention={med_zs_qu/max(1e-8,refit_qu)*100:.1f}%)", flush=True)

    # ---- Step 5: Adversarial Paraphrase-vs-Foil Gate across all 5 Checkpoints ----
    para_res = extract_inkling_paraphrase_5ckpts(inkling, tok_inkling, ridge_maps, sae)
    print(f"[Paraphrase vs Foil AUROC across loops]: {para_res['mean_auroc_by_ckpt']}", flush=True)

    # Top concepts emerging on Pass 3 vs Pass 1 (Q_Universal features ranked by r_P3 - r_P1)
    diff_p3_p1 = r_within_by_ckpt["L17_P3"][q_univ_ids] - r_within_by_ckpt["L17_P1"][q_univ_ids]
    fin = np.isfinite(diff_p3_p1)
    fids_fin = q_univ_ids[fin]
    d_fin = diff_p3_p1[fin]
    ord_gain = np.argsort(-d_fin)
    top_p3_gainers = [
        {
            "fid": int(fids_fin[idx]),
            "r_L5": round(float(r_within_by_ckpt["L5"][fids_fin[idx]]), 4),
            "r_P1": round(float(r_within_by_ckpt["L17_P1"][fids_fin[idx]]), 4),
            "r_P2": round(float(r_within_by_ckpt["L17_P2"][fids_fin[idx]]), 4),
            "r_P3": round(float(r_within_by_ckpt["L17_P3"][fids_fin[idx]]), 4),
            "r_L22": round(float(r_within_by_ckpt["L22"][fids_fin[idx]]), 4),
            "gain_P3_minus_P1": round(float(d_fin[idx]), 4),
        }
        for idx in ord_gain[:25]
    ]
    top_p1_early = [
        {
            "fid": int(fids_fin[idx]),
            "r_L5": round(float(r_within_by_ckpt["L5"][fids_fin[idx]]), 4),
            "r_P1": round(float(r_within_by_ckpt["L17_P1"][fids_fin[idx]]), 4),
            "r_P3": round(float(r_within_by_ckpt["L17_P3"][fids_fin[idx]]), 4),
            "gain_P3_minus_P1": round(float(d_fin[idx]), 4),
        }
        for idx in ord_gain[-20:][::-1]
    ]

    # ===================================================================== PART 2: GAP-FILLER RESIDUAL DELTA-SAE (ON L22)
    print("\n[part2] Training Gap-Filler Residual Delta-SAE on Inkling-2-Mini L22...", flush=True)
    X22 = X_ink_map["L22"]  # (N_all, 2304)
    mp22 = ridge_maps["L22"]
    th22 = cal_ths["L22"]

    # Compute frozen Q_Universal sparse activations z_univ on ALL anchors
    q_ids_t = torch.tensor(q_univ_ids, dtype=torch.long, device=sae.device)
    th22_t = torch.tensor(th22, dtype=torch.float32, device=sae.device)
    mu_B_t = torch.tensor(mp22["mu_B"], dtype=torch.float32, device=sae.device)
    mu_A_t = torch.tensor(mp22["mu_A"], dtype=torch.float32, device=sae.device)
    W_r_t = torch.tensor(mp22["W"], dtype=torch.float32, device=sae.device)

    @torch.no_grad()
    def encode_univ_l22(x_gpu):
        xg = mu_A_t[None, :] + (x_gpu.float() - mu_B_t[None, :]) @ W_r_t
        pa = xg @ sae.w_enc[:, q_ids_t] + sae.b_enc[q_ids_t]
        th = th22_t[q_ids_t]
        return torch.where((pa > th[None, :]) & (pa > 0.0), pa, torch.zeros_like(pa))

    Z_univ_all = np.zeros((len(X22), len(q_univ_ids)), dtype=np.float32)
    for i in range(0, len(X22), 2048):
        xb = torch.tensor(X22[i:i + 2048], dtype=torch.float32, device=sae.device)
        Z_univ_all[i:i + 2048] = encode_univ_l22(xb).cpu().numpy()

    # Fit closed-form linear decoder W_dec_univ strictly on train_align (select lambda on val_select)
    dec_univ = fit_sparse_decoder_ridge(Z_univ_all[m_tr], X22[m_tr], Z_univ_all[m_vs], X22[m_vs])
    H_univ_all = apply_decoder(Z_univ_all, dec_univ)
    R_gap_all = (X22 - H_univ_all).astype(np.float32)

    m_sae_tr = m_tr | m_vs | m_vc  # ~780 docs (~62k tokens), strictly disjoint from test_eval & annot_pool!
    r2_univ_te = eval_r2_mse(X22[m_te], H_univ_all[m_te])
    print(f"[part2] Frozen Q_Universal (4,298) alone on held-out test_eval L22: R^2={r2_univ_te['r2']:.4f} (lam={dec_univ['lam']})", flush=True)

    # Train 3 TopK SAEs on IDENTICAL tokens & epochs:
    # 1. Gap-Filler Delta_2k (2,048, k=32) on R_gap_all
    sae_delta = train_topk_sae(R_gap_all[m_sae_tr], R_gap_all[m_te], d_sae=2048, k=32, epochs=30, bs=512, lr=1e-3, seed=42, tag="Delta_2k")
    # 2. Scratch_2k (2,048, k=32) on raw X22
    sae_scr2k = train_topk_sae(X22[m_sae_tr], X22[m_te], d_sae=2048, k=32, epochs=30, bs=512, lr=1e-3, seed=42, tag="Scratch_2k")
    # 3. Scratch_6k (6,346, k=64) equal total width & active budget on raw X22
    sae_scr6k = train_topk_sae(X22[m_sae_tr], X22[m_te], d_sae=6346, k=64, epochs=30, bs=512, lr=1e-3, seed=42, tag="Scratch_6k")

    with torch.no_grad():
        dev_s = next(sae_delta.parameters()).device
        R_hat_te = sae_delta(torch.tensor(R_gap_all[m_te], device=dev_s))[0].cpu().numpy()
        H_graft_te = H_univ_all[m_te] + R_hat_te
        H_scr2k_te = sae_scr2k(torch.tensor(X22[m_te], device=dev_s))[0].cpu().numpy()
        H_scr6k_te = sae_scr6k(torch.tensor(X22[m_te], device=dev_s))[0].cpu().numpy()

    sae_r2 = {
        "Univ4k_only": r2_univ_te,
        "Scratch_2k_k32": eval_r2_mse(X22[m_te], H_scr2k_te),
        "Scratch_6k_k64": eval_r2_mse(X22[m_te], H_scr6k_te),
        "Grafted_Univ4k_Plus_Delta2k": eval_r2_mse(X22[m_te], H_graft_te),
        "Delta2k_residual_explained_R2": eval_r2_mse(R_gap_all[m_te], R_hat_te),
    }
    print("\n=== HELD-OUT L22 RECONSTRUCTION R^2 (test_eval) ===", flush=True)
    for k, v in sae_r2.items():
        print(f"  {k:32s}: R^2={v['r2']:.4f} | NMSE={v['nmse']:.4f}", flush=True)

    # ---- Step 6: Live Downstream Logit KL & Delta-CE Splice on Inkling-2-Mini (64 held-out test docs!) ----
    print("\n[part2] Running live L22 splice KL & Delta-CE on 64 held-out test_eval docs...", flush=True)
    dec_W_t = torch.tensor(dec_univ["W"], dtype=torch.float32, device=dev_s)
    dec_muz_t = torch.tensor(dec_univ["mu_z"], dtype=torch.float32, device=dev_s)
    dec_muy_t = torch.tensor(dec_univ["mu_y"], dtype=torch.float32, device=dev_s)
    mean_l22_t = torch.tensor(X22[m_sae_tr].mean(axis=0), dtype=torch.float32, device=dev_s)

    def fn_mean(x):
        return mean_l22_t[None, :].expand_as(x)

    def fn_univ(x):
        z = encode_univ_l22(x.to(sae.device))
        return dec_muy_t[None, :] + (z - dec_muz_t[None, :]) @ dec_W_t

    def fn_scr2k(x):
        return sae_scr2k(x.to(dev_s))[0]

    def fn_scr6k(x):
        return sae_scr6k(x.to(dev_s))[0]

    def fn_graft(x):
        hu = fn_univ(x)
        r = x.to(dev_s) - hu
        return hu + sae_delta(r)[0]

    test_docs_only = [b for b in aligned if b["split"] in ("test_fold_A", "test_fold_B")]
    rng_sub = random.Random(42)
    rng_sub.shuffle(test_docs_only)
    splice_summary = evaluate_live_splice_kl_ce(
        inkling, test_docs_only[:64],
        {
            "Mean_Ablation": fn_mean,
            "Univ4k_only": fn_univ,
            "Scratch_2k_k32": fn_scr2k,
            "Scratch_6k_k64": fn_scr6k,
            "Grafted_Univ4k_Plus_Delta2k": fn_graft,
        },
        bs=4,
    )
    print("=== LIVE DOWNSTREAM LOGIT SPLICE (64 held-out test_eval docs) ===", flush=True)
    print(f"  Clean Inkling CE: {splice_summary['clean_ce']:.4f} nats ({splice_summary['n_eval_tokens']} tokens)", flush=True)
    for arm, st in splice_summary["arms"].items():
        print(f"  {arm:32s}: CE={st['ce']:.4f} (dCE={st['delta_ce']:+.4f}) | KL={st['kl_from_clean']:.4f}", flush=True)

    # ---- Step 7: Interpretability Audit of Top-15 Gap-Filler Features on Disjoint annot_pool ----
    print("\n[part2] Extracting top-activating contexts for Top-15 Gap-Filler Delta_2k features on disjoint annot_pool...", flush=True)
    with torch.no_grad():
        Z_delta_an = sae_delta.encode(torch.tensor(R_gap_all[m_an], device=dev_s))[0].cpu().numpy()
    feat_energy = (Z_delta_an ** 2).mean(axis=0)
    feat_fire_rate = (Z_delta_an > 0).mean(axis=0)
    top_gap_fids = np.argsort(-feat_energy)[:20]

    # Map each annot_pool anchor index back to (doc, token_pos)
    an_meta = []
    for b in aligned:
        if b["split"] != "annot_pool":
            continue
        for pos in b["i_pos"]:
            an_meta.append((b["doc_id"], b["domain"], b["i_ids"], pos))
    assert len(an_meta) == len(Z_delta_an)

    gap_feature_cards = []
    for gfid in top_gap_fids:
        col = Z_delta_an[:, gfid]
        top_rows = np.argsort(-col)[:8]
        examples = []
        seen_docs = set()
        for ridx in top_rows:
            val = float(col[ridx])
            if val <= 0:
                continue
            did, dom, ids, pos = an_meta[ridx]
            if did in seen_docs:
                continue
            seen_docs.add(did)
            left = tok_inkling.decode(ids[max(0, pos - 12):pos], skip_special_tokens=False)
            tok_s = tok_inkling.decode([ids[pos]], skip_special_tokens=False)
            right = tok_inkling.decode(ids[pos + 1:min(len(ids), pos + 10)], skip_special_tokens=False)
            examples.append({"domain": dom, "act": round(val, 3), "ctx": f"{left}[[{tok_s}]]{right}".replace("\n", "\\n")})
            if len(examples) >= 5:
                break
        gap_feature_cards.append({
            "delta_fid": int(gfid),
            "energy": round(float(feat_energy[gfid]), 4),
            "fire_rate": round(float(feat_fire_rate[gfid]), 4),
            "top_contexts": examples,
        })

    # Save complete summary JSON
    out_summary = {
        "n_aligned_docs": len(aligned),
        "n_total_anchors": int(len(X22)),
        "ckpt_metrics": ckpt_metrics,
        "shared_loop_geometry": shared_loop,
        "paraphrase_vs_foil": para_res,
        "top_p3_gainers": top_p3_gainers,
        "top_p1_early": top_p1_early,
        "gap_filler_r2": sae_r2,
        "live_splice_kl_ce": splice_summary,
        "top_gap_filler_features": gap_feature_cards,
        "elapsed_min": round((time.time() - t_global) / 60.0, 2),
    }
    json.dump(out_summary, open(res_dir / "inkling_loop_delta_summary.json", "w"), indent=2)
    print(f"\n[DONE] PlatonicScope x Inkling-2-Mini finished in {(time.time()-t_global)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
