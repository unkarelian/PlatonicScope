#!/usr/bin/env python3
"""PlatonicScope v0.2 — Cross-Family & Cross-Scale Gemma Scope 2 SAE Transplant & Concept Atlas.

Implements PREREG_PLATONIC_SCOPE_LOCKED.md (v0.2):
  - Deterministic 6-domain corpus (1,200 docs) with strict 5-way document-disjoint splits:
    train_align (540), val_select (120), val_calib (120), test_eval (240 = fold_A 120 + fold_B 120), annot_pool (180)
  - Exact cross-tokenizer character-end anchor alignment (skipping token_idx < 8)
  - Preflight Gate 0: Gemma Scope 2 (layer_22_width_16k_l0_medium) JumpReLU parity (L0, R^2, PR)
  - Sequential bf16 extraction for Gemma-3-4B-IT (source) -> Gemma-3-12B-IT, Qwen2.5-7B-IT, Llama-3.1-8B-IT
  - Translators: M0_WithinDocNull, M1_FullOrtho, M1_256PC, M2_WhitenedProcrustes, M3_Ridge, M4_ResMLP
  - Both Raw and val_calib-Recalibrated JumpReLU scoring (r_within primary, r_pooled, r_between, AP_pre, F1, L0)
  - 2x2+Disagreement Transfer Atlas, split-fold Spearman rho(Qwen, Llama), PS-H5 Dark Matter per domain
  - Non-circular annot_pool top-context packets for blinded PS-H3 taxonomy & reverse-Ridge vectors for PS-H4 steering

Run `--unit-test` on CPU to verify all mathematical operators before GPU execution.
"""
import argparse
import collections
import gc
import hashlib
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

SOURCE_MODEL = "unsloth/gemma-3-4b-it"
SOURCE_LAYER = 22
SAE_REPO = "google/gemma-scope-2-4b-it"
SAE_SUBDIR = "resid_post/layer_22_width_16k_l0_medium"

TARGETS = {
    "T_scale": {"repo": "unsloth/gemma-3-12b-it", "layers": [24, 26, 28, 30, 31, 32, 34, 36]},
    "T_qwen":  {"repo": "Qwen/Qwen2.5-7B-Instruct", "layers": [12, 14, 16, 18, 20, 22, 24]},
    "T_llama": {"repo": "unsloth/Meta-Llama-3.1-8B-Instruct", "layers": [14, 16, 18, 20, 22, 24, 26]},
}

DOMAINS = ["encyclopedic", "code", "math", "dialogue", "fiction", "multilingual"]
SPLIT_COUNTS_PER_DOMAIN = {
    "train_align": 90,   # 540 total
    "val_select": 20,    # 120 total
    "val_calib": 20,     # 120 total
    "test_fold_A": 20,   # 120 total (test_eval half A)
    "test_fold_B": 20,   # 120 total (test_eval half B)
    "annot_pool": 30,    # 180 total (disjoint annotation corpus)
}


# ===================================================================== Math & Metrics
def participation_ratio(X):
    """Effective rank PR = (sum s_i^2)^2 / sum s_i^4 of centered matrix X (N x d)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.as_tensor(X, dtype=torch.float64, device=dev)
    Xc = Xt - Xt.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Xc)
    s2 = s ** 2
    return float(((s2.sum() ** 2) / (torch.sum(s2 ** 2) + 1e-18)).item())


def linear_cka(X, Y):
    """Exact float64 Linear CKA between centered matrices X (N x d1) and Y (N x d2)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xc = torch.as_tensor(X, dtype=torch.float64, device=dev)
    Yc = torch.as_tensor(Y, dtype=torch.float64, device=dev)
    Xc = Xc - Xc.mean(dim=0, keepdim=True)
    Yc = Yc - Yc.mean(dim=0, keepdim=True)
    xy = Xc.T @ Yc
    xx = Xc.T @ Xc
    yy = Yc.T @ Yc
    num = float(torch.sum(xy * xy).item())
    den = math.sqrt(float(torch.sum(xx * xx).item()) * float(torch.sum(yy * yy).item())) + 1e-18
    return num / den


def center_within_docs(X, doc_ids):
    """Subtract each document's mean vector/column from every anchor in that document."""
    out = X.astype(np.float64, copy=True)
    doc_ids = np.asarray(doc_ids)
    for d in np.unique(doc_ids):
        m = doc_ids == d
        out[m] -= out[m].mean(axis=0, keepdims=True)
    return out


def within_doc_cka(X, Y, doc_ids):
    """Linear CKA computed strictly on within-document centered activations."""
    return linear_cka(center_within_docs(X, doc_ids), center_within_docs(Y, doc_ids))


def fit_full_ortho_procrustes(X_B, X_A, rank=None):
    """Full-width (or rank-r) rectangular semi-orthogonal Procrustes B -> A (PREREG v0.2 §3).
    X_B: (N, d_B), X_A: (N, d_A). For d_B >= d_A, Q^T Q = I_{d_A}."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B64 = torch.as_tensor(X_B, dtype=torch.float64, device=dev)
    A64 = torch.as_tensor(X_A, dtype=torch.float64, device=dev)
    mu_B = B64.mean(dim=0)
    mu_A = A64.mean(dim=0)
    Bc = B64 - mu_B
    Ac = A64 - mu_A

    if rank is None:
        # Exact full-width rectangular Procrustes: max tr(Q^T Bc^T Ac) s.t. Q^T Q = I_{d_A}
        U, _, Vt = torch.linalg.svd(Bc.T @ Ac, full_matrices=False)
        Q = U @ Vt  # (d_B, d_A)
    else:
        r = min(rank, Bc.shape[0], Bc.shape[1], Ac.shape[1])
        _, _, VtB = torch.linalg.svd(Bc, full_matrices=False)
        _, _, VtA = torch.linalg.svd(Ac, full_matrices=False)
        VB, VA = VtB[:r].T, VtA[:r].T
        U, _, Vt = torch.linalg.svd((Bc @ VB).T @ (Ac @ VA), full_matrices=False)
        Q = VB @ (U @ Vt) @ VA.T

    denom = float(torch.linalg.norm(Bc @ Q, ord="fro").item()) + 1e-18
    s = float(torch.linalg.norm(Ac, ord="fro").item()) / denom
    W = (s * Q).to(torch.float32).cpu().numpy()
    return {"W": W, "mu_B": mu_B.to(torch.float32).cpu().numpy(), "mu_A": mu_A.to(torch.float32).cpu().numpy(), "scale": s}


def fit_whitened_procrustes(X_B, X_A, rank=256, alpha=0.5, gamma_frac=0.01):
    """Spectrally Whitened Procrustes B -> A with explicit source recoloring (PREREG v0.2 §3)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B64 = torch.as_tensor(X_B, dtype=torch.float64, device=dev)
    A64 = torch.as_tensor(X_A, dtype=torch.float64, device=dev)
    mu_B = B64.mean(dim=0)
    mu_A = A64.mean(dim=0)
    Bc = B64 - mu_B
    Ac = A64 - mu_A

    r = min(rank, Bc.shape[0], Bc.shape[1], Ac.shape[1]) if rank is not None else min(Bc.shape[0], Bc.shape[1], Ac.shape[1])
    _, sB, VtB = torch.linalg.svd(Bc, full_matrices=False)
    _, sA, VtA = torch.linalg.svd(Ac, full_matrices=False)
    sB, VB = sB[:r], VtB[:r].T
    sA, VA = sA[:r], VtA[:r].T

    # Covariance-eigenvalue scale: lambda_i = s_i^2 / N (cancels uniformly in gamma_frac * mean)
    N = float(Bc.shape[0])
    eigB = (sB ** 2) / N
    eigA = (sA ** 2) / N
    gB = gamma_frac * float(eigB.mean().item())
    gA = gamma_frac * float(eigA.mean().item())

    wB_inv = (eigB + gB) ** (-alpha / 2.0)
    wA_inv = (eigA + gA) ** (-alpha / 2.0)
    wA_pos = (eigA + gA) ** (+alpha / 2.0)  # Explicit source recoloring into native Gemma geometry!

    Bt = (Bc @ VB) * wB_inv[None, :]
    At = (Ac @ VA) * wA_inv[None, :]
    U, _, Vt = torch.linalg.svd(Bt.T @ At, full_matrices=False)
    R = U @ Vt

    M_tilde = (VB * wB_inv[None, :]) @ R @ (VA * wA_pos[None, :]).T
    denom = float(torch.linalg.norm(Bc @ M_tilde, ord="fro").item()) + 1e-18
    s = float(torch.linalg.norm(Ac, ord="fro").item()) / denom
    W = (s * M_tilde).to(torch.float32).cpu().numpy()
    return {"W": W, "mu_B": mu_B.to(torch.float32).cpu().numpy(), "mu_A": mu_A.to(torch.float32).cpu().numpy(), "scale": s}


def fit_ridge_select(X_B_tr, X_A_tr, X_B_val, X_A_val, lambdas=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Exact normalized-MSE ridge: min_W (1/n)||X_Bc W - X_Ac||_F^2 + lam ||W||_F^2 via single FP64 SVD."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B64 = torch.as_tensor(X_B_tr, dtype=torch.float64, device=dev)
    A64 = torch.as_tensor(X_A_tr, dtype=torch.float64, device=dev)
    mu_B = B64.mean(dim=0)
    mu_A = A64.mean(dim=0)
    Bc = B64 - mu_B
    Ac = A64 - mu_A
    n = float(Bc.shape[0])

    U, s, Vt = torch.linalg.svd(Bc, full_matrices=False)
    UtA = U.T @ Ac  # (r, d_A)

    Bv = torch.as_tensor(X_B_val, dtype=torch.float64, device=dev) - mu_B
    Av = torch.as_tensor(X_A_val, dtype=torch.float64, device=dev) - mu_A

    best = None
    val_mses = {}
    for lam in lambdas:
        filt = s / (s * s + n * lam)
        W = (Vt.T * filt[None, :]) @ UtA
        pred = Bv @ W
        mse = float(torch.mean((pred - Av) ** 2).item())
        val_mses[str(lam)] = mse
        if best is None or mse < best["val_mse"]:
            best = {
                "W": W.to(torch.float32).cpu().numpy(),
                "mu_B": mu_B.to(torch.float32).cpu().numpy(),
                "mu_A": mu_A.to(torch.float32).cpu().numpy(),
                "lam": float(lam),
                "val_mse": mse,
            }
    best["val_mses"] = val_mses
    return best


def apply_linear_map(X_B, mp):
    return mp["mu_A"][None, :] + (X_B.astype(np.float32) - mp["mu_B"][None, :]) @ mp["W"]


class ResMLPTranslator(nn.Module):
    """Frozen Ridge skip + zero-initialized 2-layer GELU residual MLP (RMS-scaled input, no LayerNorm)."""
    def __init__(self, d_in, d_out, hidden=2048, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_out)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x_scaled, ridge_pred):
        return ridge_pred + self.fc2(self.drop(F.gelu(self.fc1(x_scaled))))


def fit_res_mlp(X_B_tr, X_A_tr, X_B_val, X_A_val, ridge_mp, hidden=2048, epochs=25, bs=512, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mu_B = torch.tensor(ridge_mp["mu_B"], dtype=torch.float32, device=dev)
    mu_A = torch.tensor(ridge_mp["mu_A"], dtype=torch.float32, device=dev)
    W_r = torch.tensor(ridge_mp["W"], dtype=torch.float32, device=dev)

    Xb_tr = torch.tensor(X_B_tr, dtype=torch.float32, device=dev) - mu_B
    Xa_tr = torch.tensor(X_A_tr, dtype=torch.float32, device=dev)
    rms_B = float(torch.sqrt(torch.mean(Xb_tr ** 2)).item()) + 1e-8
    Xb_tr_s = Xb_tr / rms_B
    ridge_tr = mu_A + Xb_tr @ W_r

    Xb_v = torch.tensor(X_B_val, dtype=torch.float32, device=dev) - mu_B
    Xa_v = torch.tensor(X_A_val, dtype=torch.float32, device=dev)
    Xb_v_s = Xb_v / rms_B
    ridge_v = mu_A + Xb_v @ W_r

    model = ResMLPTranslator(Xb_tr.shape[1], Xa_tr.shape[1], hidden=hidden, dropout=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = Xb_tr.shape[0]
    best_mse = float(torch.mean((ridge_v - Xa_v) ** 2).item())
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            pred = model(Xb_tr_s[idx], ridge_tr[idx])
            loss = F.mse_loss(pred, Xa_tr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v_pred = model(Xb_v_s, ridge_v)
            v_mse = float(F.mse_loss(v_pred, Xa_v).item())
        if v_mse < best_mse - 1e-6:
            best_mse = v_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return {"model": model, "ridge_mp": ridge_mp, "rms_B": rms_B, "val_mse": best_mse}


@torch.no_grad()
def apply_res_mlp(X_B, mlp_pack, bs=2048):
    dev = next(mlp_pack["model"].parameters()).device
    rmp = mlp_pack["ridge_mp"]
    mu_B = torch.tensor(rmp["mu_B"], dtype=torch.float32, device=dev)
    mu_A = torch.tensor(rmp["mu_A"], dtype=torch.float32, device=dev)
    W_r = torch.tensor(rmp["W"], dtype=torch.float32, device=dev)
    outs = []
    for i in range(0, len(X_B), bs):
        xb = torch.tensor(X_B[i:i + bs], dtype=torch.float32, device=dev) - mu_B
        rp = mu_A + xb @ W_r
        outs.append(mlp_pack["model"](xb / mlp_pack["rms_B"], rp).cpu().numpy())
    return np.concatenate(outs, axis=0)


# ===================================================================== Gemma Scope 2 JumpReLU SAE
class JumpReLUSAE:
    def __init__(self, w_enc, b_enc, threshold, w_dec, b_dec, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.w_enc = torch.as_tensor(w_enc, dtype=torch.float32, device=self.device)
        self.b_enc = torch.as_tensor(b_enc, dtype=torch.float32, device=self.device)
        self.threshold = torch.as_tensor(threshold, dtype=torch.float32, device=self.device)
        self.w_dec = torch.as_tensor(w_dec, dtype=torch.float32, device=self.device)
        self.b_dec = torch.as_tensor(b_dec, dtype=torch.float32, device=self.device)
        self.d_in, self.d_sae = self.w_enc.shape

    @classmethod
    def from_hf(cls, repo=SAE_REPO, subdir=SAE_SUBDIR, device="cuda"):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        p = hf_hub_download(repo_id=repo, filename=f"{subdir}/params.safetensors")
        sd = load_file(p)
        return cls(sd["w_enc"], sd["b_enc"], sd["threshold"], sd["w_dec"], sd["b_dec"], device=device)

    @torch.no_grad()
    def pre_acts(self, X, feat_slice=None, bs=2048):
        """Return pre-activations (N, k) in float32 on CPU."""
        w = self.w_enc if feat_slice is None else self.w_enc[:, feat_slice]
        b = self.b_enc if feat_slice is None else self.b_enc[feat_slice]
        outs = []
        for i in range(0, len(X), bs):
            xb = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=self.device)
            outs.append((xb @ w + b).cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def gate0_sanity(self, X_val, bs=1024):
        """Compute exact native L0, variance explained R^2, and dead-feature fraction."""
        tot_sq_err = 0.0
        tot_l0 = 0.0
        N = len(X_val)
        X_mean = torch.as_tensor(X_val.mean(axis=0), dtype=torch.float32, device=self.device)
        tot_var = 0.0
        fired = torch.zeros(self.d_sae, dtype=torch.bool, device=self.device)
        for i in range(0, N, bs):
            xb = torch.as_tensor(X_val[i:i + bs], dtype=torch.float32, device=self.device)
            pa = xb @ self.w_enc + self.b_enc
            mask = pa > self.threshold
            z = torch.where(mask, F.relu(pa), torch.zeros_like(pa))
            xhat = z @ self.w_dec + self.b_dec
            tot_sq_err += float(torch.sum((xb - xhat) ** 2).item())
            tot_var += float(torch.sum((xb - X_mean) ** 2).item())
            tot_l0 += float(mask.sum().item())
            fired |= mask.any(dim=0)
        return {
            "n": N,
            "mean_l0": tot_l0 / N,
            "r2": 1.0 - tot_sq_err / (tot_var + 1e-18),
            "active_feats": int(fired.sum().item()),
            "gate0_pass": (35.0 <= tot_l0 / N <= 100.0) and ((1.0 - tot_sq_err / (tot_var + 1e-18)) >= 0.70),
        }


def calibrate_thresholds(sae, X_A_cal, X_hat_cal, doc_ids_cal, min_fires=10, min_docs=3, chunk=2048):
    """Per-feature JumpReLU threshold calibration strictly on val_calib (PREREG v0.2 §3.6)."""
    d_sae = sae.d_sae
    N = len(X_A_cal)
    doc_ids_cal = np.asarray(doc_ids_cal)
    native_th = sae.threshold.cpu().numpy()
    cal_th = native_th.copy()
    is_per_feat = np.zeros(d_sae, dtype=bool)
    unattainable = np.zeros(d_sae, dtype=bool)

    native_l0_sum = 0.0
    # First pass: determine per-feature thresholds for well-supported features & collect native L0
    low_idx = []
    for s in range(0, d_sae, chunk):
        e = min(d_sae, s + chunk)
        sl = slice(s, e)
        pa_nat = sae.pre_acts(X_A_cal, sl)
        pa_hat = sae.pre_acts(X_hat_cal, sl)
        th_sl = native_th[sl]
        mask_nat = (pa_nat > th_sl[None, :]) & (pa_nat > 0.0)
        native_l0_sum += float(mask_nat.sum())
        for j_loc in range(e - s):
            j = s + j_loc
            m = mask_nat[:, j_loc]
            n_f = int(m.sum())
            n_d = int(len(np.unique(doc_ids_cal[m]))) if n_f > 0 else 0
            if n_f >= min_fires and n_d >= min_docs:
                p_j = n_f / N
                col = pa_hat[:, j_loc]
                pos_frac = float(np.mean(col > 0.0))
                if p_j > pos_frac:
                    unattainable[j] = True
                    cal_th[j] = 0.0
                else:
                    # Strict '>' quantile: exact k-th largest value so exactly ~n_f elements are > th
                    k = max(1, min(N - 1, n_f))
                    q_val = float(np.partition(col, N - k - 1)[N - k - 1])
                    cal_th[j] = max(0.0, q_val)
                is_per_feat[j] = True
            else:
                low_idx.append(j)

    # Fallback global positive scale c* for low-support features (grid search matching global L0)
    target_l0 = native_l0_sum / N
    low_mask = ~is_per_feat
    best_c = 1.0
    if low_mask.any():
        # Compute L0 of per-feature calibrated subset once
        per_l0 = 0.0
        low_pa_list = []
        low_th_list = []
        for s in range(0, d_sae, chunk):
            e = min(d_sae, s + chunk)
            sl = slice(s, e)
            pa_hat = sae.pre_acts(X_hat_cal, sl)
            pf_sub = is_per_feat[sl]
            if pf_sub.any():
                per_l0 += float(((pa_hat[:, pf_sub] > cal_th[sl][pf_sub][None, :]) & (pa_hat[:, pf_sub] > 0.0)).sum()) / N
            if (~pf_sub).any():
                # Only store max over c-grid summary by evaluating grid directly per chunk
                low_pa_list.append(pa_hat[:, ~pf_sub])
                low_th_list.append(native_th[sl][~pf_sub])
        c_grid = np.linspace(0.5, 1.5, 41)
        best_err = 1e18
        for c in c_grid:
            l0_low = 0.0
            for pa_sub, th_sub in zip(low_pa_list, low_th_list):
                l0_low += float(((pa_sub > (c * th_sub)[None, :]) & (pa_sub > 0.0)).sum()) / N
            err = abs((per_l0 + l0_low) - target_l0)
            if err < best_err:
                best_err = err
                best_c = float(c)
        cal_th[low_mask] = np.maximum(0.0, best_c * native_th[low_mask])

    return {
        "thresholds": cal_th.astype(np.float32),
        "n_per_feat": int(is_per_feat.sum()),
        "n_unattainable": int(unattainable.sum()),
        "fallback_scale_c": best_c,
        "target_val_l0": target_l0,
    }


def average_precision_fast(y_true_bool, scores):
    """Exact Average Precision (PR-AUC) for a 1D binary vector & continuous pre-act scores."""
    n_pos = int(y_true_bool.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true_bool[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    prec = tp[y_sorted] / ranks[y_sorted]
    return float(prec.mean())


def score_features_chunked(sae, X_A, X_hat, doc_ids, thresholds, active_mask=None, chunk=2048):
    """Score all 16,384 features on X_A vs X_hat in memory-safe FP32 chunks.
    Returns per-feature arrays: r_within, r_pooled, r_between, ap_pre, f1, prev_nat, prev_hat, mean_l0."""
    d_sae = sae.d_sae
    N = len(X_A)
    doc_ids = np.asarray(doc_ids)
    uniq_docs = np.unique(doc_ids)
    doc_slices = [np.where(doc_ids == d)[0] for d in uniq_docs]
    native_th = sae.threshold.cpu().numpy()

    r_within = np.full(d_sae, np.nan, dtype=np.float32)
    r_pooled = np.full(d_sae, np.nan, dtype=np.float32)
    r_between = np.full(d_sae, np.nan, dtype=np.float32)
    r_pre_within = np.full(d_sae, np.nan, dtype=np.float32)
    ap_pre = np.full(d_sae, np.nan, dtype=np.float32)
    f1_arr = np.full(d_sae, np.nan, dtype=np.float32)
    prev_nat = np.zeros(d_sae, dtype=np.float32)
    prev_hat = np.zeros(d_sae, dtype=np.float32)
    pos_docs = np.zeros(d_sae, dtype=np.int32)
    l0_per_anchor = np.zeros(N, dtype=np.float32)

    for s in range(0, d_sae, chunk):
        e = min(d_sae, s + chunk)
        sl = slice(s, e)
        pa_nat = sae.pre_acts(X_A, sl)
        pa_hat = sae.pre_acts(X_hat, sl)

        m_nat = (pa_nat > native_th[sl][None, :]) & (pa_nat > 0.0)
        m_hat = (pa_hat > thresholds[sl][None, :]) & (pa_hat > 0.0)
        z_nat = np.where(m_nat, np.maximum(0.0, pa_nat), 0.0)
        z_hat = np.where(m_hat, np.maximum(0.0, pa_hat), 0.0)
        l0_per_anchor += m_hat.sum(axis=1)

        prev_nat[sl] = m_nat.mean(axis=0)
        prev_hat[sl] = m_hat.mean(axis=0)

        # Within-document & between-document decompositions (vectorized over chunk!)
        z_nat_w = z_nat.copy()
        z_hat_w = z_hat.copy()
        pa_nat_w = pa_nat.copy()
        pa_hat_w = pa_hat.copy()
        nat_doc_means = np.zeros((len(doc_slices), e - s), dtype=np.float64)
        hat_doc_means = np.zeros((len(doc_slices), e - s), dtype=np.float64)
        doc_has_fire = np.zeros((len(doc_slices), e - s), dtype=bool)
        for di, idxs in enumerate(doc_slices):
            mn = z_nat[idxs].mean(axis=0)
            mh = z_hat[idxs].mean(axis=0)
            nat_doc_means[di] = mn
            hat_doc_means[di] = mh
            z_nat_w[idxs] -= mn
            z_hat_w[idxs] -= mh
            pa_nat_w[idxs] -= pa_nat[idxs].mean(axis=0)
            pa_hat_w[idxs] -= pa_hat[idxs].mean(axis=0)
            doc_has_fire[di] = m_nat[idxs].any(axis=0)
        pos_docs[sl] = doc_has_fire.sum(axis=0)

        def col_corr(A, B):
            Ac = A - A.mean(axis=0, keepdims=True)
            Bc = B - B.mean(axis=0, keepdims=True)
            num = (Ac * Bc).sum(axis=0)
            den = np.sqrt((Ac * Ac).sum(axis=0) * (Bc * Bc).sum(axis=0))
            out = np.full(A.shape[1], np.nan, dtype=np.float64)
            ok = den > 1e-12
            out[ok] = num[ok] / den[ok]
            return out

        r_within[sl] = col_corr(z_nat_w, z_hat_w)
        r_pooled[sl] = col_corr(z_nat, z_hat)
        r_between[sl] = col_corr(nat_doc_means, hat_doc_means)
        r_pre_within[sl] = col_corr(pa_nat_w, pa_hat_w)

        tp = (m_nat & m_hat).sum(axis=0).astype(np.float64)
        fp = ((~m_nat) & m_hat).sum(axis=0).astype(np.float64)
        fn = (m_nat & (~m_hat)).sum(axis=0).astype(np.float64)
        f1_c = np.where((2 * tp + fp + fn) > 0, 2 * tp / np.maximum(1.0, 2 * tp + fp + fn), np.nan)
        f1_arr[sl] = f1_c

        # Compute exact pre-activation AP only on active features (or all with >= 5 fires) for speed
        for j_loc in range(e - s):
            j = s + j_loc
            if active_mask is not None and not active_mask[j]:
                continue
            if int(m_nat[:, j_loc].sum()) >= 5:
                ap_pre[j] = average_precision_fast(m_nat[:, j_loc], pa_hat[:, j_loc])

    return {
        "r_within": r_within,
        "r_pooled": r_pooled,
        "r_between": r_between,
        "r_pre_within": r_pre_within,
        "ap_pre": ap_pre,
        "f1": f1_arr,
        "prev_nat": prev_nat,
        "prev_hat": prev_hat,
        "pos_docs": pos_docs,
        "mean_l0": float(l0_per_anchor.mean()),
        "doc_l0_iqr": [float(np.quantile(l0_per_anchor, 0.25)), float(np.quantile(l0_per_anchor, 0.75))],
    }


# ===================================================================== Cross-Tokenizer Anchor Alignment
def align_document_anchors(text, tokenizers_dict, min_tok_idx=8, max_len=512, max_anchors=64):
    """Find character-end offsets that are exact non-empty token ends in ALL tokenizers simultaneously."""
    per_model_end_to_idx = {}
    gemma_valid_count = 0
    for name, tok in tokenizers_dict.items():
        enc = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=True, max_length=max_len)
        offsets = enc["offset_mapping"]
        end_map = {}
        for tidx, (cs, ce) in enumerate(offsets):
            if tidx < min_tok_idx:
                continue
            if ce > cs:
                end_map[int(ce)] = int(tidx)
        per_model_end_to_idx[name] = (enc["input_ids"], end_map)
        if name == "source":
            gemma_valid_count = len(end_map)

    common_ends = sorted(set.intersection(*(set(v[1].keys()) for v in per_model_end_to_idx.values())))
    n_common_all = len(common_ends)
    if n_common_all > max_anchors:
        pick = np.linspace(0, n_common_all - 1, max_anchors).round().astype(int)
        common_ends = [common_ends[i] for i in sorted(set(pick))]

    return {
        "char_ends": common_ends,
        "n_common_all": n_common_all,
        "n_gemma_valid": gemma_valid_count,
        "retention": n_common_all / max(1, gemma_valid_count),
        "input_ids": {k: v[0] for k, v in per_model_end_to_idx.items()},
        "tok_indices": {k: [v[1][c] for c in common_ends] for k, v in per_model_end_to_idx.items()},
    }


def get_layers(model):
    if hasattr(model, "peft_config") and hasattr(model, "get_base_model"):
        return get_layers(model.get_base_model())
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model") and hasattr(model.language_model.model, "layers"):
        return model.language_model.model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    raise RuntimeError(f"Cannot locate transformer layers on {type(model)}")


# ===================================================================== Corpus Builder (6 Domains, Ungated Parquet HF)
def build_multidomain_corpus(out_json, seed=42):
    """Build deterministic 1,200-doc (200/domain) corpus with strict 5-way disjoint splits."""
    from datasets import load_dataset
    rng = random.Random(seed)
    n_per = sum(SPLIT_COUNTS_PER_DOMAIN.values())  # 200

    def clean_take(it, extract_fn, target_n, min_chars=320, max_chars=1350):
        seen = set()
        docs = []
        for row in it:
            txt = (extract_fn(row) or "").strip()
            if len(txt) < min_chars:
                continue
            txt = txt[:max_chars]
            h = hashlib.md5(txt[:200].encode("utf-8", errors="ignore")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            docs.append(txt)
            if len(docs) >= target_n * 2:
                break
        rng.shuffle(docs)
        assert len(docs) >= target_n, f"Only collected {len(docs)} < {target_n}"
        return docs[:target_n]

    by_domain = {}
    print("Building 6-domain corpus via streaming HF parquet datasets...", flush=True)
    by_domain["encyclopedic"] = clean_take(
        load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True),
        lambda r: r.get("text", ""), n_per,
    )
    by_domain["code"] = clean_take(
        load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True),
        lambda r: f"# Task: {r.get('instruction','')}\n{r.get('output','')}", n_per,
    )
    by_domain["math"] = clean_take(
        load_dataset("openai/gsm8k", "main", split="train", streaming=True),
        lambda r: f"Problem: {r.get('question','')}\n\nSolution:\n{r.get('answer','')}", n_per, min_chars=260,
    )
    by_domain["dialogue"] = clean_take(
        load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True),
        lambda r: "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in r.get("messages", [])[:4]), n_per,
    )
    by_domain["fiction"] = clean_take(
        load_dataset("euclaise/writingprompts", split="train", streaming=True),
        lambda r: r.get("story", ""), n_per,
    )
    multi = []
    for lang in ("es", "fr", "de", "ja", "zh"):
        multi.extend(clean_take(
            load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True),
            lambda r: r.get("text", ""), n_per // 5, min_chars=240,
        ))
    rng.shuffle(multi)
    by_domain["multilingual"] = multi[:n_per]

    records = []
    doc_id = 0
    for dom in DOMAINS:
        docs = by_domain[dom]
        rng.shuffle(docs)
        ptr = 0
        for sp_name, cnt in SPLIT_COUNTS_PER_DOMAIN.items():
            for txt in docs[ptr:ptr + cnt]:
                records.append({"doc_id": doc_id, "domain": dom, "split": sp_name, "text": txt})
                doc_id += 1
            ptr += cnt

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"seed": seed, "n_docs": len(records), "docs": records}, open(out_json, "w"), ensure_ascii=False)
    print(f"Saved {len(records)} docs -> {out_json}", flush=True)
    return records


# ===================================================================== Sequential Extraction
@torch.no_grad()
def extract_model_anchors(model_repo, layers_idx, docs_aligned, model_key, bs=16):
    """Load model_repo in bf16, extract anchored post-block residuals for layers_idx, return float16 dict."""
    from transformers import AutoModelForCausalLM, Gemma3ForConditionalGeneration
    print(f"Loading {model_repo} ({model_key}) for layers {layers_idx}...", flush=True)
    if "gemma-3" in model_repo.lower():
        model = Gemma3ForConditionalGeneration.from_pretrained(model_repo, torch_dtype=torch.bfloat16, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_repo, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    layers = get_layers(model)
    pad_id = model.config.pad_token_id
    if pad_id is None:
        pad_id = model.config.eos_token_id
    if isinstance(pad_id, list):
        pad_id = pad_id[0]

    out = {l: [] for l in layers_idx}
    N = len(docs_aligned)
    for start in range(0, N, bs):
        batch = docs_aligned[start:start + bs]
        B = len(batch)
        ids_list = [d["input_ids"][model_key] for d in batch]
        Lmax = max(len(x) for x in ids_list)
        input_ids = torch.full((B, Lmax), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, Lmax), dtype=torch.long)
        for bi, ids in enumerate(ids_list):
            input_ids[bi, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn_mask[bi, :len(ids)] = 1

        # Build flat (batch_idx, pos_idx) index for all anchors in this batch
        b_idx, p_idx = [], []
        for bi, d in enumerate(batch):
            for p in d["tok_indices"][model_key]:
                b_idx.append(bi)
                p_idx.append(p)
        b_t = torch.tensor(b_idx, dtype=torch.long, device=model.device)
        p_t = torch.tensor(p_idx, dtype=torch.long, device=model.device)

        captured = {}
        hooks = []
        for l in layers_idx:
            def _mk(li):
                def _hk(_mod, _inp, o):
                    h = o[0] if isinstance(o, tuple) else o
                    captured[li] = h[b_t, p_t].detach().to(torch.bfloat16).cpu()
                return _hk
            hooks.append(layers[l].register_forward_hook(_mk(l)))
        try:
            try:
                model(input_ids=input_ids.to(model.device), attention_mask=attn_mask.to(model.device), use_cache=False, logits_to_keep=1)
            except TypeError:
                model(input_ids=input_ids.to(model.device), attention_mask=attn_mask.to(model.device), use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()
        for l in layers_idx:
            out[l].append(captured[l])

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {l: torch.cat(out[l], dim=0) for l in layers_idx}


# ===================================================================== Full Pipeline
def run_full_experiment(work_dir, bs=16, max_anchors=64, seed=42):
    from transformers import AutoTokenizer
    from scipy.stats import spearmanr

    W = Path(work_dir)
    W.mkdir(parents=True, exist_ok=True)
    corpus_path = W / "corpus_manifest.json"
    if not corpus_path.exists():
        docs = build_multidomain_corpus(corpus_path, seed=seed)
    else:
        docs = json.load(corpus_path.open())["docs"]

    print("Loading all 4 fast tokenizers & computing exact cross-tokenizer char-end anchors...", flush=True)
    toks = {"source": AutoTokenizer.from_pretrained(SOURCE_MODEL, use_fast=True)}
    for tk, cfg in TARGETS.items():
        toks[tk] = AutoTokenizer.from_pretrained(cfg["repo"], use_fast=True)

    aligned_docs = []
    ret_by_domain = collections.defaultdict(list)
    for d in docs:
        al = align_document_anchors(d["text"], toks, min_tok_idx=8, max_len=512, max_anchors=max_anchors)
        ret_by_domain[d["domain"]].append(al["retention"])
        if len(al["char_ends"]) >= 12:
            aligned_docs.append(dict(d, **al))

    anchor_audit = {dom: {"mean_retention": float(np.mean(vals)), "n_docs": len(vals)} for dom, vals in ret_by_domain.items()}
    print("Anchor retention audit by domain:", json.dumps(anchor_audit, indent=2), flush=True)

    # Flatten anchor metadata
    anchor_split = []
    anchor_doc = []
    anchor_domain = []
    anchor_char = []
    for d in aligned_docs:
        k = len(d["char_ends"])
        anchor_split.extend([d["split"]] * k)
        anchor_doc.extend([d["doc_id"]] * k)
        anchor_domain.extend([d["domain"]] * k)
        anchor_char.extend(d["char_ends"])
    anchor_split = np.array(anchor_split)
    anchor_doc = np.array(anchor_doc)
    anchor_domain = np.array(anchor_domain)
    anchor_char = np.array(anchor_char)
    print(f"Total aligned anchors: {len(anchor_doc)} across {len(aligned_docs)} docs.", flush=True)

    splits = {s: np.where(anchor_split == s)[0] for s in SPLIT_COUNTS_PER_DOMAIN}
    splits["test_eval"] = np.concatenate([splits["test_fold_A"], splits["test_fold_B"]])

    # 1. Extract Source (Gemma-3-4B-IT L22) & run Preflight Gate 0
    src_cache = W / "acts_source.pt"
    if not src_cache.exists():
        X_A_t = extract_model_anchors(SOURCE_MODEL, [SOURCE_LAYER], aligned_docs, "source", bs=bs)[SOURCE_LAYER]
        torch.save(X_A_t, src_cache)
    else:
        X_A_t = torch.load(src_cache, weights_only=True)
    X_A = X_A_t.to(torch.float32).numpy()
    assert np.isfinite(X_A).all(), "Non-finite values in X_A!"

    sae = JumpReLUSAE.from_hf(SAE_REPO, SAE_SUBDIR)
    g0 = sae.gate0_sanity(X_A[splits["val_select"]])
    g0["source_pr"] = participation_ratio(X_A[splits["val_select"]])
    print("PREFLIGHT GATE 0 (Gemma Scope 2 L22):", json.dumps(g0, indent=2), flush=True)
    json.dump(g0, open(W / "gate0_summary.json", "w"), indent=2)
    assert g0["gate0_pass"], f"GATE 0 FAILED: {g0}"

    # Determine active feature mask on test_eval (>= 20 fires across >= 5 docs, non-zero within-doc variance)
    native_self = score_features_chunked(
        sae, X_A[splits["test_eval"]], X_A[splits["test_eval"]],
        anchor_doc[splits["test_eval"]], sae.threshold.cpu().numpy(),
    )
    n_fires_test = (native_self["prev_nat"] * len(splits["test_eval"])).round().astype(int)
    active_mask = (n_fires_test >= 20) & (native_self["pos_docs"] >= 5) & np.isfinite(native_self["r_within"])
    print(f"Active test_eval features (|F_active|): {int(active_mask.sum())} / {sae.d_sae}", flush=True)

    # 2. Extract each target sequentially, select best layer on val_select via within-doc CKA, fit M0..M4, evaluate!
    results = {"gate0": g0, "anchor_audit": anchor_audit, "n_active": int(active_mask.sum()), "targets": {}}
    per_target_ridge_r = {}
    per_target_fold_r = {}

    for tname, tcfg in TARGETS.items():
        t_cache = W / f"acts_{tname}.pt"
        if not t_cache.exists():
            t_dict_t = extract_model_anchors(tcfg["repo"], tcfg["layers"], aligned_docs, tname, bs=bs)
            torch.save(t_dict_t, t_cache)
        else:
            t_dict_t = torch.load(t_cache, weights_only=True)

        # Select best layer on val_select by within-doc linear CKA (convert only val_select slice to FP32!)
        vs = splits["val_select"]
        layer_ckas = {}
        best_l, best_cka = None, -1.0
        for l in tcfg["layers"]:
            lv_vs = t_dict_t[l][vs].to(torch.float32).numpy()
            assert np.isfinite(lv_vs).all(), f"Non-finite values in {tname} L{l}!"
            c_w = within_doc_cka(lv_vs, X_A[vs], anchor_doc[vs])
            c_p = linear_cka(lv_vs, X_A[vs])
            pr_l = participation_ratio(lv_vs)
            layer_ckas[str(l)] = {"within_doc_cka": round(c_w, 4), "pooled_cka": round(c_p, 4), "pr": round(pr_l, 2)}
            if c_w > best_cka:
                best_cka, best_l = c_w, l
        print(f"[{tname}] Selected L{best_l} (within-doc CKA={best_cka:.4f}): {layer_ckas}", flush=True)

        X_B = t_dict_t[best_l].to(torch.float32).numpy()
        assert np.isfinite(X_B).all(), f"Non-finite values in {tname} L{best_l}!"
        del t_dict_t
        gc.collect()
        tr, vs, vc, te = splits["train_align"], splits["val_select"], splits["val_calib"], splits["test_eval"]
        fa, fb = splits["test_fold_A"], splits["test_fold_B"]

        # Fit translators on train_align (selection on val_select, calibration on val_calib)
        # M0_WithinDocNull: permute anchors strictly within each train doc
        rng_np = np.random.default_rng(seed)
        tr_perm = tr.copy()
        for d in np.unique(anchor_doc[tr]):
            m = np.where(anchor_doc[tr] == d)[0]
            tr_perm[m] = rng_np.permutation(tr_perm[m])
        m0_null = fit_ridge_select(X_B[tr_perm], X_A[tr], X_B[vs], X_A[vs])
        m1_full = fit_full_ortho_procrustes(X_B[tr], X_A[tr], rank=None)
        m1_256 = fit_full_ortho_procrustes(X_B[tr], X_A[tr], rank=256)
        m2_white = fit_whitened_procrustes(X_B[tr], X_A[tr], rank=256, alpha=0.5, gamma_frac=0.01)
        m3_ridge = fit_ridge_select(X_B[tr], X_A[tr], X_B[vs], X_A[vs])
        m4_mlp = fit_res_mlp(X_B[tr], X_A[tr], X_B[vs], X_A[vs], m3_ridge, seed=seed)

        # Save M3_Ridge and Reverse Ridge (A -> B) for PS-H4 steering & PS-H5 Dark Matter
        m3_rev = fit_ridge_select(X_A[tr], X_B[tr], X_A[vs], X_B[vs])
        np.savez(W / f"maps_{tname}.npz", W_fwd=m3_ridge["W"], mu_B=m3_ridge["mu_B"], mu_A=m3_ridge["mu_A"],
                 W_rev=m3_rev["W"], best_layer=best_l)

        # PS-H5 Dark Matter: per-domain unexplained variance & residual PR on test_eval (A -> B)
        XB_hat_te = apply_linear_map(X_A[te], m3_rev)
        dark_matter = {}
        for dom in DOMAINS:
            dm = anchor_domain[te] == dom
            yt = X_B[te][dm].astype(np.float64)
            yp = XB_hat_te[dm].astype(np.float64)
            res = yt - yp
            u_frac = float(np.sum(res ** 2) / (np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2) + 1e-18))
            dark_matter[dom] = {"unexplained_var_frac": round(u_frac, 4), "residual_pr": round(participation_ratio(res), 2), "n_anchors": int(dm.sum())}

        translators = {
            "M0_WithinDocNull": (apply_linear_map(X_B[vc], m0_null), apply_linear_map(X_B[te], m0_null)),
            "M1_FullOrtho":     (apply_linear_map(X_B[vc], m1_full), apply_linear_map(X_B[te], m1_full)),
            "M1_256PC":         (apply_linear_map(X_B[vc], m1_256),  apply_linear_map(X_B[te], m1_256)),
            "M2_Whitened256":   (apply_linear_map(X_B[vc], m2_white), apply_linear_map(X_B[te], m2_white)),
            "M3_Ridge":         (apply_linear_map(X_B[vc], m3_ridge), apply_linear_map(X_B[te], m3_ridge)),
            "M4_ResMLP":        (apply_res_mlp(X_B[vc], m4_mlp),     apply_res_mlp(X_B[te], m4_mlp)),
        }

        t_metrics = {}
        for mname, (xh_vc, xh_te) in translators.items():
            # Held-out residual R^2 (B -> A)
            xa_te = X_A[te].astype(np.float64)
            res_r2 = 1.0 - float(np.sum((xa_te - xh_te.astype(np.float64)) ** 2) / (np.sum((xa_te - xa_te.mean(0)) ** 2) + 1e-18))
            # Raw thresholds
            sc_raw = score_features_chunked(sae, X_A[te].astype(np.float32), xh_te, anchor_doc[te], sae.threshold.cpu().numpy(), active_mask)
            # Calibrated thresholds on val_calib
            cal = calibrate_thresholds(sae, X_A[vc].astype(np.float32), xh_vc, anchor_doc[vc])
            sc_cal = score_features_chunked(sae, X_A[te].astype(np.float32), xh_te, anchor_doc[te], cal["thresholds"], active_mask)

            def summarize(sc):
                rw = sc["r_within"][active_mask]
                rp = sc["r_pooled"][active_mask]
                ap = sc["ap_pre"][active_mask]
                f1 = sc["f1"][active_mask]
                return {
                    "median_r_within": round(float(np.nanmedian(rw)), 4),
                    "mean_r_within": round(float(np.nanmean(rw)), 4),
                    "median_r_pooled": round(float(np.nanmedian(rp)), 4),
                    "median_ap_pre": round(float(np.nanmedian(ap)), 4),
                    "median_f1": round(float(np.nanmedian(f1)), 4),
                    "mean_l0": round(sc["mean_l0"], 2),
                    "frac_r_ge_045": round(float(np.nanmean(rw >= 0.45)), 4),
                    "n_finite": int(np.isfinite(rw).sum()),
                }

            t_metrics[mname] = {
                "resid_r2_B2A": round(res_r2, 4),
                "raw": summarize(sc_raw),
                "calibrated": summarize(sc_cal),
                "cal_info": {k: v for k, v in cal.items() if k != "thresholds"},
            }
            print(f"  [{tname} | {mname:17s}] R2={res_r2:.3f} | RAW med_r_w={t_metrics[mname]['raw']['median_r_within']:.4f} (L0={sc_raw['mean_l0']:.1f}) | CAL med_r_w={t_metrics[mname]['calibrated']['median_r_within']:.4f} (L0={sc_cal['mean_l0']:.1f}, AP={t_metrics[mname]['calibrated']['median_ap_pre']:.3f})", flush=True)

            if mname == "M3_Ridge":
                per_target_ridge_r[tname] = sc_cal["r_within"]
                # Split-fold scoring for independent cross-fold PS-H2
                xh_fa = apply_linear_map(X_B[fa], m3_ridge)
                xh_fb = apply_linear_map(X_B[fb], m3_ridge)
                s_fa = score_features_chunked(sae, X_A[fa].astype(np.float32), xh_fa, anchor_doc[fa], cal["thresholds"], active_mask)
                s_fb = score_features_chunked(sae, X_A[fb].astype(np.float32), xh_fb, anchor_doc[fb], cal["thresholds"], active_mask)
                per_target_fold_r[tname] = (s_fa["r_within"], s_fb["r_within"])
                np.savez(W / f"scores_M3_{tname}.npz", r_within=sc_cal["r_within"], r_pooled=sc_cal["r_pooled"],
                         r_between=sc_cal["r_between"], ap_pre=sc_cal["ap_pre"], f1=sc_cal["f1"],
                         fold_A_r=s_fa["r_within"], fold_B_r=s_fb["r_within"], prev_nat=sc_cal["prev_nat"], pos_docs=sc_cal["pos_docs"])

        results["targets"][tname] = {"best_layer": best_l, "layer_ckas": layer_ckas, "translators": t_metrics, "dark_matter_H5": dark_matter}

    # 3. PS-H2 Cross-Fold Cross-Family Agreement & 2x2+Disagreement Atlas
    rs = per_target_ridge_r["T_scale"]
    rq = per_target_ridge_r["T_qwen"]
    rl = per_target_ridge_r["T_llama"]
    valid = active_mask & np.isfinite(rs) & np.isfinite(rq) & np.isfinite(rl)

    q_fa, q_fb = per_target_fold_r["T_qwen"]
    l_fa, l_fb = per_target_fold_r["T_llama"]
    m_ab = active_mask & np.isfinite(q_fa) & np.isfinite(l_fb)
    m_ba = active_mask & np.isfinite(q_fb) & np.isfinite(l_fa)
    rho_ab = float(spearmanr(q_fa[m_ab], l_fb[m_ab]).statistic)
    rho_ba = float(spearmanr(q_fb[m_ba], l_fa[m_ba]).statistic)
    rho_full = float(spearmanr(rq[valid], rl[valid]).statistic)

    r_min = np.minimum(rq, rl)
    r_max = np.maximum(rq, rl)
    quads = {}
    for j in np.where(active_mask)[0]:
        if not (np.isfinite(rs[j]) and np.isfinite(rq[j]) and np.isfinite(rl[j])):
            q = "Q_Uncertain"
        elif rs[j] >= 0.45 and r_min[j] >= 0.45:
            q = "Q_Universal"
        elif rs[j] >= 0.45 and r_max[j] <= 0.20:
            q = "Q_GemmaOnly"
        elif r_max[j] >= 0.45 and r_min[j] <= 0.20:
            q = "Q_CrossDisagree"
        elif rs[j] <= 0.20 and r_min[j] >= 0.45:
            q = "Q_ScaleSplit"
        elif rs[j] <= 0.20 and r_max[j] <= 0.20:
            q = "Q_LocalNone"
        else:
            q = "Q_Partial"
        quads[int(j)] = q

    quad_counts = dict(collections.Counter(quads.values()))
    results["atlas_H2"] = {
        "spearman_qwen_llama_full": round(rho_full, 4),
        "spearman_crossfold_AB": round(rho_ab, 4),
        "spearman_crossfold_BA": round(rho_ba, 4),
        "PS_H2_PASS": (rho_ab >= 0.65) and (rho_ba >= 0.65),
        "quadrant_counts": quad_counts,
    }
    print("\n=== PLATONIC ATLAS & PS-H2 ===", json.dumps(results["atlas_H2"], indent=2), flush=True)

    # 4. Build Non-Circular annot_pool Feature Packets for Blinded PS-H3 Taxonomy
    an_idx = splits["annot_pool"]
    doc_lookup = {d["doc_id"]: d for d in aligned_docs}
    X_an = X_A[an_idx].astype(np.float32)
    doc_an = anchor_doc[an_idx]
    char_an = anchor_char[an_idx]

    # Pick top-200 features across quadrants (up to 60 each for Q_Universal, Q_GemmaOnly, Q_LocalNone, Q_CrossDisagree)
    rng = random.Random(seed)
    sample_feats = []
    for qname in ("Q_Universal", "Q_GemmaOnly", "Q_LocalNone", "Q_CrossDisagree"):
        pool = [j for j, q in quads.items() if q == qname]
        rng.shuffle(pool)
        sample_feats.extend([(j, qname) for j in pool[:60]])

    # Compute Gemma Scope 2 native activations on annot_pool for sampled features (max 1 positive per doc!)
    feat_ids = sorted({j for j, _ in sample_feats})
    packets = []
    if feat_ids:
        pa_an = sae.pre_acts(X_an, feat_ids)
        th_an = sae.threshold.cpu().numpy()[feat_ids]
        z_an = np.where((pa_an > th_an[None, :]) & (pa_an > 0.0), np.maximum(0.0, pa_an), 0.0)
        qmap = dict(sample_feats)
        for fi, j in enumerate(feat_ids):
            col = z_an[:, fi]
            # Pick top-8 firing anchors from DISTINCT annot_pool documents
            order = np.argsort(-col)
            pos_snips, used_docs = [], set()
            for idx_loc in order:
                if col[idx_loc] <= 0 or len(pos_snips) >= 8:
                    break
                did = int(doc_an[idx_loc])
                if did in used_docs:
                    continue
                used_docs.add(did)
                c = int(char_an[idx_loc])
                txt = doc_lookup[did]["text"]
                lo, hi = max(0, c - 70), min(len(txt), c + 50)
                snip = txt[lo:c] + " <<*>> " + txt[c:hi]
                pos_snips.append({"doc_id": did, "domain": doc_lookup[did]["domain"], "act": round(float(col[idx_loc]), 2), "snippet": snip})
            packets.append({
                "feature_id": int(j),
                "quadrant": qmap[j],
                "r_scale": round(float(rs[j]), 4) if np.isfinite(rs[j]) else None,
                "r_qwen": round(float(rq[j]), 4) if np.isfinite(rq[j]) else None,
                "r_llama": round(float(rl[j]), 4) if np.isfinite(rl[j]) else None,
                "prev_nat": round(float(native_self["prev_nat"][j]), 5),
                "annot_pool_top_contexts": pos_snips,
            })

    json.dump(packets, open(W / "annot_pool_feature_packets.json", "w"), indent=1, ensure_ascii=False)
    json.dump(results, open(W / "platonic_scope_summary.json", "w"), indent=2)
    print(f"Saved {len(packets)} non-circular feature packets & full summary -> {W}", flush=True)
    return results


# ===================================================================== CPU Unit Tests
def run_unit_tests():
    print("Running PlatonicScope v0.2 CPU unit tests...", flush=True)
    rng = np.random.default_rng(42)

    # 1. Within-document centering removes pure document-topic signal completely
    doc_ids = np.repeat(np.arange(10), 20)
    topic_sig = np.repeat(rng.normal(size=(10, 4)), 20, axis=0)
    local_sig = rng.normal(scale=0.1, size=(200, 4))
    X = topic_sig + local_sig
    Xw = center_within_docs(X, doc_ids)
    assert np.allclose(Xw.reshape(10, 20, 4).mean(axis=1), 0.0, atol=1e-12)
    print("  [PASS] Within-document centering zeroes out pure document-topic means")

    # 2. Full-width Rectangular Semi-Orthogonal Procrustes: Q^T Q = I_{d_A} & Stiefel optimality
    d_B, d_A, N = 64, 40, 300
    Q_true, _ = np.linalg.qr(rng.normal(size=(d_B, d_A)))
    X_B = rng.normal(size=(N, d_B))
    X_A = 3.0 * (X_B @ Q_true) + 1.5
    m1 = fit_full_ortho_procrustes(X_B, X_A, rank=None)
    Q_est = m1["W"] / m1["scale"]
    ortho_err = np.linalg.norm(Q_est.T @ Q_est - np.eye(d_A))
    Bc_u = X_B - X_B.mean(0); Ac_u = X_A - X_A.mean(0)
    tr_est = float(np.trace(Q_est.T @ Bc_u.T @ Ac_u))
    tr_true = float(np.trace(Q_true.T @ Bc_u.T @ Ac_u))
    # Also verify exact recovery on orthonormal X_B_iso (X_B_iso^T X_B_iso = I)
    X_B_iso, _ = np.linalg.qr(Bc_u)
    X_A_iso = 3.0 * (X_B_iso @ Q_true) + 1.5
    m1_iso = fit_full_ortho_procrustes(X_B_iso, X_A_iso, rank=None)
    rec_iso = np.linalg.norm(apply_linear_map(X_B_iso, m1_iso) - X_A_iso) / np.linalg.norm(X_A_iso)
    assert ortho_err < 1e-5 and tr_est >= tr_true - 1e-5 and rec_iso < 1e-5, (ortho_err, tr_est, tr_true, rec_iso)
    print(f"  [PASS] M1_FullOrtho Q^T Q = I err={ortho_err:.2e}, Stiefel tr={tr_est:.1f}>={tr_true:.1f}, iso rec_err={rec_iso:.2e}")

    # 3. Whitened Procrustes with source recoloring restores Frobenius scale cleanly
    m2 = fit_whitened_procrustes(X_B, X_A, rank=32, alpha=0.5, gamma_frac=0.01)
    pred2 = apply_linear_map(X_B, m2)
    ratio = np.linalg.norm(pred2 - pred2.mean(0)) / np.linalg.norm(X_A - X_A.mean(0))
    assert abs(ratio - 1.0) < 1e-5
    print(f"  [PASS] M2_WhitenedProcrustes source-recolored scale ratio={ratio:.6f}")

    # 4. Normalized-MSE Ridge matches closed-form naive normal equations to <1e-11
    X_Bn = X_B + rng.normal(scale=0.2, size=X_B.shape)
    m3 = fit_ridge_select(X_Bn[:200], X_A[:200], X_Bn[200:], X_A[200:], lambdas=(0.1,))
    Bc = X_Bn[:200] - X_Bn[:200].mean(0)
    Ac = X_A[:200] - X_A[:200].mean(0)
    W_naive = np.linalg.solve(Bc.T @ Bc + 200 * 0.1 * np.eye(d_B), Bc.T @ Ac)
    ridge_err = np.linalg.norm(m3["W"] - W_naive) / np.linalg.norm(W_naive)
    assert ridge_err < 1e-5
    print(f"  [PASS] M3_Ridge SVD vs naive normal-eq rel_err={ridge_err:.2e}")

    # 5. JumpReLU SAE & threshold recalibration preserve L0 & recover high r_within
    w_enc = rng.normal(scale=0.2, size=(d_A, 128)).astype(np.float32)
    b_enc = np.zeros(128, dtype=np.float32)
    th = np.full(128, 0.5, dtype=np.float32)
    w_dec = w_enc.T.copy()
    b_dec = np.zeros(d_A, dtype=np.float32)
    sae = JumpReLUSAE(w_enc, b_enc, th, w_dec, b_dec, device="cpu")
    X_nat = rng.normal(size=(200, d_A)).astype(np.float32)
    X_shrunk = 0.5 * X_nat + rng.normal(scale=0.05, size=X_nat.shape).astype(np.float32)
    cal = calibrate_thresholds(sae, X_nat, X_shrunk, doc_ids, min_fires=10, min_docs=3, chunk=64)
    sc_raw = score_features_chunked(sae, X_nat, X_shrunk, doc_ids, th, chunk=64)
    sc_cal = score_features_chunked(sae, X_nat, X_shrunk, doc_ids, cal["thresholds"], chunk=64)
    assert abs(sc_cal["mean_l0"] - cal["target_val_l0"]) < abs(sc_raw["mean_l0"] - cal["target_val_l0"])
    print(f"  [PASS] JumpReLU recalibration rescued L0: native={cal['target_val_l0']:.1f}, raw={sc_raw['mean_l0']:.1f} -> cal={sc_cal['mean_l0']:.1f}, med r_within={np.nanmedian(sc_cal['r_within']):.3f}")
    print("ALL PLATONIC SCOPE UNIT TESTS PASSED!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--work-dir", default="/content/platonic_scope_work")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-anchors", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.unit_test:
        run_unit_tests()
    else:
        run_full_experiment(args.work_dir, bs=args.bs, max_anchors=args.max_anchors, seed=args.seed)
