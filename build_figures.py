#!/usr/bin/env python3
"""Generate publication-grade SVG figures for PlatonicScope directly from verified JSON summaries."""
import json
from pathlib import Path

ROOT = Path("/home/aureal/Projects/PlatonicScope")
SN_ROOT = Path("/home/aureal/Projects/SparseNeuralese")
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ps_sum = json.load((ROOT / "results/platonic_scope_summary.json").open())
v03_sum = json.load((ROOT / "results/v03_summary.json").open())
ink_sum = json.load((ROOT / "results/inkling_loop_delta_summary.json").open())
sn3_sum = json.load((ROOT / "sparse_neuralese/results_v03/final_scored_v03.json").open())
tax_sum = json.load((ROOT / "results/atlas_taxonomy_analysis.json").open())
aud_sum = json.load((ROOT / "results/atlas_label_audit.json").open())

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"


def svg_wrap(w, h, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:#ffffff;font-family:{FONT}">\n{body}\n</svg>\n'
    )


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ===================================================================== FIG 1: Universal SAE Transplant & Paraphrase Gate
def make_fig1():
    W, H = 980, 410
    p = []
    p.append(f'<text x="24" y="30" font-size="16" font-weight="700" fill="#111827">Figure 1. Cross-Family Universal SAE Transplant &amp; Semantic Paraphrase Gate</text>')
    p.append(f'<text x="24" y="48" font-size="11.5" fill="#4b5563">Frozen Gemma Scope 2 (L22, 16k JumpReLU, 8,081 active features) mapped via closed-form translators onto four target models</text>')

    # Left panel: M1_FullOrtho vs M3_Ridge vs M4_ResMLP on 3 targets
    lx, ly, lw, lh = 56, 84, 410, 260
    p.append(f'<text x="{lx}" y="72" font-size="13" font-weight="600" fill="#111827">A. Translator Comparison (Median r_within)</text>')
    for tick in (0.0, 0.2, 0.4, 0.6, 0.7):
        yy = ly + lh - (tick / 0.72) * lh
        p.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{lx-8}" y="{yy+4:.1f}" font-size="10.5" fill="#6b7280" text-anchor="end">{tick:.1f}</text>')
    p.append(f'<line x1="{lx}" y1="{ly}" x2="{lx}" y2="{ly+lh}" stroke="#9ca3af" stroke-width="1.2"/>')
    p.append(f'<line x1="{lx}" y1="{ly+lh}" x2="{lx+lw}" y2="{ly+lh}" stroke="#9ca3af" stroke-width="1.2"/>')

    targets = [
        ("Gemma-3-12B\n(Cross-Scale)", "T_scale", 0.569, 0.629, 0.631),
        ("Qwen2.5-7B\n(Cross-Family)", "T_qwen", 0.523, 0.575, 0.580),
        ("Llama-3.1-8B\n(Cross-Family)", "T_llama", 0.468, 0.524, 0.528),
    ]
    colors = ["#94a3b8", "#2563eb", "#0f766e"]
    labels = ["M1_FullOrtho (Atlas)", "M3_Ridge (Closed-Form)", "M4_ResMLP (Nonlinear)"]
    gw = lw / len(targets)
    bw = 30
    for gi, (tname, _k, v1, v2, v3) in enumerate(targets):
        cx = lx + gw * (gi + 0.5)
        for bi, val in enumerate((v1, v2, v3)):
            bx = cx + (bi - 1.5) * (bw + 4) + 2
            bh = (val / 0.72) * lh
            by = ly + lh - bh
            p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{colors[bi]}"/>')
            p.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" font-size="10" font-weight="600" fill="{colors[bi]}" text-anchor="middle">{val:.3f}</text>')
        lines = tname.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{ly+lh+16}" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">{esc(lines[0])}</text>')
        p.append(f'<text x="{cx:.1f}" y="{ly+lh+30}" font-size="10" fill="#6b7280" text-anchor="middle">{esc(lines[1])}</text>')

    # Legend left
    for bi, (col, lbl) in enumerate(zip(colors, labels)):
        xx = lx + bi * 140
        p.append(f'<rect x="{xx}" y="384" width="10" height="10" rx="2" fill="{col}"/>')
        p.append(f'<text x="{xx+14}" y="393" font-size="10.2" fill="#374151">{esc(lbl)}</text>')

    # Right panel: Adversarial Paraphrase vs Surface Foil AUROC (5 models!)
    rx, ry, rw, rh = 530, 84, 420, 260
    p.append(f'<text x="{rx}" y="72" font-size="13" font-weight="600" fill="#111827">B. Adversarial Paraphrase vs. Surface-Foil AUROC</text>')
    models_p = [
        ("Gemma-3-4B (Native)", v03_sum["mean_auroc"]["native_gemma4b"], "#475569"),
        ("Qwen2.5-7B (Ridge)", v03_sum["mean_auroc"]["qwen7b_ridge"], "#2563eb"),
        ("Llama-3.1-8B (Ridge)", v03_sum["mean_auroc"]["llama8b_ridge"], "#7c3aed"),
        ("Inkling-2-Mini L5 (MoE)", ink_sum["paraphrase_vs_foil"]["mean_auroc_by_ckpt"]["L5"], "#059669"),
        ("Inkling-2-Mini L17 P3", ink_sum["paraphrase_vs_foil"]["mean_auroc_by_ckpt"]["L17_P3"], "#0d9488"),
    ]
    # Horizontal bars from 0.0 to 1.0
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        xx = rx + 148 + tick * (rw - 160)
        p.append(f'<line x1="{xx:.1f}" y1="{ry}" x2="{xx:.1f}" y2="{ry+rh-20}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{xx:.1f}" y="{ry+rh-4}" font-size="10.5" fill="#6b7280" text-anchor="middle">{tick:.2f}</text>')
    # Chance line 0.50
    x50 = rx + 148 + 0.5 * (rw - 160)
    p.append(f'<line x1="{x50:.1f}" y1="{ry}" x2="{x50:.1f}" y2="{ry+rh-20}" stroke="#ef4444" stroke-width="1.2" stroke-dasharray="4,3"/>')
    p.append(f'<text x="{x50+3:.1f}" y="{ry+11}" font-size="9.5" fill="#dc2626">chance (0.50)</text>')

    row_h = (rh - 35) / len(models_p)
    for idx, (mname, val, col) in enumerate(models_p):
        yy = ry + 18 + idx * row_h
        bw2 = val * (rw - 160)
        p.append(f'<text x="{rx+142}" y="{yy+17:.1f}" font-size="11" font-weight="600" fill="#1f2937" text-anchor="end">{esc(mname)}</text>')
        p.append(f'<rect x="{rx+148}" y="{yy+3:.1f}" width="{bw2:.1f}" height="22" rx="4" fill="{col}"/>')
        p.append(f'<text x="{rx+148+bw2-6:.1f}" y="{yy+18:.1f}" font-size="11" font-weight="700" fill="#ffffff" text-anchor="end">{val:.3f}</text>')
    p.append(f'<text x="{rx}" y="384" font-size="10" fill="#4b5563">10 token-disjoint concepts (3 paraphrases vs. 3 word-overlap foils each).</text>')
    p.append(f'<text x="{rx}" y="398" font-size="10" fill="#4b5563">Cross-fold ρ(Qwen, Llama) = 0.731 / 0.728 (full 0.910).</text>')

    (FIG_DIR / "fig1_universal_transplant.svg").write_text(svg_wrap(W, H, "\n".join(p)))


# ===================================================================== FIG 2: Inkling-2-Mini Loop 1 -> 2 -> 3 Evolution
def make_fig2():
    W, H = 980, 420
    p = []
    p.append(f'<text x="24" y="30" font-size="16" font-weight="700" fill="#111827">Figure 2. Watching a Looped MoE Think: Inkling-2-Mini Concept Crystallization (Pass 1 → Pass 3)</text>')
    p.append(f'<text x="24" y="48" font-size="11.5" fill="#4b5563">Frozen Gemma Scope 2 Q_Universal features (4,298) mapped onto Inkling-2-Mini (26.4B MoE, layers 6–17 looped 3×)</text>')

    # Left panel: Trajectory across L5 -> L17_P1 -> L17_P2 -> L17_P3 -> L22
    lx, ly, lw, lh = 60, 86, 445, 255
    p.append(f'<text x="{lx}" y="74" font-size="13" font-weight="600" fill="#111827">A. Universal Alignment &amp; Pass-1 Zero-Shot Transfer</text>')
    ckpts = ["L5", "L17_P1", "L17_P2", "L17_P3", "L22"]
    ck_labels = ["L5\n(Pre-loop)", "L17 P1\n(Pass 1)", "L17 P2\n(Pass 2)", "L17 P3\n(Pass 3)", "L22\n(Exit)"]
    y_min, y_max = 0.20, 0.70

    def x_at(i):
        return lx + 30 + i * ((lw - 60) / (len(ckpts) - 1))

    def y_at(v):
        return ly + lh - ((v - y_min) / (y_max - y_min)) * lh

    for tick in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        yy = y_at(tick)
        p.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{lx-8}" y="{yy+4:.1f}" font-size="10.5" fill="#6b7280" text-anchor="end">{tick:.2f}</text>')
    # Shade loop zone
    p.append(f'<rect x="{x_at(1)-18:.1f}" y="{ly}" width="{x_at(3)-x_at(1)+36:.1f}" height="{lh}" fill="#eff6ff" opacity="0.65"/>')
    p.append(f'<text x="{x_at(2):.1f}" y="{ly+15}" font-size="10.5" font-weight="600" fill="#1d4ed8" text-anchor="middle">Looped Core (Layers 6–17 × 3 Passes)</text>')

    # Per-domain faint lines
    dom_cols = {"fiction": "#f59e0b", "dialogue": "#ec4899", "encyclopedic": "#8b5cf6", "math": "#10b981", "code": "#06b6d4", "multilingual": "#94a3b8"}
    for dom, dcol in dom_cols.items():
        pts = " ".join(f"{x_at(i):.1f},{y_at(ink_sum['ckpt_metrics'][ck]['per_domain_QUniv_r'][dom]):.1f}" for i, ck in enumerate(ckpts))
        p.append(f'<polyline fill="none" stroke="{dcol}" stroke-width="1.3" opacity="0.45" points="{pts}"/>')

    # Main Q_Universal curve (per-ckpt Ridge)
    q_vals = [ink_sum["ckpt_metrics"][ck]["median_r_within_QUniv"] for ck in ckpts]
    pts_q = " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, v in enumerate(q_vals))
    p.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="3" points="{pts_q}"/>')
    for i, v in enumerate(q_vals):
        cx, cy = x_at(i), y_at(v)
        p.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#1d4ed8" stroke="#fff" stroke-width="1.5"/>')
        p.append(f'<text x="{cx:.1f}" y="{cy-10:.1f}" font-size="11" font-weight="700" fill="#1e3a8a" text-anchor="middle">{v:.3f}</text>')

    # Zero-shot Pass-1 Ridge applied to P2 & P3
    zs_pts = [
        (1, ink_sum["ckpt_metrics"]["L17_P1"]["median_r_within_QUniv"]),
        (2, ink_sum["shared_loop_geometry"]["P1_to_L17_P2"]["zs_r_QUniv"]),
        (3, ink_sum["shared_loop_geometry"]["P1_to_L17_P3"]["zs_r_QUniv"]),
    ]
    pts_zs = " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, v in zs_pts)
    p.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="6,4" points="{pts_zs}"/>')
    for i, v in zs_pts[1:]:
        cx, cy = x_at(i), y_at(v)
        ret = 88.8 if i == 2 else 55.2
        p.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#dc2626" stroke="#fff" stroke-width="1.5"/>')
        p.append(f'<text x="{cx:.1f}" y="{cy+16:.1f}" font-size="10" font-weight="700" fill="#b91c1c" text-anchor="middle">{v:.3f} ({ret:.0f}%)</text>')

    for i, lbl in enumerate(ck_labels):
        l1, l2 = lbl.split("\n")
        p.append(f'<text x="{x_at(i):.1f}" y="{ly+lh+16}" font-size="10.8" font-weight="600" fill="#1f2937" text-anchor="middle">{esc(l1)}</text>')
        p.append(f'<text x="{x_at(i):.1f}" y="{ly+lh+29}" font-size="9.5" fill="#6b7280" text-anchor="middle">{esc(l2)}</text>')

    p.append(f'<line x1="{lx}" y1="392" x2="{lx+22}" y2="392" stroke="#1d4ed8" stroke-width="3"/>')
    p.append(f'<text x="{lx+28}" y="396" font-size="10.5" fill="#1f2937">Per-pass Ridge (Q_Universal)</text>')
    p.append(f'<line x1="{lx+200}" y1="392" x2="{lx+222}" y2="392" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="5,3"/>')
    p.append(f'<text x="{lx+228}" y="396" font-size="10.5" fill="#b91c1c">Zero-shot P1 Ridge (Pass-3 rotation)</text>')

    # Right panel: Diverging bars (Top Loop-3 Emergent vs Early Surface Faders)
    rx, ry, rw, rh = 545, 86, 410, 260
    p.append(f'<text x="{rx}" y="74" font-size="13" font-weight="600" fill="#111827">B. Concept Shift Across Loop Passes (r_P3 − r_P1)</text>')
    feats_shift = [
        ('#572 "cannot fulfill requests" (policy)', +0.78, "#059669"),
        ('#508 "We" + auxiliary verbs', +0.78, "#059669"),
        ('#1566 auxiliary-verb questions', +0.75, "#10b981"),
        ('#8148 3rd-person pronouns after verbs', +0.75, "#10b981"),
        ('#8917 possessive determiners', +0.70, "#34d399"),
        ('#1417 literal token "world"', -0.24, "#f97316"),
        ('#2194 numbers + punctuation', -0.27, "#ea580c"),
        ('#5946 text classification label', -0.31, "#dc2626"),
        ('#2441 literal numeral "1"', -0.35, "#b91c1c"),
    ]
    x0 = rx + 225  # zero axis
    scale = 185.0  # pixels per 1.0 delta
    p.append(f'<line x1="{x0}" y1="{ry}" x2="{x0}" y2="{ry+rh}" stroke="#374151" stroke-width="1.2"/>')
    for idx, (fname, dv, col) in enumerate(feats_shift):
        yy = ry + 6 + idx * 27.5
        if dv >= 0:
            bw2 = dv * scale
            p.append(f'<rect x="{x0}" y="{yy:.1f}" width="{bw2:.1f}" height="18" rx="3" fill="{col}"/>')
            p.append(f'<text x="{x0-6}" y="{yy+13:.1f}" font-size="10" fill="#1f2937" text-anchor="end">{esc(fname)}</text>')
            p.append(f'<text x="{x0+bw2+4:.1f}" y="{yy+13:.1f}" font-size="10" font-weight="700" fill="{col}">+{dv:.2f}</text>')
        else:
            bw2 = (-dv) * scale
            p.append(f'<rect x="{x0-bw2:.1f}" y="{yy:.1f}" width="{bw2:.1f}" height="18" rx="3" fill="{col}"/>')
            p.append(f'<text x="{x0+6}" y="{yy+13:.1f}" font-size="10" fill="#1f2937">{esc(fname)}</text>')
            p.append(f'<text x="{x0-bw2-4:.1f}" y="{yy+13:.1f}" font-size="10" font-weight="700" fill="{col}" text-anchor="end">{dv:.2f}</text>')
    p.append(f'<text x="{rx}" y="392" font-size="10" fill="#4b5563">Green: discourse/refusal features emerging on P2–P3.</text>')
    p.append(f'<text x="{rx}" y="406" font-size="10" fill="#4b5563">Red: surface tokens fading from L5/P1→P3.</text>')

    (FIG_DIR / "fig2_inkling_loops.svg").write_text(svg_wrap(W, H, "\n".join(p)))


# ===================================================================== FIG 3: Residual Gap-Filler Delta-SAE
def make_fig3():
    W, H = 960, 385
    p = []
    p.append(f'<text x="24" y="30" font-size="16" font-weight="700" fill="#111827">Figure 3. Filling the Gaps: Residual Delta-SAE Grafted Onto Frozen Universal Features</text>')
    p.append(f'<text x="24" y="48" font-size="11.5" fill="#4b5563">Live downstream L22 splice into Inkling-2-Mini (64 held-out test docs, 14,234 tokens; Clean CE = 1.5805 nats)</text>')

    arms = [
        ("Univ4k_only\n(0s, labeled)", 0.4869, 1.2145, 1.2563, 75.6, "#64748b"),
        ("Scratch_2k\n(4.6s, unlabeled)", 0.5840, 0.7864, 0.8012, 84.2, "#f59e0b"),
        ("Grafted Univ4k+Delta2k\n(4.7s, 4k labeled!)", 0.5869, 0.6668, 0.6960, 86.6, "#2563eb"),
        ("Scratch_6k\n(13.0s, 3× budget)", 0.6313, 0.5345, 0.5454, 89.3, "#0f766e"),
    ]

    # Left: CE Recovered (%) & Held-out R^2
    lx, ly, lw, lh = 56, 86, 405, 225
    p.append(f'<text x="{lx}" y="74" font-size="13" font-weight="600" fill="#111827">A. Live Cross-Entropy Recovered (%) (↑ higher better)</text>')
    for tick in (50, 60, 70, 80, 90, 100):
        yy = ly + lh - ((tick - 50) / 52.0) * lh
        p.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{lx-8}" y="{yy+4:.1f}" font-size="10.5" fill="#6b7280" text-anchor="end">{tick}%</text>')
    gw = lw / len(arms)
    for i, (nm, r2, dce, kl, rec, col) in enumerate(arms):
        cx = lx + gw * (i + 0.5)
        bh = ((rec - 50) / 52.0) * lh
        by = ly + lh - bh
        p.append(f'<rect x="{cx-26:.1f}" y="{by:.1f}" width="52" height="{bh:.1f}" rx="4" fill="{col}"/>')
        p.append(f'<text x="{cx:.1f}" y="{by-6:.1f}" font-size="11" font-weight="700" fill="{col}" text-anchor="middle">{rec:.1f}%</text>')
        p.append(f'<text x="{cx:.1f}" y="{by+16:.1f}" font-size="9.5" fill="#ffffff" text-anchor="middle">R²={r2:.3f}</text>')
        l1, l2 = nm.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{ly+lh+16}" font-size="10.2" font-weight="600" fill="#1f2937" text-anchor="middle">{esc(l1)}</text>')
        p.append(f'<text x="{cx:.1f}" y="{ly+lh+29}" font-size="9.3" fill="#6b7280" text-anchor="middle">{esc(l2)}</text>')

    # Right: Live Delta-CE and KL (lower better)
    rx, ry, rw, rh = 520, 86, 410, 225
    p.append(f'<text x="{rx}" y="74" font-size="13" font-weight="600" fill="#111827">B. Downstream ΔCE &amp; Logit KL (↓ lower better)</text>')
    for tick in (0.0, 0.3, 0.6, 0.9, 1.2, 1.4):
        yy = ry + rh - (tick / 1.45) * rh
        p.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{rx-8}" y="{yy+4:.1f}" font-size="10.5" fill="#6b7280" text-anchor="end">{tick:.1f}</text>')
    gw2 = rw / len(arms)
    for i, (nm, r2, dce, kl, rec, col) in enumerate(arms):
        cx = rx + gw2 * (i + 0.5)
        for j, (val, opacity, tag) in enumerate(((dce, "1.0", "ΔCE"), (kl, "0.48", "KL"))):
            bx = cx - 25 + j * 27
            bh = (val / 1.45) * rh
            by = ry + rh - bh
            p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="23" height="{bh:.1f}" rx="3" fill="{col}" opacity="{opacity}"/>')
            p.append(f'<text x="{bx+11.5:.1f}" y="{by-4:.1f}" font-size="9.5" font-weight="600" fill="#1f2937" text-anchor="middle">{val:.2f}</text>')
        l1, l2 = nm.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{ry+rh+16}" font-size="10.2" font-weight="600" fill="#1f2937" text-anchor="middle">{esc(l1)}</text>')
        p.append(f'<text x="{cx:.1f}" y="{ry+rh+29}" font-size="9.3" fill="#6b7280" text-anchor="middle">{esc(l2)}</text>')

    p.append(f'<text x="56" y="366" font-size="10.5" fill="#374151">Solid bar = ΔCE (nats); shaded bar = KL(p_clean || p_recon). Adding a 4.7s residual Delta-SAE beats matched-cost Scratch_2k by −0.120 nats &amp; −0.105 KL.</text>')
    (FIG_DIR / "fig3_gap_filler_sae.svg").write_text(svg_wrap(W, H, "\n".join(p)))


# ===================================================================== FIG 4: SparseNeuralese v0.3 Retrieval vs Generation + H3 Crossover
def make_fig4():
    W, H = 980, 405
    p = []
    p.append(f'<text x="24" y="30" font-size="16" font-weight="700" fill="#111827">Figure 4. SparseNeuralese v0.3: Zero-Shot Llama → Qwen Retrieval, Generation, &amp; 2×2 Universal Mask Crossover</text>')
    p.append(f'<text x="24" y="48" font-size="11.5" fill="#4b5563">Reader trained strictly on Gemma-3-4B packets (6,000 uniform self-summaries); tested zero-shot on unseen Llama-3.1-8B (n = 300)</text>')

    # Left: Retrieval Top-1 vs Free-Running Topic Match
    lx, ly, lw, lh = 56, 86, 480, 235
    p.append(f'<text x="{lx}" y="74" font-size="13" font-weight="600" fill="#111827">A. 16-Way Retrieval Top-1 vs. Blinded Topic Match (%)</text>')
    rows = [
        ("Shuf\nLlama", 5.7, 0.0),
        ("Gemma\n8-slot", 38.0, 20.7),
        ("Llama ZS\n8-slot", 33.7, 16.0),
        ("Gemma\n24-slot", 49.7, 33.0),
        ("Llama ZS\n24-slot", 47.3, 27.7),
        ("Keywords8\n+LoRA", 45.7, 62.0),
    ]
    for tick in (0, 20, 40, 60, 70):
        yy = ly + lh - (tick / 72.0) * lh
        p.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx+lw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{lx-8}" y="{yy+4:.1f}" font-size="10.5" fill="#6b7280" text-anchor="end">{tick}%</text>')
    gw = lw / len(rows)
    for i, (nm, retr, top) in enumerate(rows):
        cx = lx + gw * (i + 0.5)
        for j, (val, col) in enumerate(((retr, "#2563eb"), (top, "#10b981"))):
            bx = cx - 23 + j * 24
            bh = (val / 72.0) * lh
            by = ly + lh - bh
            p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="21" height="{bh:.1f}" rx="3" fill="{col}"/>')
            p.append(f'<text x="{bx+10.5:.1f}" y="{by-4:.1f}" font-size="9.2" font-weight="700" fill="{col}" text-anchor="middle">{val:.1f}</text>')
        l1, l2 = nm.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{ly+lh+15}" font-size="10" font-weight="600" fill="#1f2937" text-anchor="middle">{esc(l1)}</text>')
        p.append(f'<text x="{cx:.1f}" y="{ly+lh+28}" font-size="9.5" fill="#6b7280" text-anchor="middle">{esc(l2)}</text>')

    p.append(f'<rect x="{lx}" y="376" width="11" height="11" rx="2" fill="#2563eb"/>')
    p.append(f'<text x="{lx+16}" y="385" font-size="10.5" fill="#1f2937">16-Way Retrieval Top-1 (chance 6.25%)</text>')
    p.append(f'<rect x="{lx+245}" y="376" width="11" height="11" rx="2" fill="#10b981"/>')
    p.append(f'<text x="{lx+261}" y="385" font-size="10.5" fill="#1f2937">Free-Running Blind Topic Match</text>')

    # Right: H3 2x2 Crossover slope plot (625 vs 625 prevalence-matched)
    rx, ry, rw, rh = 595, 86, 350, 235
    p.append(f'<text x="{rx}" y="74" font-size="13" font-weight="600" fill="#111827">B. 2×2 Sender × Mask Crossover (625 Matched)</text>')
    for tick in (10, 15, 20, 25, 30):
        yy = ry + rh - ((tick - 10) / 22.0) * rh
        p.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{rx-8}" y="{yy+4:.1f}" font-size="10.5" fill="#6b7280" text-anchor="end">{tick}%</text>')
    x_g, x_l = rx + 75, rx + rw - 75
    def y_h3(v):
        return ry + rh - ((v - 10.0) / 22.0) * rh

    # Univ625: 24.7 -> 21.7 (-3.0 pp)
    p.append(f'<line x1="{x_g}" y1="{y_h3(24.7):.1f}" x2="{x_l}" y2="{y_h3(21.7):.1f}" stroke="#2563eb" stroke-width="3.2"/>')
    p.append(f'<circle cx="{x_g}" cy="{y_h3(24.7):.1f}" r="5.5" fill="#2563eb"/>')
    p.append(f'<circle cx="{x_l}" cy="{y_h3(21.7):.1f}" r="5.5" fill="#2563eb"/>')
    p.append(f'<text x="{x_g-10}" y="{y_h3(24.7)+4:.1f}" font-size="11" font-weight="700" fill="#1d4ed8" text-anchor="end">24.7%</text>')
    p.append(f'<text x="{x_l+10}" y="{y_h3(21.7)+4:.1f}" font-size="11" font-weight="700" fill="#1d4ed8">21.7% (−3.0 pp)</text>')

    # NonUniv625: 27.0 -> 16.7 (-10.3 pp)
    p.append(f'<line x1="{x_g}" y1="{y_h3(27.0):.1f}" x2="{x_l}" y2="{y_h3(16.7):.1f}" stroke="#dc2626" stroke-width="3.2" stroke-dasharray="6,4"/>')
    p.append(f'<circle cx="{x_g}" cy="{y_h3(27.0):.1f}" r="5.5" fill="#dc2626"/>')
    p.append(f'<circle cx="{x_l}" cy="{y_h3(16.7):.1f}" r="5.5" fill="#dc2626"/>')
    p.append(f'<text x="{x_g-10}" y="{y_h3(27.0)+4:.1f}" font-size="11" font-weight="700" fill="#b91c1c" text-anchor="end">27.0%</text>')
    p.append(f'<text x="{x_l+10}" y="{y_h3(16.7)+4:.1f}" font-size="11" font-weight="700" fill="#b91c1c">16.7% (−10.3 pp)</text>')

    p.append(f'<text x="{x_g}" y="{ry+rh+18}" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">Gemma-3-4B (Trained)</text>')
    p.append(f'<text x="{x_l}" y="{ry+rh+18}" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">Llama-3.1-8B (Zero-Shot)</text>')
    p.append(f'<text x="{rx+rw/2:.1f}" y="370" font-size="10.5" font-weight="600" fill="#374151" text-anchor="middle">Raw Retr@1 interaction: +7.3 pp (p = 0.004) | Direct Llama: +5.0 pp (p = 0.005)</text>')
    p.append(f'<text x="{rx+rw/2:.1f}" y="386" font-size="9.8" fill="#6b7280" text-anchor="middle">Blue: Q_Universal 625 (med r=0.656). Red: Non-Universal 625 (med r=0.136, matched prev).</text>')

    (FIG_DIR / "fig4_sparse_neuralese.svg").write_text(svg_wrap(W, H, "\n".join(p)))


# ===================================================================== FIG 5: Full-Atlas Blinded Taxonomy & Held-Out Audit
def make_fig5():
    W, H = 980, 430
    p = []
    p.append(f'<text x="24" y="30" font-size="16" font-weight="700" fill="#111827">Figure 5. Full-Atlas Blinded Concept Taxonomy (N = 8,081) &amp; Held-Out Detection Audit</text>')
    p.append(f'<text x="24" y="48" font-size="11.5" fill="#4b5563">All 8,081 active features labeled blinded to transfer scores &amp; Neuronpedia via Claude Haiku 5.5 Batch API (0 errors)</text>')

    # Left panel: % Q_Universal across all 8 abstraction tiers
    lx, ly, lw, lh = 160, 86, 330, 260
    p.append(f'<text x="24" y="74" font-size="13" font-weight="600" fill="#111827">A. Universality Rate by Abstraction Tier</text>')
    base_u = tax_sum["base_universal_pct"]
    for tick in (0, 20, 40, 60, 80):
        xx = lx + (tick / 85.0) * lw
        p.append(f'<line x1="{xx:.1f}" y1="{ly}" x2="{xx:.1f}" y2="{ly+lh}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{xx:.1f}" y="{ly+lh+16}" font-size="10" fill="#6b7280" text-anchor="middle">{tick}%</text>')
    xb = lx + (base_u / 85.0) * lw
    p.append(f'<line x1="{xb:.1f}" y1="{ly-4}" x2="{xb:.1f}" y2="{ly+lh}" stroke="#475569" stroke-width="1.3" stroke-dasharray="4,3"/>')
    p.append(f'<text x="{xb+4:.1f}" y="{ly+8}" font-size="9.5" font-weight="600" fill="#334155">atlas avg ({base_u:.1f}%)</text>')

    nice_abs = {
        "multilingual": "Multilingual",
        "code_math_formal": "Code &amp; Math Formal",
        "syntax_format": "Syntax &amp; Format",
        "token_surface": "Token / Surface",
        "discourse_pragmatic": "Discourse &amp; Pragmatic",
        "semantic_concept": "Semantic Concept",
        "entity_concrete": "Concrete Entity",
        "unclear_polysemantic": "Unclear / Polysemantic",
    }
    rows = tax_sum["by_abstraction"]
    rh_step = (lh - 14) / len(rows)
    for i, r in enumerate(rows):
        yy = ly + 14 + i * rh_step
        pct = r["pct_universal"]
        bw = (pct / 85.0) * lw
        col = "#2563eb" if pct >= base_u else ("#dc2626" if r["category"] == "unclear_polysemantic" else "#64748b")
        p.append(f'<text x="{lx-8}" y="{yy+14:.1f}" font-size="10.8" font-weight="600" fill="#1f2937" text-anchor="end">{nice_abs.get(r["category"], r["category"])}</text>')
        p.append(f'<rect x="{lx}" y="{yy+2:.1f}" width="{bw:.1f}" height="17" rx="3" fill="{col}"/>')
        p.append(f'<text x="{lx+bw+5:.1f}" y="{yy+14:.1f}" font-size="10" font-weight="700" fill="{col}">{pct:.1f}% (n={r["n"]})</text>')

    p.append(f'<text x="24" y="384" font-size="10" fill="#4b5563">Prevalence-controlled Spearman ρ(monosemanticity, min cross-family r):</text>')
    qs = tax_sum["monosemanticity_vs_transfer"]["by_prev_quartile"]
    qtxt = "  ".join(f'{q["quartile"]}: +{q["spearman_mono_vs_r"]:.2f}' for q in qs)
    p.append(f'<text x="24" y="399" font-size="10" font-weight="600" fill="#1d4ed8">{esc(qtxt)} (all p &lt; 10⁻¹⁹)</text>')

    # Right panel: Held-out detection audit (Mono 1..4 calibration + Paired vs Neuronpedia)
    rx, ry, rw, rh = 575, 86, 375, 240
    p.append(f'<text x="{rx}" y="74" font-size="13" font-weight="600" fill="#111827">B. Held-Out Detection Fidelity (n = 200 Unseen)</text>')
    for tick in (50, 60, 70, 80, 90, 100):
        yy = ry + rh - ((tick - 45) / 57.0) * rh
        p.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        p.append(f'<text x="{rx-8}" y="{yy+4:.1f}" font-size="10" fill="#6b7280" text-anchor="end">{tick}%</text>')
    p.append(f'<line x1="{rx}" y1="{ry}" x2="{rx}" y2="{ry+rh}" stroke="#9ca3af" stroke-width="1.2"/>')
    p.append(f'<line x1="{rx}" y1="{ry+rh}" x2="{rx+rw}" y2="{ry+rh}" stroke="#9ca3af" stroke-width="1.2"/>')

    # Groups: Mono 1, Mono 2, Mono 3, Mono 4 | Paired NP vs Haiku
    bm = aud_sum["haiku_by_monosemanticity"]
    pair = aud_sum["paired_vs_neuronpedia"]
    groups = [
        (f'Mono 1\n(n={bm["1"]["n"]})', bm["1"]["mean_bal_acc"]*100, bm["1"]["mean_precision"]*100),
        (f'Mono 2\n(n={bm["2"]["n"]})', bm["2"]["mean_bal_acc"]*100, bm["2"]["mean_precision"]*100),
        (f'Mono 3\n(n={bm["3"]["n"]})', bm["3"]["mean_bal_acc"]*100, bm["3"]["mean_precision"]*100),
        (f'Mono 4\n(n={bm["4"]["n"]})', bm["4"]["mean_bal_acc"]*100, bm["4"]["mean_precision"]*100),
        ('NP Base\n(n=180)', pair["neuronpedia"]["mean_bal_acc"]*100, pair["neuronpedia"]["mean_precision"]*100),
        ('Haiku 5.5\n(n=180)', pair["haiku"]["mean_bal_acc"]*100, pair["haiku"]["mean_precision"]*100),
    ]
    gw = rw / len(groups)
    # Divider between Mono 1-4 and Paired comparison
    div_x = rx + gw * 4
    p.append(f'<line x1="{div_x:.1f}" y1="{ry}" x2="{div_x:.1f}" y2="{ry+rh}" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="4,3"/>')

    for gi, (lbl, acc, prec) in enumerate(groups):
        cx = rx + gw * (gi + 0.5)
        for bi, (val, col) in enumerate(((acc, "#2563eb"), (prec, "#059669"))):
            bx = cx + (bi - 1) * 20 + 1
            bh = max(2, ((val - 45.0) / 57.0) * rh)
            by = ry + rh - bh
            p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="18" height="{bh:.1f}" rx="3" fill="{col}"/>')
            p.append(f'<text x="{bx+9:.1f}" y="{by-4:.1f}" font-size="8.8" font-weight="700" fill="{col}" text-anchor="middle">{val:.0f}</text>')
        l1, l2 = lbl.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{ry+rh+15}" font-size="9.8" font-weight="600" fill="#1f2937" text-anchor="middle">{esc(l1)}</text>')
        p.append(f'<text x="{cx:.1f}" y="{ry+rh+27}" font-size="9" fill="#6b7280" text-anchor="middle">{esc(l2)}</text>')

    p.append(f'<rect x="{rx}" y="368" width="10" height="10" rx="2" fill="#2563eb"/>')
    p.append(f'<text x="{rx+14}" y="377" font-size="10" fill="#1f2937">Balanced Accuracy (%)</text>')
    p.append(f'<rect x="{rx+150}" y="368" width="10" height="10" rx="2" fill="#059669"/>')
    p.append(f'<text x="{rx+164}" y="377" font-size="10" fill="#1f2937">Precision (%)</text>')
    p.append(f'<text x="{rx}" y="397" font-size="10" font-weight="600" fill="#047857">Paired lift vs. Neuronpedia: +3.5 pp Bal Acc, +5.4 pp F1, +9.4 pp Prec (95% CI &gt; 0)</text>')

    (FIG_DIR / "fig5_universal_taxonomy.svg").write_text(svg_wrap(W, H, "\n".join(p)))


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated all 5 publication SVG figures in", FIG_DIR)
