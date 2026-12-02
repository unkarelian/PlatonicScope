#!/usr/bin/env python3
"""
Full-Atlas Taxonomy Analysis & 2-Level Concept Hierarchy (N = 8,081 active features).
Run with: uv run --with numpy --with scipy --with scikit-learn python3 cluster_atlas_taxonomy.py
"""
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
LABELS_PATH = ROOT / "results" / "atlas_concept_labels.json"
OUT_PATH = ROOT / "results" / "atlas_taxonomy_analysis.json"
MODEL_ID = "claude-haiku-5-5"


def run_ant_json(params: dict) -> dict:
    p = subprocess.run(
        ["ant", "--format", "json", "messages", "create"],
        input=json.dumps(params, ensure_ascii=False).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "replace")[:1000])
    return json.loads(p.stdout.decode("utf-8"))


def name_subclusters_with_haiku(clusters_to_name: list) -> dict:
    """Single compact Haiku 5.5 call to give every sub-cluster a crisp 2-5 word canonical title."""
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["names"],
        "properties": {
            "names": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["cid", "name"],
                    "properties": {
                        "cid": {"type": "string"},
                        "name": {"type": "string"},
                    },
                },
            }
        },
    }
    lines = [
        "Give each SAE concept sub-cluster a crisp, distinct 2-5 word canonical title based on its representative feature labels.",
        "Avoid generic titles like 'Miscellaneous' or repeating the parent domain name unnecessarily.",
        "",
    ]
    for c in clusters_to_name:
        ex = "; ".join(c["examples"][:14])
        lines.append(f"{c['cid']} (parent={c['domain']}, n={c['n']}): {ex}")

    params = {
        "model": MODEL_ID,
        "max_tokens": 4096,
        "output_config": {
            "effort": "low",
            "format": {"type": "json_schema", "schema": schema},
        },
        "messages": [{"role": "user", "content": "\n".join(lines)}],
    }
    resp = run_ant_json(params)
    tblocks = [b["text"] for b in resp.get("content", []) if b.get("type") == "text"]
    parsed = json.loads(tblocks[0])
    return {item["cid"]: item["name"].strip() for item in parsed["names"]}


def main():
    doc = json.loads(LABELS_PATH.read_text())
    feats = list(doc["features"].values())
    print(f"Loaded {len(feats)} labeled features", flush=True)

    # 1. Cross-tabulations: Quadrant x (abstraction, domain, mechanism, monosemanticity)
    quads = sorted(Counter(f["quadrant"] for f in feats).keys())
    is_univ = np.array([f["quadrant"] == "Q_Universal" for f in feats], dtype=bool)
    r_min_cross = np.array(
        [
            min(f["r_qwen"], f["r_llama"])
            if (f["r_qwen"] is not None and f["r_llama"] is not None)
            else np.nan
            for f in feats
        ],
        dtype=float,
    )
    r_scale = np.array([f["r_scale"] if f["r_scale"] is not None else np.nan for f in feats], dtype=float)
    prev = np.array([f["prev"] for f in feats], dtype=float)
    mono = np.array([f["monosemanticity"] for f in feats], dtype=float)

    def crosstab_enrichment(field: str):
        vals = sorted(Counter(f[field] for f in feats).keys())
        rows = []
        tot_u = int(is_univ.sum())
        tot_n = len(feats)
        base_u_rate = tot_u / tot_n
        for v in vals:
            mask = np.array([f[field] == v for f in feats], dtype=bool)
            n_v = int(mask.sum())
            u_v = int((mask & is_univ).sum())
            nu_v = n_v - u_v
            # 2x2 Fisher exact: (in_v & univ, in_v & non_univ) vs (not_v & univ, not_v & non_univ)
            table = [[u_v, nu_v], [tot_u - u_v, (tot_n - tot_u) - nu_v]]
            odds, pval = stats.fisher_exact(table)
            valid_r = r_min_cross[mask & ~np.isnan(r_min_cross)]
            rows.append(
                {
                    "category": v,
                    "n": n_v,
                    "pct_atlas": round(100.0 * n_v / tot_n, 2),
                    "n_universal": u_v,
                    "pct_universal": round(100.0 * u_v / n_v, 2) if n_v else 0.0,
                    "enrichment_vs_base": round((u_v / n_v) / base_u_rate, 3) if n_v else 0.0,
                    "odds_ratio": round(float(odds), 3) if math.isfinite(odds) else None,
                    "fisher_p": float(f"{pval:.3e}"),
                    "median_min_cross_r": round(float(np.median(valid_r)), 4) if len(valid_r) else None,
                    "mean_monosemanticity": round(float(np.mean(mono[mask])), 3) if n_v else None,
                    "by_quadrant": dict(Counter(f["quadrant"] for f in feats if f[field] == v)),
                }
            )
        rows.sort(key=lambda r: r["pct_universal"], reverse=True)
        return rows

    by_abstraction = crosstab_enrichment("abstraction")
    by_domain = crosstab_enrichment("domain")
    by_mechanism = crosstab_enrichment("mechanism")

    # 2. Monosemanticity vs universality (raw + prevalence-quartile controlled!)
    valid = ~np.isnan(r_min_cross)
    rho_all, p_all = stats.spearmanr(mono[valid], r_min_cross[valid])
    q_edges = np.quantile(prev[valid], [0.0, 0.25, 0.50, 0.75, 1.0])
    mono_by_prev_q = []
    for qi in range(4):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        m = valid & (prev >= lo) & (prev <= hi if qi == 3 else prev < hi)
        rho_q, p_q = stats.spearmanr(mono[m], r_min_cross[m])
        u_hi = float(np.mean(mono[m & is_univ])) if (m & is_univ).any() else None
        u_lo = float(np.mean(mono[m & ~is_univ])) if (m & ~is_univ).any() else None
        mono_by_prev_q.append(
            {
                "quartile": f"Q{qi+1}",
                "prev_range": [round(float(lo), 5), round(float(hi), 5)],
                "n": int(m.sum()),
                "spearman_mono_vs_r": round(float(rho_q), 4),
                "p": float(f"{p_q:.3e}"),
                "mean_mono_universal": round(u_hi, 3) if u_hi is not None else None,
                "mean_mono_nonuniversal": round(u_lo, 3) if u_lo is not None else None,
            }
        )

    mono_by_quadrant = {}
    for q in quads:
        m = np.array([f["quadrant"] == q for f in feats], dtype=bool)
        mono_by_quadrant[q] = {
            "n": int(m.sum()),
            "mean_mono": round(float(np.mean(mono[m])), 3),
            "pct_mono_ge4": round(100.0 * float(np.mean(mono[m] >= 4)), 2),
            "pct_semantic_or_discourse": round(
                100.0
                * float(
                    np.mean(
                        [
                            f["abstraction"] in ("semantic_concept", "discourse_pragmatic", "code_math_formal")
                            for f in feats
                            if f["quadrant"] == q
                        ]
                    )
                ),
                2,
            ),
            "pct_token_surface": round(
                100.0 * float(np.mean([f["abstraction"] == "token_surface" for f in feats if f["quadrant"] == q])),
                2,
            ),
            "pct_unclear": round(
                100.0 * float(np.mean([f["abstraction"] == "unclear_polysemantic" for f in feats if f["quadrant"] == q])),
                2,
            ),
        }

    # 3. 2-level semantic hierarchy: spherical k-means within each of the 12 macro domains
    by_dom_feats = defaultdict(list)
    for f in feats:
        by_dom_feats[f["domain"]].append(f)

    clusters_raw = []
    feature_subclusters = {}
    for dom, dfeats in sorted(by_dom_feats.items()):
        n_d = len(dfeats)
        k = max(3, min(8, round(n_d / 130)))
        texts = [
            f"{f['label']} {f['label']} {f['abstraction']} {f['summary']}"
            for f in dfeats
        ]
        vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english", min_df=2)
        X = vec.fit_transform(texts)
        n_comp = min(40, X.shape[1] - 1, n_d - 1)
        if n_comp >= 4:
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            Z = normalize(svd.fit_transform(X))
        else:
            Z = normalize(X.toarray())
        km = KMeans(n_clusters=k, n_init=15, random_state=42)
        assigns = km.fit_predict(Z)
        centers = normalize(km.cluster_centers_)

        for ci in range(k):
            idxs = [i for i, a in enumerate(assigns) if a == ci]
            if not idxs:
                continue
            # Sort members by closeness to centroid (weighted by monosemanticity) for clean representative labels
            sims = Z[idxs] @ centers[ci]
            order = sorted(range(len(idxs)), key=lambda j: (sims[j] + 0.08 * dfeats[idxs[j]]["monosemanticity"]), reverse=True)
            members = [dfeats[idxs[j]] for j in order]
            cid = f"{dom}__{ci}"
            n_u = sum(1 for m in members if m["quadrant"] == "Q_Universal")
            valid_rc = [min(m["r_qwen"], m["r_llama"]) for m in members if m["r_qwen"] is not None and m["r_llama"] is not None]
            clusters_raw.append(
                {
                    "cid": cid,
                    "domain": dom,
                    "n": len(members),
                    "n_universal": n_u,
                    "pct_universal": round(100.0 * n_u / len(members), 1),
                    "median_min_cross_r": round(float(np.median(valid_rc)), 3) if valid_rc else 0.0,
                    "mean_mono": round(float(np.mean([m["monosemanticity"] for m in members])), 2),
                    "examples": [m["label"] for m in members[:16]],
                    "top_universal_ids": [
                        {"id": m["fid"], "label": m["label"], "r": round(min(m["r_qwen"], m["r_llama"]), 3)}
                        for m in sorted(
                            [m for m in members if m["r_qwen"] is not None and m["r_llama"] is not None],
                            key=lambda x: min(x["r_qwen"], x["r_llama"]),
                            reverse=True,
                        )[:5]
                    ],
                    "_member_ids": [str(m["fid"]) for m in members],
                }
            )

    print(f"Naming {len(clusters_raw)} sub-clusters with {MODEL_ID}...", flush=True)
    name_map = name_subclusters_with_haiku(clusters_raw)
    subclusters = []
    for c in clusters_raw:
        nm = name_map.get(c["cid"], c["cid"])
        for fid_str in c.pop("_member_ids"):
            feature_subclusters[fid_str] = nm
        c["name"] = nm
        c["examples"] = c["examples"][:8]
        subclusters.append(c)

    subclusters.sort(key=lambda x: x["pct_universal"], reverse=True)

    # 4. Special quadrant spotlights (Q_GemmaOnly & Q_CrossDisagree)
    gemma_only = [
        {
            "fid": f["fid"],
            "label": f["label"],
            "summary": f["summary"],
            "abstraction": f["abstraction"],
            "domain": f["domain"],
            "mono": f["monosemanticity"],
            "r_scale": f["r_scale"],
            "r_qwen": f["r_qwen"],
            "r_llama": f["r_llama"],
            "np": f.get("neuronpedia_baseline"),
        }
        for f in sorted(
            [f for f in feats if f["quadrant"] == "Q_GemmaOnly"],
            key=lambda x: x["r_scale"] - max(x["r_qwen"], x["r_llama"]),
            reverse=True,
        )
    ]
    cross_disagree = [
        {
            "fid": f["fid"],
            "label": f["label"],
            "abstraction": f["abstraction"],
            "domain": f["domain"],
            "mono": f["monosemanticity"],
            "r_qwen": f["r_qwen"],
            "r_llama": f["r_llama"],
            "np": f.get("neuronpedia_baseline"),
        }
        for f in sorted(
            [f for f in feats if f["quadrant"] == "Q_CrossDisagree"],
            key=lambda x: abs(x["r_qwen"] - x["r_llama"]),
            reverse=True,
        )[:25]
    ]

    out = {
        "n_labeled": len(feats),
        "n_universal": int(is_univ.sum()),
        "base_universal_pct": round(100.0 * float(is_univ.mean()), 2),
        "monosemanticity_vs_transfer": {
            "spearman_rho_all": round(float(rho_all), 4),
            "p_all": float(f"{p_all:.3e}"),
            "by_prev_quartile": mono_by_prev_q,
            "by_quadrant": mono_by_quadrant,
        },
        "by_abstraction": by_abstraction,
        "by_domain": by_domain,
        "by_mechanism": by_mechanism,
        "n_subclusters": len(subclusters),
        "subclusters": subclusters,
        "spotlight_gemma_only": gemma_only,
        "spotlight_cross_disagree_top25": cross_disagree,
        "feature_subclusters": feature_subclusters,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"Wrote {OUT_PATH}", flush=True)

    print("\n=== BY ABSTRACTION ===")
    for r in by_abstraction:
        print(f"  {r['category']:22s} n={r['n']:4d} ({r['pct_atlas']:5.1f}%) | Univ={r['pct_universal']:5.1f}% (OR={r['odds_ratio']}, p={r['fisher_p']}) | med_r={r['median_min_cross_r']} | mono={r['mean_monosemanticity']}")
    print("\n=== BY DOMAIN ===")
    for r in by_domain:
        print(f"  {r['category']:22s} n={r['n']:4d} ({r['pct_atlas']:5.1f}%) | Univ={r['pct_universal']:5.1f}% (OR={r['odds_ratio']}, p={r['fisher_p']}) | med_r={r['median_min_cross_r']} | mono={r['mean_monosemanticity']}")
    print("\n=== BY MECHANISM ===")
    for r in by_mechanism:
        print(f"  {r['category']:22s} n={r['n']:4d} ({r['pct_atlas']:5.1f}%) | Univ={r['pct_universal']:5.1f}% | med_r={r['median_min_cross_r']} | mono={r['mean_monosemanticity']}")
    print("\n=== MONOSEMANTICITY BY QUADRANT ===")
    for q, v in mono_by_quadrant.items():
        print(f"  {q:16s} n={v['n']:4d} | mono={v['mean_mono']:.2f} (>=4: {v['pct_mono_ge4']:5.1f}%) | sem/disc/cm={v['pct_semantic_or_discourse']:5.1f}% | surf={v['pct_token_surface']:5.1f}% | unclear={v['pct_unclear']:5.1f}%")
    print(f"\nSpearman(monosemanticity, min_cross_r) = {rho_all:.4f} (p={p_all:.3e})")
    print("\n=== TOP 10 MOST UNIVERSAL SUB-CLUSTERS ===")
    for c in subclusters[:10]:
        print(f"  [{c['domain']:20s}] {c['name']:36s} n={c['n']:3d} Univ={c['pct_universal']:5.1f}% med_r={c['median_min_cross_r']:.3f}")
    print("\n=== TOP 10 LEAST UNIVERSAL SUB-CLUSTERS ===")
    for c in subclusters[-10:]:
        print(f"  [{c['domain']:20s}] {c['name']:36s} n={c['n']:3d} Univ={c['pct_universal']:5.1f}% med_r={c['median_min_cross_r']:.3f}")


if __name__ == "__main__":
    main()
