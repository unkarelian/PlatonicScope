#!/usr/bin/env python3
"""Blinded gemini-decision-1 judging & exact locked scoring for SparseNeuralese v0.3.

Scores:
  - Test generations (n=300 x 17 arms) blinded & shuffled
  - SN3-H5 concept surgery (n=80 x 5 conditions) blinded & shuffled
  - Exact raw AND baseline-subtracted (PMI) 16-way same-domain hard-negative retrieval
  - Paired passage-level bootstraps (B=2,000) for all 9 locked hypotheses + Agent vs. Codex Brier!
"""
import argparse
import json
from pathlib import Path

import numpy as np

from judge_and_score_sn import (
    SUMMARY_QUESTIONS,
    SURGERY_QUESTIONS,
    judge_rows,
    load_keys,
    paired_bootstrap,
)


def pmi_retrieval_top1(scores_arm, scores_a0):
    """Subtract A0_NoContext baseline NLL from each candidate to remove candidate-likelihood bias."""
    adj = np.asarray(scores_arm, dtype=np.float64) - np.asarray(scores_a0, dtype=np.float64)
    true_adj = adj[:, 0]
    neg_adj = adj[:, 1:]
    ranks = 1 + np.sum(neg_adj <= true_adj[:, None], axis=1)
    return (ranks == 1).astype(np.float64), (1.0 / ranks.astype(np.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", default="/home/aureal/Projects/SparseNeuralese/results_v03")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    res_dir = Path(args.res_dir)
    keys = load_keys()
    print(f"[judge-v03] Loaded {len(keys)} Gemini API keys.", flush=True)

    test_recs = json.load((res_dir / "test_generations_v03.json").open(encoding="utf-8"))
    metrics = json.load((res_dir / "summary_metrics_v03.json").open(encoding="utf-8"))
    arms = list(test_recs[0]["outputs"].keys())
    N = len(test_recs)

    flat_test = []
    for rec in test_recs:
        for arm in arms:
            flat_test.append({
                "blind_id": f"{arm}__{rec['id']}",
                "idx": rec["idx"],
                "id": rec["id"],
                "domain": rec["domain"],
                "arm": arm,
                "passage": rec["passage"],
                "gold_summary": rec["gold_summary"],
                "candidate": rec["outputs"][arm],
            })

    def test_inp(r):
        return (
            f"HIDDEN PASSAGE:\n{r['passage'][:2200]}\n\n"
            f"REFERENCE SUMMARY:\n{r['gold_summary']}\n\n"
            f"CANDIDATE SUMMARY TO EVALUATE:\n{r['candidate'][:800]}"
        )

    judged_test = judge_rows(flat_test, SUMMARY_QUESTIONS, test_inp, res_dir / "judged_test_v03.jsonl", keys, n_threads=args.threads, seed=42)
    by_arm = {a: {} for a in arms}
    for r in judged_test:
        by_arm[r["arm"]][r["idx"]] = r

    # Compute raw & PMI retrieval summaries
    retr = metrics["retrieval"]
    a0_scores = retr["A0_NoContext"]["scores_16"]
    retr_summary = {}
    for r_arm, r_obj in retr.items():
        pmi_top1, pmi_mrr = pmi_retrieval_top1(r_obj["scores_16"], a0_scores)
        retr_summary[r_arm] = {
            "raw_top1": float(r_obj["top1_mean"]),
            "raw_mrr": float(r_obj["mrr_mean"]),
            "pmi_top1": float(pmi_top1.mean()),
            "pmi_mrr": float(pmi_mrr.mean()),
            "margin_vs_mean_neg": float(r_obj["margin_vs_mean_neg"]),
            "per_item_raw_top1": np.asarray(r_obj["per_item_top1"], dtype=np.float64),
            "per_item_pmi_top1": pmi_top1,
        }

    arm_rates, arm_arrays = {}, {}
    for arm in arms:
        arr_t = np.array([int(bool(by_arm[arm][i].get("j_topic_match"))) for i in range(N)], dtype=np.float64)
        arr_d = np.array([int(bool(by_arm[arm][i].get("j_detail_match"))) for i in range(N)], dtype=np.float64)
        arr_h = np.array([int(bool(by_arm[arm][i].get("j_hallucination_free"))) for i in range(N)], dtype=np.float64)
        arr_f = np.array([int(bool(by_arm[arm][i].get("j_fluent"))) for i in range(N)], dtype=np.float64)
        arm_arrays[arm] = {"topic": arr_t, "detail": arr_d, "halluc_free": arr_h, "fluent": arr_f}
        arm_rates[arm] = {
            "nll": metrics["nll_means"].get(arm),
            "retr_raw_top1": retr_summary[arm]["raw_top1"] if arm in retr_summary else None,
            "retr_pmi_top1": retr_summary[arm]["pmi_top1"] if arm in retr_summary else None,
            "topic_match": float(arr_t.mean()),
            "detail_match": float(arr_d.mean()),
            "hallucination_free": float(arr_h.mean()),
            "fluent": float(arr_f.mean()),
        }

    # Judge SN3-H5 surgery (80 x 5)
    surg_recs = json.load((res_dir / "surgery_generations_v03.json").open(encoding="utf-8"))
    surg_arms = list(surg_recs[0]["outputs"].keys())
    flat_surg = []
    for ci, rec in enumerate(surg_recs):
        for sarm in surg_arms:
            flat_surg.append({
                "blind_id": f"{sarm}__case{ci:03d}_{rec['item_id']}",
                "case_idx": ci,
                "item_id": rec["item_id"],
                "concept": rec["concept"],
                "concept_description": rec["concept_description"],
                "sarm": sarm,
                "passage": rec["passage"],
                "candidate": rec["outputs"][sarm],
            })

    def surg_inp(r):
        return (
            f"TARGET CONCEPT: {r['concept']} ({r['concept_description']})\n\n"
            f"HIDDEN PASSAGE:\n{r['passage'][:2200]}\n\n"
            f"CANDIDATE SUMMARY TO EVALUATE:\n{r['candidate'][:800]}"
        )

    judged_surg = judge_rows(flat_surg, SURGERY_QUESTIONS, surg_inp, res_dir / "judged_surgery_v03.jsonl", keys, n_threads=args.threads, seed=99)
    M = len(surg_recs)
    by_sarm = {a: {} for a in surg_arms}
    for r in judged_surg:
        by_sarm[r["sarm"]][r["case_idx"]] = r

    surg_arrays, surg_rates = {}, {}
    for sarm in surg_arms:
        c_pres = np.array([int(bool(by_sarm[sarm][i].get("j_target_concept_present"))) for i in range(M)], dtype=np.float64)
        u_ret = np.array([int(bool(by_sarm[sarm][i].get("j_unrelated_detail_retained"))) for i in range(M)], dtype=np.float64)
        fl = np.array([int(bool(by_sarm[sarm][i].get("j_fluent"))) for i in range(M)], dtype=np.float64)
        surg_arrays[sarm] = {"concept_present": c_pres, "unrelated_retained": u_ret, "fluent": fl}
        surg_rates[sarm] = {
            "target_concept_present": float(c_pres.mean()),
            "unrelated_detail_retained": float(u_ret.mean()),
            "fluent": float(fl.mean()),
        }

    # ===================================================================== LOCKED v0.3 HYPOTHESES (9 EVENTS)
    # 1. SN3-Canary
    canary_top = float(arm_arrays["A2_Keywords8_LoRA"]["topic"].mean())
    p_canary = bool(canary_top >= 0.55)

    # 2. SN3-R1 (16-way retrieval Top-1 >= 50%, beats shuf null, retains >= 75% of Gemma)
    r1_l = retr_summary["A4_Llama_ZeroShot_8slot"]["raw_top1"]
    r1_g = retr_summary["A3_Gemma_8slot"]["raw_top1"]
    r1_shuf = retr_summary["A1_Shuffled_Llama_8slot"]["raw_top1"]
    r1_ret = r1_l / max(1e-8, r1_g)
    b_r1_vs_shuf = paired_bootstrap(
        retr_summary["A4_Llama_ZeroShot_8slot"]["per_item_raw_top1"] - retr_summary["A1_Shuffled_Llama_8slot"]["per_item_raw_top1"]
    )
    p_r1 = bool(r1_l >= 0.50 and b_r1_vs_shuf["p_two"] < 0.001 and r1_ret >= 0.75)

    # 3. SN3-G1 (Gemma 8-slot >= 35% topic_match, lift >= +30 pp vs shuf, p < 0.001)
    g1_top = float(arm_arrays["A3_Gemma_8slot"]["topic"].mean())
    g1_lift_arr = arm_arrays["A3_Gemma_8slot"]["topic"] - arm_arrays["A1_Shuffled_Gemma_8slot"]["topic"]
    b_g1_lift = paired_bootstrap(g1_lift_arr)
    p_g1 = bool(g1_top >= 0.35 and b_g1_lift["mean"] >= 0.30 and b_g1_lift["p_two"] < 0.001)

    # 4. SN3-G2 (Llama 8-slot >= 25%, lift >= +20 pp vs shuf, p < 0.001, retains >= 65% of Gemma lift)
    g2_top = float(arm_arrays["A4_Llama_ZeroShot_8slot"]["topic"].mean())
    g2_lift_arr = arm_arrays["A4_Llama_ZeroShot_8slot"]["topic"] - arm_arrays["A1_Shuffled_Llama_8slot"]["topic"]
    b_g2_lift = paired_bootstrap(g2_lift_arr)
    g2_ret = float(b_g2_lift["mean"] / max(1e-8, b_g1_lift["mean"])) if b_g1_lift["mean"] > 0 else 0.0
    p_g2 = bool(g2_top >= 0.25 and b_g2_lift["mean"] >= 0.20 and b_g2_lift["p_two"] < 0.001 and g2_ret >= 0.65)

    # 5. SN3-G3 (Llama 24-slot beats Llama 8-slot by >= +8 pp topic_match, p < 0.01)
    b_g3 = paired_bootstrap(arm_arrays["A4_Llama_ZeroShot_24slot"]["topic"] - arm_arrays["A4_Llama_ZeroShot_8slot"]["topic"])
    p_g3 = bool(b_g3["mean"] >= 0.08 and b_g3["p_two"] < 0.01)

    # 6. SN3-H4a & SN3-H4b
    b_h4a = paired_bootstrap(arm_arrays["A4_Llama_ZeroShot_8slot"]["topic"] - arm_arrays["A2_First8_raw"]["topic"])
    b_h4b = paired_bootstrap(arm_arrays["A4_Llama_ZeroShot_8slot"]["topic"] - arm_arrays["A2_Keywords8_raw"]["topic"])
    p_h4a = bool(b_h4a["mean"] > 0.0 and b_h4a["p_two"] < 0.05)
    p_h4b = bool(b_h4b["mean"] > 0.0 and b_h4b["p_two"] < 0.05)

    # 7. SN3-H3 (2x2 interaction: >= +8 pp retrieval Top-1 p<0.01 AND >= +6 pp topic_match p<0.05)
    h3_int_retr_arr = (
        (retr_summary["H3_Gemma_NonUniv625"]["per_item_raw_top1"] - retr_summary["H3_Llama_NonUniv625"]["per_item_raw_top1"])
        - (retr_summary["H3_Gemma_Univ625"]["per_item_raw_top1"] - retr_summary["H3_Llama_Univ625"]["per_item_raw_top1"])
    )
    h3_int_top_arr = (
        (arm_arrays["H3_Gemma_NonUniv625"]["topic"] - arm_arrays["H3_Llama_NonUniv625"]["topic"])
        - (arm_arrays["H3_Gemma_Univ625"]["topic"] - arm_arrays["H3_Llama_Univ625"]["topic"])
    )
    b_h3_retr = paired_bootstrap(h3_int_retr_arr)
    b_h3_top = paired_bootstrap(h3_int_top_arr)
    p_h3 = bool(b_h3_retr["mean"] >= 0.08 and b_h3_retr["p_two"] < 0.01 and b_h3_top["mean"] >= 0.06 and b_h3_top["p_two"] < 0.05)

    # 8. SN3-H5 (cluster ablation reduces target_concept_present by >= 15 pp vs matched random, p<0.01, fluent >= 85%)
    b_h5_drop = paired_bootstrap(surg_arrays["random_cluster_ablated"]["concept_present"] - surg_arrays["cluster_ablated"]["concept_present"])
    b_h5_unrel = paired_bootstrap(surg_arrays["random_cluster_ablated"]["unrelated_retained"] - surg_arrays["cluster_ablated"]["unrelated_retained"])
    h5_fluent = float(surg_arrays["cluster_ablated"]["fluent"].mean())
    p_h5 = bool(b_h5_drop["mean"] >= 0.15 and b_h5_drop["p_two"] < 0.01 and h5_fluent >= 0.85)

    verdicts = {
        "SN3-Canary": {"pass": p_canary, "agent_p": 0.85, "codex_p": 0.75},
        "SN3-R1":     {"pass": p_r1,     "agent_p": 0.80, "codex_p": 0.53},
        "SN3-G1":     {"pass": p_g1,     "agent_p": 0.75, "codex_p": 0.42},
        "SN3-G2":     {"pass": p_g2,     "agent_p": 0.65, "codex_p": 0.31},
        "SN3-G3":     {"pass": p_g3,     "agent_p": 0.65, "codex_p": 0.34},
        "SN3-H4a":    {"pass": p_h4a,    "agent_p": 0.45, "codex_p": 0.23},
        "SN3-H4b":    {"pass": p_h4b,    "agent_p": 0.15, "codex_p": 0.07},
        "SN3-H3":     {"pass": p_h3,     "agent_p": 0.65, "codex_p": 0.19},
        "SN3-H5":     {"pass": p_h5,     "agent_p": 0.40, "codex_p": 0.17},
    }
    agent_brier = float(np.mean([(v["agent_p"] - float(v["pass"])) ** 2 for v in verdicts.values()]))
    codex_brier = float(np.mean([(v["codex_p"] - float(v["pass"])) ** 2 for v in verdicts.values()]))

    final = {
        "arm_rates": arm_rates,
        "retrieval_summary": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_item_")} for k, v in retr_summary.items()},
        "surgery_rates": surg_rates,
        "hypotheses": {
            "SN3-Canary": {"pass": p_canary, "kw8_lora_topic": canary_top},
            "SN3-R1": {"pass": p_r1, "llama_top1": r1_l, "gemma_top1": r1_g, "shuf_top1": r1_shuf, "retention": r1_ret, "vs_shuf": b_r1_vs_shuf},
            "SN3-G1": {"pass": p_g1, "gemma_topic": g1_top, "lift": b_g1_lift},
            "SN3-G2": {"pass": p_g2, "llama_topic": g2_top, "lift": b_g2_lift, "retention": g2_ret},
            "SN3-G3": {"pass": p_g3, "diff_24_minus_8": b_g3},
            "SN3-H4a": {"pass": p_h4a, "diff_vs_first8_raw": b_h4a},
            "SN3-H4b": {"pass": p_h4b, "diff_vs_kw8_raw": b_h4b},
            "SN3-H3": {"pass": p_h3, "interaction_retr": b_h3_retr, "interaction_topic": b_h3_top},
            "SN3-H5": {"pass": p_h5, "excess_drop": b_h5_drop, "unrelated_drop": b_h5_unrel, "fluent": h5_fluent},
        },
        "brier": {"verdicts": verdicts, "agent_brier": agent_brier, "codex_brier": codex_brier},
    }
    json.dump(final, (res_dir / "final_scored_v03.json").open("w", encoding="utf-8"), indent=2)

    print("\n================ SPARSE NEURALESE v0.3 FINAL RESULTS ================")
    print(f"  {'A0_NoContext (retr null)':26s} | Retr@1={retr_summary['A0_NoContext']['raw_top1']*100:5.1f}% (PMI n/a)")
    for arm, st in arm_rates.items():
        r_raw = f"{st['retr_raw_top1']*100:5.1f}%" if st["retr_raw_top1"] is not None else "  n/a "
        r_pmi = f"{st['retr_pmi_top1']*100:5.1f}%" if st["retr_pmi_top1"] is not None else "  n/a "
        print(f"  {arm:26s} | NLL={st['nll']:.3f} | Retr={r_raw} (PMI {r_pmi}) | topic={st['topic_match']*100:5.1f}% | detail={st['detail_match']*100:5.1f}% | faith={st['hallucination_free']*100:5.1f}%")
    print("\n--- SN3-H5 CONCEPT SURGERY (n=80) ---")
    for sarm, st in surg_rates.items():
        print(f"  {sarm:26s} | target_concept={st['target_concept_present']*100:5.1f}% | unrelated_ret={st['unrelated_detail_retained']*100:5.1f}% | fluent={st['fluent']*100:5.1f}%")
    print("\n--- LOCKED v0.3 HYPOTHESIS VERDICTS (9 EVENTS) ---")
    for k, v in verdicts.items():
        print(f"  {k:12s}: {'PASS' if v['pass'] else 'FAIL'}  (Agent {v['agent_p']:.2f} | Codex {v['codex_p']:.2f})")
    print(f"  Brier Score -> Agent: {agent_brier:.4f} | Codex: {codex_brier:.4f}")


if __name__ == "__main__":
    main()
