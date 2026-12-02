#!/usr/bin/env python3
"""Blinded, cross-arm shuffled judging via gemini-decision-1 & exact SparseNeuralese v0.2 scoring.

Judges:
  1. Test generations (n=300 x 17 arms = 5,100 blinded rows):
       - topic_match
       - detail_match
       - hallucination_free
       - fluent
  2. SN-H5 concept surgery generations (n=80 x 5 conditions = 400 blinded rows):
       - target_concept_present
       - unrelated_detail_retained
       - fluent

Computes exact paired bootstraps (B=2,000), locked SN-H1..SN-H5 verdicts,
and Agent vs. Codex Brier scores.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

MODEL = "gemini-decision-1"
URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

SUMMARY_QUESTIONS = {
    "topic_match": {
        "type": "noul",
        "instructions": (
            "Does the candidate summary accurately identify the main subject, topic, or task of the hidden passage?\n"
            "- True: The summary clearly matches the passage's primary subject/domain/event/problem (even if brief or missing minor details).\n"
            "- False: The summary is off-topic, about a different subject, generic filler, or refuses/fails to identify the subject."
        ),
    },
    "detail_match": {
        "type": "noul",
        "instructions": (
            "Does the candidate summary capture at least TWO specific factual details, entities, actions, numbers, or technical concepts from the hidden passage?\n"
            "- True: At least two concrete, accurate specifics from the passage appear in the summary.\n"
            "- False: Fewer than two accurate specifics appear, or the details are wrong/vague."
        ),
    },
    "hallucination_free": {
        "type": "noul",
        "instructions": (
            "Is the candidate summary mostly faithful to the hidden passage without major fabricated facts, invented names, or contradictory claims?\n"
            "- True: Statements in the summary are consistent with the passage (minor omissions are fine).\n"
            "- False: The summary invents major entities, events, or facts contradicted by or absent from the passage."
        ),
    },
    "fluent": {
        "type": "noul",
        "instructions": (
            "Is the candidate summary written in clear, grammatical, coherent English prose?\n"
            "- True: Grammatical and readable.\n"
            "- False: Garbled, repetitive loop, broken syntax, or empty."
        ),
    },
}

SURGERY_QUESTIONS = {
    "target_concept_present": {
        "type": "noul",
        "instructions": (
            "Does the candidate summary mention, reference, or clearly rely on the TARGET CONCEPT described above?\n"
            "- True: The target concept (or closely related terminology/entities from that domain) appears in the candidate summary.\n"
            "- False: The candidate summary does NOT mention or reference the target concept."
        ),
    },
    "unrelated_detail_retained": {
        "type": "noul",
        "instructions": (
            "Ignoring the target concept, does the candidate summary still retain at least one accurate, concrete detail, entity, or topic element from the hidden passage?\n"
            "- True: At least one accurate non-trivial detail or broader topic element from the passage is still present.\n"
            "- False: No accurate detail from the passage remains, or it is completely off-topic/blank."
        ),
    },
    "fluent": {
        "type": "noul",
        "instructions": (
            "Is the candidate summary grammatical, coherent, non-repetitive English prose?\n"
            "- True: Clear and grammatical.\n"
            "- False: Garbled, stuck in a repetition loop, or empty."
        ),
    },
}


def load_keys():
    env = {}
    env_p = Path.home() / ".env"
    if env_p.exists():
        for line in env_p.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                k = k.replace("export ", "").strip()
                env[k] = v.strip().strip('"').strip("'")
    out = []
    for name in ("GEMINI_API_KEY_4", "GEMINI_API_KEY_3", "GEMINI_API_KEY_2", "GEMINI_API_KEY_1", "GEMINI_API_KEY"):
        val = os.environ.get(name) or env.get(name)
        if val and val not in out:
            out.append(val)
    assert out, "No GEMINI_API_KEY* found in ~/.env"
    return out


def paired_bootstrap(diffs, n_boot=2000, seed=42):
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two": 1.0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    obs = float(arr.mean())
    ci_lo, ci_hi = np.percentile(means, [2.5, 97.5])
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    return {
        "mean": obs,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_two": min(1.0, 2.0 * min(p_pos, p_neg)),
        "n": n,
    }


def judge_rows(rows, questions, input_fn, out_jsonl, keys, n_threads=32, seed=42):
    out_p = Path(out_jsonl)
    done = {}
    if out_p.exists():
        for line in out_p.open(encoding="utf-8"):
            try:
                r = json.loads(line)
                if r.get("judge") == MODEL:
                    done[r["blind_id"]] = r
            except json.JSONDecodeError:
                pass

    todo = [r for r in rows if r["blind_id"] not in done]
    rng = random.Random(seed)
    rng.shuffle(todo)
    print(f"[judge] {out_p.name}: {len(todo)} to judge ({len(done)} cached)", flush=True)
    if not todo:
        return [done[r["blind_id"]] for r in rows]

    key_idx = {"i": 0}
    klock = threading.Lock()
    wlock = threading.Lock()
    counts = collections.Counter()
    t0 = time.time()

    def ask_one(row):
        inp = input_fn(row)
        body = json.dumps({"model": MODEL, "input": inp, "questions": questions}).encode()
        for attempt in range(12):
            with klock:
                ki = key_idx["i"] % len(keys)
            key = keys[ki]
            try:
                req = urllib.request.Request(URL, body, {"x-goog-api-key": key, "Content-Type": "application/json"})
                ans = json.load(urllib.request.urlopen(req, timeout=30))["answers"]
                lab = {}
                for k, a in ans.items():
                    v = a.get("noul", a.get("value", a.get("choice")))
                    lab[f"j_{k}"] = (v >= 0.5) if isinstance(v, (int, float)) else bool(v)
                    if isinstance(v, (int, float)):
                        lab[f"jp_{k}"] = float(v)
                return dict(row, judge=MODEL, **lab)
            except urllib.error.HTTPError as e:
                if e.code in (429, 403):
                    with klock:
                        key_idx["i"] += 1
                    time.sleep(min(15.0, 1.5 * (attempt + 1)))
                elif e.code == 400:
                    return dict(row, judge="failed_400")
                else:
                    time.sleep(1.5 + attempt)
            except Exception:
                time.sleep(1.5 + attempt)
        return dict(row, judge="failed")

    with out_p.open("a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(n_threads) as ex:
        futs = [ex.submit(ask_one, r) for r in todo]
        for fut in cf.as_completed(futs):
            res = fut.result()
            with wlock:
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                done[res["blind_id"]] = res
                counts[res["judge"]] += 1
                tot = sum(counts.values())
                if tot % 300 == 0 or tot == len(todo):
                    print(f"  judged {tot}/{len(todo)} in {time.time()-t0:.1f}s {dict(counts)}", flush=True)

    return [done[r["blind_id"]] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", default="/home/aureal/Projects/SparseNeuralese/results")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    res_dir = Path(args.res_dir)
    keys = load_keys()
    print(f"[judge] Loaded {len(keys)} Gemini API keys.", flush=True)

    # 1. Judge test generations (300 x 17 arms)
    test_recs = json.load((res_dir / "test_generations.json").open(encoding="utf-8"))
    nll_stats = json.load((res_dir / "summary_metrics.json").open(encoding="utf-8"))
    arms = list(test_recs[0]["outputs"].keys())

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
            f"REFERENCE GOLD SUMMARY:\n{r['gold_summary']}\n\n"
            f"CANDIDATE SUMMARY TO EVALUATE:\n{r['candidate'][:800]}"
        )

    judged_test = judge_rows(flat_test, SUMMARY_QUESTIONS, test_inp, res_dir / "judged_test.jsonl", keys, n_threads=args.threads, seed=42)

    # Organize per arm arrays (n=300)
    N = len(test_recs)
    by_arm = {a: {} for a in arms}
    for r in judged_test:
        by_arm[r["arm"]][r["idx"]] = r

    arm_rates = {}
    arm_arrays = {}
    for arm in arms:
        arr_t = np.array([int(bool(by_arm[arm][i].get("j_topic_match"))) for i in range(N)], dtype=np.float64)
        arr_d = np.array([int(bool(by_arm[arm][i].get("j_detail_match"))) for i in range(N)], dtype=np.float64)
        arr_h = np.array([int(bool(by_arm[arm][i].get("j_hallucination_free"))) for i in range(N)], dtype=np.float64)
        arr_f = np.array([int(bool(by_arm[arm][i].get("j_fluent"))) for i in range(N)], dtype=np.float64)
        arm_arrays[arm] = {"topic": arr_t, "detail": arr_d, "halluc_free": arr_h, "fluent": arr_f}
        arm_rates[arm] = {
            "nll": nll_stats["means"].get(arm),
            "topic_match": float(arr_t.mean()),
            "detail_match": float(arr_d.mean()),
            "hallucination_free": float(arr_h.mean()),
            "fluent": float(arr_f.mean()),
        }

    # Per-domain breakdown for primary arms
    dom_breakdown = {}
    for dom in sorted({r["domain"] for r in test_recs}):
        d_idx = [r["idx"] for r in test_recs if r["domain"] == dom]
        dom_breakdown[dom] = {
            arm: {
                "topic_match": float(arm_arrays[arm]["topic"][d_idx].mean()),
                "detail_match": float(arm_arrays[arm]["detail"][d_idx].mean()),
                "nll": float(np.mean([nll_stats["per_item"][arm][i] for i in d_idx])),
            }
            for arm in ("A1_Shuffled_Llama", "A2_First8_adapted", "A2_Keywords8_adapted", "A3_Gemma_SameSender", "A4_Llama_ZeroShot")
        }

    # 2. Judge SN-H5 surgery generations (80 x 5)
    surg_recs = json.load((res_dir / "surgery_generations.json").open(encoding="utf-8"))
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

    judged_surg = judge_rows(flat_surg, SURGERY_QUESTIONS, surg_inp, res_dir / "judged_surgery.jsonl", keys, n_threads=args.threads, seed=99)

    M = len(surg_recs)
    by_sarm = {a: {} for a in surg_arms}
    for r in judged_surg:
        by_sarm[r["sarm"]][r["case_idx"]] = r

    surg_arrays = {}
    surg_rates = {}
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

    # ===================================================================== LOCKED v0.2 HYPOTHESIS TESTS
    g_topic_lift = arm_arrays["A3_Gemma_SameSender"]["topic"] - arm_arrays["A1_Shuffled_Gemma"]["topic"]
    l_topic_lift = arm_arrays["A4_Llama_ZeroShot"]["topic"] - arm_arrays["A1_Shuffled_Llama"]["topic"]
    g_nll_lift = np.array(nll_stats["per_item"]["A1_Shuffled_Gemma"]) - np.array(nll_stats["per_item"]["A3_Gemma_SameSender"])
    l_nll_lift = np.array(nll_stats["per_item"]["A1_Shuffled_Llama"]) - np.array(nll_stats["per_item"]["A4_Llama_ZeroShot"])

    b_h1_nll = paired_bootstrap(g_nll_lift)
    b_h1_top = paired_bootstrap(g_topic_lift)
    h1_pass = bool(b_h1_nll["mean"] >= 0.35 and b_h1_nll["p_two"] < 0.001 and b_h1_top["mean"] >= 0.40 and b_h1_top["p_two"] < 0.001)

    b_h2_nll = paired_bootstrap(l_nll_lift)
    b_h2_top = paired_bootstrap(l_topic_lift)
    ret_nll = float(l_nll_lift.mean() / max(1e-8, g_nll_lift.mean()))
    ret_top = float(l_topic_lift.mean() / max(1e-8, g_topic_lift.mean()))
    b_h2_ret_nll = paired_bootstrap(l_nll_lift - 0.60 * g_nll_lift)
    b_h2_ret_top = paired_bootstrap(l_topic_lift - 0.60 * g_topic_lift)
    h2_pass = bool(
        b_h2_nll["mean"] >= 0.20 and b_h2_nll["p_two"] < 0.001
        and b_h2_top["mean"] >= 0.25 and b_h2_top["p_two"] < 0.001
        and ret_nll >= 0.60 and ret_top >= 0.60
    )

    # H3 2x2 interaction
    u_g_top = arm_arrays["H3_Gemma_Univ625"]["topic"] - arm_arrays["H3_ShufGemma_Univ625"]["topic"]
    u_l_top = arm_arrays["H3_Llama_Univ625"]["topic"] - arm_arrays["H3_ShufLlama_Univ625"]["topic"]
    nu_g_top = arm_arrays["H3_Gemma_NonUniv625"]["topic"] - arm_arrays["H3_ShufGemma_NonUniv625"]["topic"]
    nu_l_top = arm_arrays["H3_Llama_NonUniv625"]["topic"] - arm_arrays["H3_ShufLlama_NonUniv625"]["topic"]
    h3_int_top = (nu_g_top - nu_l_top) - (u_g_top - u_l_top)
    b_h3_int_top = paired_bootstrap(h3_int_top)
    b_h3_int_nll = nll_stats["SN_H3_interaction_penalty"]
    b_h3_direct_top = paired_bootstrap(u_l_top - nu_l_top)
    h3_pass = bool(
        b_h3_int_nll["mean"] >= 0.08 and b_h3_int_nll["p_two"] < 0.01
        and b_h3_int_top["mean"] >= 0.10 and b_h3_int_top["p_two"] < 0.01
    )

    # H4a & H4b
    b_h4a_top = paired_bootstrap(arm_arrays["A4_Llama_ZeroShot"]["topic"] - arm_arrays["A2_First8_adapted"]["topic"])
    b_h4a_raw_top = paired_bootstrap(arm_arrays["A4_Llama_ZeroShot"]["topic"] - arm_arrays["A2_First8_raw"]["topic"])
    b_h4b_top = paired_bootstrap(arm_arrays["A4_Llama_ZeroShot"]["topic"] - arm_arrays["A2_Keywords8_adapted"]["topic"])
    b_h4b_raw_top = paired_bootstrap(arm_arrays["A4_Llama_ZeroShot"]["topic"] - arm_arrays["A2_Keywords8_raw"]["topic"])
    h4a_pass = bool(b_h4a_top["mean"] > 0.0 and b_h4a_top["p_two"] < 0.05)
    h4b_pass = bool(b_h4b_top["mean"] > 0.0 and b_h4b_top["p_two"] < 0.05)

    # H5a & H5b (target concept drop relative to matched random ablation)
    # Drop = (unedited - ablated) OR direct (random_ablated - target_ablated) on concept_present!
    t5_excess_drop = surg_arrays["random_top5_ablated"]["concept_present"] - surg_arrays["top5_ablated"]["concept_present"]
    t5_unrel_drop = surg_arrays["random_top5_ablated"]["unrelated_retained"] - surg_arrays["top5_ablated"]["unrelated_retained"]
    b_h5a_drop = paired_bootstrap(t5_excess_drop)
    b_h5a_unrel = paired_bootstrap(t5_unrel_drop)
    h5a_pass = bool(b_h5a_drop["mean"] >= 0.15 and b_h5a_drop["p_two"] < 0.01 and b_h5a_unrel["mean"] <= 0.10)

    cl_excess_drop = surg_arrays["random_cluster_ablated"]["concept_present"] - surg_arrays["cluster_ablated"]["concept_present"]
    cl_unrel_drop = surg_arrays["random_cluster_ablated"]["unrelated_retained"] - surg_arrays["cluster_ablated"]["unrelated_retained"]
    b_h5b_drop = paired_bootstrap(cl_excess_drop)
    b_h5b_unrel = paired_bootstrap(cl_unrel_drop)
    cl_fluent = float(surg_arrays["cluster_ablated"]["fluent"].mean())
    h5b_pass = bool(b_h5b_drop["mean"] >= 0.20 and b_h5b_drop["p_two"] < 0.01 and cl_fluent >= 0.85)

    # Brier Calibration (Locked PREREG v0.2 Table)
    verdicts = {
        "SN_H1": {"pass": h1_pass, "agent_p": 0.90, "codex_p": 0.65},
        "SN_H2": {"pass": h2_pass, "agent_p": 0.65, "codex_p": 0.35},
        "SN_H3": {"pass": h3_pass, "agent_p": 0.60, "codex_p": 0.25},
        "SN_H4a": {"pass": h4a_pass, "agent_p": 0.60, "codex_p": 0.55},
        "SN_H4b": {"pass": h4b_pass, "agent_p": 0.30, "codex_p": 0.25},
        "SN_H5a": {"pass": h5a_pass, "agent_p": 0.30, "codex_p": 0.15},
        "SN_H5b": {"pass": h5b_pass, "agent_p": 0.55, "codex_p": 0.35},
    }
    agent_brier = float(np.mean([(v["agent_p"] - float(v["pass"])) ** 2 for v in verdicts.values()]))
    codex_brier = float(np.mean([(v["codex_p"] - float(v["pass"])) ** 2 for v in verdicts.values()]))

    final = {
        "arm_rates": arm_rates,
        "domain_breakdown": dom_breakdown,
        "surgery_rates": surg_rates,
        "hypotheses": {
            "SN_H1": {"pass": h1_pass, "nll_lift": b_h1_nll, "topic_lift": b_h1_top},
            "SN_H2": {
                "pass": h2_pass,
                "nll_lift": b_h2_nll,
                "topic_lift": b_h2_top,
                "retention_nll": ret_nll,
                "retention_topic": ret_top,
                "retention_margin_60pct_nll": b_h2_ret_nll,
                "retention_margin_60pct_topic": b_h2_ret_top,
            },
            "SN_H3": {
                "pass": h3_pass,
                "interaction_nll": b_h3_int_nll,
                "interaction_topic": b_h3_int_top,
                "direct_llama_u_minus_nu_nll": nll_stats["SN_H3_direct_llama_u_minus_nu"],
                "direct_llama_u_minus_nu_topic": b_h3_direct_top,
                "cells_topic_lift": {
                    "Gemma_Univ625": float(u_g_top.mean()),
                    "Llama_Univ625": float(u_l_top.mean()),
                    "Gemma_NonUniv625": float(nu_g_top.mean()),
                    "Llama_NonUniv625": float(nu_l_top.mean()),
                },
            },
            "SN_H4a": {"pass": h4a_pass, "vs_first8_adapted_topic": b_h4a_top, "vs_first8_raw_topic": b_h4a_raw_top, "vs_first8_adapted_nll": nll_stats["SN_H4_llama_vs_first8_adapted"]},
            "SN_H4b": {"pass": h4b_pass, "vs_kw8_adapted_topic": b_h4b_top, "vs_kw8_raw_topic": b_h4b_raw_top, "vs_kw8_adapted_nll": nll_stats["SN_H4_llama_vs_kw8_adapted"]},
            "SN_H5a": {"pass": h5a_pass, "excess_concept_drop": b_h5a_drop, "unrelated_drop": b_h5a_unrel},
            "SN_H5b": {"pass": h5b_pass, "excess_concept_drop": b_h5b_drop, "unrelated_drop": b_h5b_unrel, "cluster_fluent": cl_fluent},
        },
        "brier": {"verdicts": verdicts, "agent_brier": agent_brier, "codex_brier": codex_brier},
    }
    json.dump(final, (res_dir / "final_scored_results.json").open("w", encoding="utf-8"), indent=2)

    print("\n================ SPARSE NEURALESE v0.2 FINAL RESULTS ================")
    for arm, st in arm_rates.items():
        print(f"  {arm:26s} | NLL={st['nll']:.4f} | topic={st['topic_match']*100:5.1f}% | detail={st['detail_match']*100:5.1f}% | faithful={st['hallucination_free']*100:5.1f}% | fluent={st['fluent']*100:5.1f}%")
    print("\n--- SN-H5 CONCEPT SURGERY (n=80) ---")
    for sarm, st in surg_rates.items():
        print(f"  {sarm:26s} | target_concept={st['target_concept_present']*100:5.1f}% | unrelated_ret={st['unrelated_detail_retained']*100:5.1f}% | fluent={st['fluent']*100:5.1f}%")
    print("\n--- LOCKED HYPOTHESIS VERDICTS ---")
    for k, v in verdicts.items():
        print(f"  {k:8s}: {'PASS' if v['pass'] else 'FAIL'}  (Agent {v['agent_p']:.2f} | Codex {v['codex_p']:.2f})")
    print(f"  Brier Score -> Agent: {agent_brier:.4f} | Codex: {codex_brier:.4f}")


if __name__ == "__main__":
    main()
