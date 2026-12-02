#!/usr/bin/env python3
"""
PlatonicScope Full-Atlas Concept Labeling Pipeline (Claude Haiku 5.5 Batch API)

Stages:
  1. fetch   : Bulk-download Neuronpedia S3 datasets for gemma-3-4b-it/22-gemmascope-2-res-16k
               and extract compact evidence packets + held-out snippets for all 8,081 active features.
  2. pilot   : Run a 10-feature blinded smoke test on claude-haiku-5-5 (via `ant`) to verify
               schema compliance, token usage, latency, and label quality.
  3. submit  : Build & submit the full 8,081-feature blinded Batch API job(s) via `ant messages:batches`.
  4. collect : Poll/retrieve completed batch results, validate JSON, merge with atlas & Neuronpedia
               baseline (kept strictly hidden during labeling), and write results/atlas_concept_labels.json.
  5. audit   : Run a 200-feature stratified blinded detection test on strictly held-out snippets
               (real vs decoy) via Batch API to quantify objective label fidelity.
  6. cluster : Build a 2-level semantic hierarchy (macro themes -> sub-clusters) + full-atlas
               unbiased taxonomy enrichment statistics across all quadrants (PS-H3 at N=8,081).
  7. viewer  : Bake all 8,081 labels, summaries, domains, abstraction tiers, monosemanticity scores,
               and top snippets into viewer/atlas_data.json for instant static GitHub Pages search.
"""
import argparse
import concurrent.futures
import gzip
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ATLAS_PATH = ROOT / "viewer" / "atlas_data.json"
DEFAULT_CACHE = Path(
    "/home/aureal/.gemini/antigravity-cli/brain/9f24ba59-8a17-4626-bd99-142a9b492206/scratch/labeling_cache"
)
S3_BASE = "https://neuronpedia-datasets.s3.us-east-1.amazonaws.com"
S3_PREFIX = "v1/gemma-3-4b-it/22-gemmascope-2-res-16k/"
MODEL_ID = "claude-haiku-5-5"

ABSTRACTION_ENUM = [
    "token_surface",
    "syntax_format",
    "entity_concrete",
    "semantic_concept",
    "discourse_pragmatic",
    "code_math_formal",
    "multilingual",
    "unclear_polysemantic",
]

DOMAIN_ENUM = [
    "general_language",
    "code",
    "math_logic",
    "science_medicine",
    "finance_law_politics",
    "everyday_physical",
    "fiction_narrative",
    "dialogue_assistant",
    "culture_media_sports",
    "geography_history",
    "multilingual",
    "formatting_meta",
]

MECHANISM_ENUM = ["input_pattern", "next_token_logit", "both"]

LABEL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "label",
        "summary",
        "abstraction",
        "domain",
        "mechanism",
        "monosemanticity",
    ],
    "properties": {
        "label": {
            "type": "string",
            "description": "Crisp 3-7 word canonical concept name. No filler like 'References to' or 'Activates on'.",
        },
        "summary": {
            "type": "string",
            "description": "One concise sentence describing what triggers the feature and any notable secondary sense.",
        },
        "abstraction": {"type": "string", "enum": ABSTRACTION_ENUM},
        "domain": {"type": "string", "enum": DOMAIN_ENUM},
        "mechanism": {"type": "string", "enum": MECHANISM_ENUM},
        "monosemanticity": {
            "type": "integer",
            "description": "1=noisy/unrelated contexts, 2=broadly polysemantic, 3=coherent with some bleed/secondary sense, 4=clear single concept, 5=razor-sharp monosemantic concept across top and boundary contexts.",
        },
    },
}

SYSTEM_PROMPT = """You are an expert mechanistic interpretability researcher labeling Sparse Autoencoder (SAE) features from a language model's middle residual stream (Layer 22).

For each feature, you are given:
1. Top-activating text windows (highest activations) and boundary-activating text windows (moderate/lower activations). Inside each window, the peak activating token is wrapped in `[[...]]` and other strongly activating tokens (>=40% of window peak) are wrapped in `<<...>>`.
2. Top positive and negative output logit tokens (`pos_logits` / `neg_logits`) — the tokens whose next-token probability increases or decreases most when this feature fires.

Rules for producing a high-precision, faithful label:
- Synthesize BOTH the activating contexts (especially what is consistent across top AND boundary contexts) AND the output logit tokens.
- Look carefully for whether the feature is:
  * `token_surface`: fires mainly on a specific word, subword, punctuation, or lexical surface form regardless of deeper meaning.
  * `syntax_format`: fires on grammatical structure, punctuation roles, markdown/list formatting, sentence boundaries, or syntactic slots.
  * `entity_concrete`: fires on specific named entities, places, people, organizations, brands, dates, or concrete proper-noun categories.
  * `semantic_concept`: fires on an abstract or concrete semantic concept/topic across varied phrasing.
  * `discourse_pragmatic`: fires on rhetorical stance, assistant/user dialogue acts, hedging, refusal, emphasis, reasoning transitions, or tone.
  * `code_math_formal`: fires on programming syntax/semantics, algorithms, mathematical notation, equations, or formal logic.
  * `multilingual`: fires specifically on non-English text, scripts, or cross-lingual phenomena.
  * `unclear_polysemantic`: contexts appear unrelated or too mixed to summarize honestly.
- `mechanism`:
  * `input_pattern` if activating contexts are cleanly unified while `pos_logits` look noisy/generic.
  * `next_token_logit` if `pos_logits` cleanly predict a specific next token/word class while activating contexts mainly share the preceding context.
  * `both` if both the triggering context and promoted next tokens clearly align on the concept.
- `label`: 3 to 7 words, crisp noun phrase or concept title. NEVER start with "Activates on", "Fires on", "References to", "Mentions of", "Words related to", or "This feature". Good examples: "Python module imports", "Dollar amounts and monetary prices", "Assistant refusal of unsafe requests", "Plural number magnitude units (thousands/millions)".
- `monosemanticity` (integer 1-5): Be honest and calibrated. Only assign 5 if BOTH top and boundary contexts reflect one sharp concept. Assign 1-2 if contexts jump between unrelated topics.

Return strictly valid JSON matching the requested schema."""


def load_active_features():
    atlas = json.loads(ATLAS_PATH.read_text())
    feats = {int(f["id"]): f for f in atlas["features"]}
    return atlas, feats


def list_s3_keys(prefix: str):
    keys = []
    token = None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}"
        if token:
            url += f"&continuation-token={urllib.request.quote(token, safe='')}"
        xml_data = urllib.request.urlopen(url, timeout=30).read()
        root = ET.fromstring(xml_data)
        for c in root.findall("s3:Contents", ns):
            keys.append(c.find("s3:Key", ns).text)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", ns).text
        else:
            break
    return keys


def format_activation_snippet(act: dict, left: int = 20, right: int = 16) -> dict:
    toks = act.get("tokens") or []
    vals = act.get("values") or []
    mx = float(act.get("maxValue") or 0.0)
    peak = int(act.get("maxValueTokenIndex") or 0)
    if not toks or not vals or mx <= 0:
        return {"max_val": round(mx, 1), "text": "", "peak_tok": ""}
    peak = max(0, min(peak, len(toks) - 1))
    lo = max(0, peak - left)
    hi = min(len(toks), peak + right + 1)
    parts = []
    for i in range(lo, hi):
        t = toks[i].replace("▁", " ").replace("\r", "")
        v = vals[i] if i < len(vals) else 0.0
        if i == peak:
            parts.append(f"[[{t}]]")
        elif v >= 0.40 * mx:
            parts.append(f"<<{t}>>")
        else:
            parts.append(t)
    text = "".join(parts).strip()
    # Collapse excessive newlines/spaces slightly for compact prompts
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    peak_tok = toks[peak].replace("▁", " ")
    return {"max_val": round(mx, 1), "text": text, "peak_tok": peak_tok}


def fetch_url_bytes(url: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PlatonicScope/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def cmd_fetch(args):
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    _, active_feats = load_active_features()
    active_ids = set(active_feats.keys())
    print(f"Target active features: {len(active_ids)}", flush=True)

    keys = list_s3_keys(S3_PREFIX)
    feat_keys = sorted(k for k in keys if "/features/batch-" in k)
    exp_keys = sorted(k for k in keys if "/explanations/batch-" in k)
    act_keys = sorted(k for k in keys if "/activations/batch-" in k)
    print(
        f"Found S3 batches: features={len(feat_keys)}, explanations={len(exp_keys)}, activations={len(act_keys)}",
        flush=True,
    )

    # 1. Features metadata (pos_str, neg_str, frac_nonzero, maxActApprox)
    feat_meta_path = cache / "s3_features.json"
    if feat_meta_path.exists() and not args.force:
        print(f"Reusing {feat_meta_path}", flush=True)
        feat_meta = json.loads(feat_meta_path.read_text())
    else:
        feat_meta = {}

        def proc_feat(key):
            raw = fetch_url_bytes(f"{S3_BASE}/{key}")
            out = {}
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
                for line in f:
                    d = json.loads(line)
                    fid = int(d["index"])
                    if fid in active_ids:
                        out[str(fid)] = {
                            "max_act": round(float(d.get("maxActApprox") or 0.0), 2),
                            "frac_nonzero": round(float(d.get("frac_nonzero") or 0.0), 6),
                            "pos_str": (d.get("pos_str") or [])[:12],
                            "pos_values": [round(float(x), 3) for x in (d.get("pos_values") or [])[:12]],
                            "neg_str": (d.get("neg_str") or [])[:8],
                            "neg_values": [round(float(x), 3) for x in (d.get("neg_values") or [])[:8]],
                        }
            return out

        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(proc_feat, feat_keys):
                feat_meta.update(res)
        feat_meta_path.write_text(json.dumps(feat_meta))
        print(f"Extracted features metadata: {len(feat_meta)}/{len(active_ids)} in {time.time()-t0:.1f}s", flush=True)

    # 2. Existing Neuronpedia explanations + embeddings (STRICTLY HIDDEN from Haiku; kept for audit/clustering)
    np_exp_path = cache / "s3_np_explanations.json"
    np_emb_path = cache / "s3_np_embeddings.json"
    if np_exp_path.exists() and np_emb_path.exists() and not args.force:
        print(f"Reusing {np_exp_path}", flush=True)
    else:
        np_exp = {}
        np_emb = {}

        def proc_exp(key):
            raw = fetch_url_bytes(f"{S3_BASE}/{key}")
            e_out, emb_out = {}, {}
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
                for line in f:
                    d = json.loads(line)
                    fid = int(d["index"])
                    if fid in active_ids:
                        k = str(fid)
                        # Prefer first non-empty description
                        desc = (d.get("description") or "").strip()
                        if desc and k not in e_out:
                            e_out[k] = {
                                "description": desc,
                                "model": d.get("explanationModelName"),
                                "type": d.get("typeName"),
                            }
                            if d.get("embedding"):
                                emb_out[k] = [round(float(x), 5) for x in d["embedding"]]
            return e_out, emb_out

        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for e_out, emb_out in ex.map(proc_exp, exp_keys):
                for k, v in e_out.items():
                    if k not in np_exp:
                        np_exp[k] = v
                for k, v in emb_out.items():
                    if k not in np_emb:
                        np_emb[k] = v
        np_exp_path.write_text(json.dumps(np_exp))
        np_emb_path.write_text(json.dumps(np_emb))
        print(
            f"Extracted Neuronpedia baseline explanations: {len(np_exp)}/{len(active_ids)}, "
            f"embeddings: {len(np_emb)} in {time.time()-t0:.1f}s",
            flush=True,
        )

    # 3. Activations (split deterministically into train_snippets for Haiku & heldout_snippets for detection audit)
    acts_path = cache / "s3_activations_split.json"
    if acts_path.exists() and not args.force:
        print(f"Reusing {acts_path}", flush=True)
    else:
        acts_all = {}

        def proc_act(key):
            raw = fetch_url_bytes(f"{S3_BASE}/{key}")
            per_f = defaultdict(list)
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
                for line in f:
                    d = json.loads(line)
                    fid = int(d["index"])
                    if fid in active_ids:
                        per_f[fid].append(d)
            out = {}
            for fid, items in per_f.items():
                items.sort(key=lambda x: float(x.get("maxValue") or 0.0), reverse=True)
                formatted = [format_activation_snippet(a) for a in items]
                formatted = [s for s in formatted if s["text"]]
                n = len(formatted)
                # Deterministic split:
                # Labeling sees: top 5 (indices 0..4) + 3 spread across mid/lower quantiles
                # Held-out audit gets: remaining indices (never shown during labeling!)
                if n >= 12:
                    label_idx = [0, 1, 2, 3, 4, n // 2, (2 * n) // 3, n - 2]
                elif n >= 8:
                    label_idx = [0, 1, 2, 3, n // 2, n - 1]
                else:
                    label_idx = list(range(min(6, n)))
                label_set = set(label_idx)
                label_snips = [formatted[i] for i in label_idx if i < n]
                heldout_snips = [formatted[i] for i in range(n) if i not in label_set]
                out[str(fid)] = {
                    "n_total": n,
                    "label_snips": label_snips,
                    "heldout_snips": heldout_snips,
                }
            return out

        t0 = time.time()
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(proc_act, k) for k in act_keys]
            for fut in concurrent.futures.as_completed(futs):
                acts_all.update(fut.result())
                done += 1
                if done % 8 == 0 or done == len(act_keys):
                    print(f"  activations batches processed: {done}/{len(act_keys)} ({len(acts_all)} feats, {time.time()-t0:.1f}s)", flush=True)
        acts_path.write_text(json.dumps(acts_all))
        print(f"Saved split activations for {len(acts_all)}/{len(active_ids)} features in {time.time()-t0:.1f}s", flush=True)


def build_feature_prompt(fid: int, fmeta: dict, fact: dict) -> str:
    """Build compact, strictly blinded evidence card (NO quadrant, NO transfer scores, NO Neuronpedia label)."""
    pos = [t.replace("▁", " ") for t in fmeta.get("pos_str", [])[:10]]
    neg = [t.replace("▁", " ") for t in fmeta.get("neg_str", [])[:5]]
    snips = fact.get("label_snips", [])
    max_act = fmeta.get("max_act", 0.0)
    frac = fmeta.get("frac_nonzero", 0.0)

    lines = [
        f"Feature #{fid} | density={frac:.5f} | max_act={max_act:.1f}",
        f"pos_logits: {json.dumps(pos, ensure_ascii=False)}",
        f"neg_logits: {json.dumps(neg, ensure_ascii=False)}",
        "",
        "Activating contexts (first 5 = peak, last 3 = mid/boundary quantiles; [[peak]], <<>=40%>>):",
    ]
    for i, s in enumerate(snips):
        tier = "TOP" if i < 5 else "MID/BOUNDARY"
        # Clean whitespace slightly while preserving structure
        txt = s["text"].replace("\n", "\\n")
        if len(txt) > 260:
            txt = txt[:260] + "..."
        lines.append(f"[{i+1} {tier} act={s['max_val']:.1f}] {txt}")
    return "\n".join(lines)


def make_message_params(user_prompt: str, max_tokens: int = 1536, effort: str = "low", cache_ttl: str = "1h") -> dict:
    return {
        "model": MODEL_ID,
        "max_tokens": max_tokens,
        "system": [
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral", "ttl": cache_ttl},
            }
        ],
        "output_config": {
            "effort": effort,
            "format": {
                "type": "json_schema",
                "schema": LABEL_SCHEMA,
            },
        },
        "messages": [{"role": "user", "content": user_prompt}],
    }


def run_ant(args_list: list, stdin_obj=None, fmt: str = "json"):
    cmd = ["ant", "--format", fmt] + args_list
    inp = json.dumps(stdin_obj).encode("utf-8") if stdin_obj is not None else None
    p = subprocess.run(cmd, input=inp, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(
            f"ant failed ({p.returncode}): {p.stderr.decode('utf-8', 'replace')[:1000]}\n"
            f"stdout: {p.stdout.decode('utf-8', 'replace')[:500]}"
        )
    out_txt = p.stdout.decode("utf-8", "replace").strip()
    if fmt == "json":
        return json.loads(out_txt)
    return out_txt


def cmd_submit(args):
    cache = Path(args.cache_dir)
    _, active_feats = load_active_features()
    feat_meta = json.loads((cache / "s3_features.json").read_text())
    acts_split = json.loads((cache / "s3_activations_split.json").read_text())

    fids = sorted(active_feats.keys())
    if args.limit:
        fids = fids[: args.limit]

    chunk_size = args.chunk_size
    batch_records = []
    for ci in range(0, len(fids), chunk_size):
        chunk = fids[ci : ci + chunk_size]
        requests = []
        for fid in chunk:
            k = str(fid)
            prompt = build_feature_prompt(fid, feat_meta.get(k, {}), acts_split.get(k, {}))
            requests.append(
                {
                    "custom_id": f"feat_{fid}",
                    "params": make_message_params(prompt, max_tokens=1536, effort=args.effort, cache_ttl="1h"),
                }
            )
        payload = {"requests": requests}
        payload_path = cache / f"batch_payload_{ci // chunk_size}.json"
        payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        payload_path.write_bytes(payload_bytes)
        print(
            f"Submitting chunk {ci // chunk_size + 1}: {len(chunk)} features "
            f"({len(payload_bytes)/1e6:.2f} MB)...",
            flush=True,
        )
        p = subprocess.run(
            ["ant", "--format", "json", "messages:batches", "create"],
            input=payload_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if p.returncode != 0:
            raise RuntimeError(
                f"Batch create failed ({p.returncode}): {p.stderr.decode('utf-8', 'replace')[:1500]}\n"
                f"stdout: {p.stdout.decode('utf-8', 'replace')[:500]}"
            )
        resp = json.loads(p.stdout.decode("utf-8"))
        print(
            f"  Created batch id={resp['id']} status={resp['processing_status']} "
            f"counts={resp.get('request_counts')}",
            flush=True,
        )
        batch_records.append(
            {
                "chunk_idx": ci // chunk_size,
                "n_requests": len(chunk),
                "batch_id": resp["id"],
                "created_at": resp.get("created_at"),
                "response": resp,
            }
        )

    manifest_path = cache / "batch_manifest.json"
    manifest_path.write_text(json.dumps({"model": MODEL_ID, "effort": args.effort, "batches": batch_records}, indent=2))
    print(f"Saved batch manifest to {manifest_path}", flush=True)


def cmd_status(args):
    cache = Path(args.cache_dir)
    manifest = json.loads((cache / args.manifest).read_text())
    all_ended = True
    for b in manifest["batches"]:
        bid = b["batch_id"]
        resp = run_ant(["messages:batches", "retrieve", "--message-batch-id", bid])
        st = resp.get("processing_status")
        cnt = resp.get("request_counts", {})
        print(f"Batch {bid} (chunk {b['chunk_idx']}): status={st} counts={cnt}", flush=True)
        if st != "ended":
            all_ended = False
    if all_ended:
        print("ALL_ENDED=true", flush=True)
    else:
        print("ALL_ENDED=false", flush=True)


def cmd_collect(args):
    cache = Path(args.cache_dir)
    manifest = json.loads((cache / "batch_manifest.json").read_text())
    _, active_feats = load_active_features()
    np_exp = json.loads((cache / "s3_np_explanations.json").read_text())
    feat_meta = json.loads((cache / "s3_features.json").read_text())

    labels = {}
    errors = []
    usage_totals = Counter()
    stop_reasons = Counter()

    for b in manifest["batches"]:
        bid = b["batch_id"]
        raw_path = cache / f"results_{bid}.jsonl"
        if not raw_path.exists() or args.force:
            print(f"Downloading results for {bid}...", flush=True)
            txt = run_ant(
                ["messages:batches", "results", "--message-batch-id", bid, "--max-items", "-1"],
                fmt="jsonl",
            )
            raw_path.write_text(txt)
        else:
            txt = raw_path.read_text()

        n_lines = 0
        for line in txt.splitlines():
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            obj = json.loads(line)
            cid = obj["custom_id"]
            fid = int(cid.split("_")[1])
            res = obj.get("result", {})
            if res.get("type") != "succeeded":
                errors.append({"fid": fid, "type": res.get("type"), "error": res.get("error")})
                continue
            msg = res["message"]
            stop_reasons[msg.get("stop_reason")] += 1
            u = msg.get("usage", {})
            for uk in ["input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"]:
                usage_totals[uk] += int(u.get(uk, 0))
            tblocks = [blk["text"] for blk in msg.get("content", []) if blk.get("type") == "text"]
            try:
                parsed = json.loads(tblocks[0])
            except Exception as e:
                errors.append({"fid": fid, "type": "json_parse_error", "error": str(e), "raw": tblocks[:1]})
                continue
            af = active_feats[fid]
            k = str(fid)
            labels[k] = {
                "fid": fid,
                "quadrant": af["q"],
                "r_scale": af["rs"],
                "r_qwen": af["rq"],
                "r_llama": af["rl"],
                "ap_scale": af["aps"],
                "ap_qwen": af["apq"],
                "ap_llama": af["apl"],
                "prev": af["prev"],
                "docs": af["docs"],
                "label": parsed["label"].strip(),
                "summary": parsed["summary"].strip(),
                "abstraction": parsed["abstraction"],
                "domain": parsed["domain"],
                "mechanism": parsed["mechanism"],
                "monosemanticity": int(parsed["monosemanticity"]),
                "neuronpedia_baseline": np_exp.get(k, {}).get("description"),
                "pos_tokens": feat_meta.get(k, {}).get("pos_str", [])[:8],
                "neg_tokens": feat_meta.get(k, {}).get("neg_str", [])[:4],
            }
        print(f"  Parsed {n_lines} rows from {bid}", flush=True)

    print(
        f"Collected {len(labels)}/{len(active_feats)} labels, errors={len(errors)}, "
        f"stop_reasons={dict(stop_reasons)}",
        flush=True,
    )
    print(f"Total token usage: {dict(usage_totals)}", flush=True)

    # Save master results artifact
    out_path = ROOT / "results" / "atlas_concept_labels.json"
    out_payload = {
        "meta": {
            "model": MODEL_ID,
            "effort": manifest.get("effort"),
            "blinded_to_quadrant": True,
            "blinded_to_neuronpedia": True,
            "sae": "google/gemma-scope-2-4b-it layer_22_width_16k_l0_medium",
            "n_active_target": len(active_feats),
            "n_labeled": len(labels),
            "n_errors": len(errors),
            "usage_totals": dict(usage_totals),
            "stop_reasons": dict(stop_reasons),
            "batch_ids": [b["batch_id"] for b in manifest["batches"]],
        },
        "features": labels,
        "errors": errors,
    }
    out_path.write_text(json.dumps(out_payload, indent=1, ensure_ascii=False))
    print(f"Wrote {out_path} ({out_path.stat().st_size/1e6:.2f} MB)", flush=True)


def cmd_pilot(args):
    cache = Path(args.cache_dir)
    _, active_feats = load_active_features()
    feat_meta = json.loads((cache / "s3_features.json").read_text())
    acts_split = json.loads((cache / "s3_activations_split.json").read_text())
    np_exp = json.loads((cache / "s3_np_explanations.json").read_text())

    # Pick 10 diverse features across quadrants (including known landmarks to sanity check quality)
    by_q = defaultdict(list)
    for fid, f in active_feats.items():
        by_q[f["q"]].append(fid)
    rng = random.Random(42)
    sample_ids = [1541, 6804, 14266, 2948]  # known semantic/gemma-only/disagree landmarks
    for q in ["Q_Universal", "Q_Universal", "Q_Partial", "Q_LocalNone", "Q_Uncertain", "Q_CrossDisagree"]:
        cands = [x for x in by_q[q] if x not in sample_ids]
        if cands:
            sample_ids.append(rng.choice(cands))
    sample_ids = sample_ids[: args.n]

    print(f"Running {len(sample_ids)}-feature blinded pilot on {MODEL_ID} (effort={args.effort})...", flush=True)
    tot_in, tot_out, tot_cache_r, tot_cache_w = 0, 0, 0, 0
    results = []
    for fid in sample_ids:
        k = str(fid)
        prompt = build_feature_prompt(fid, feat_meta.get(k, {}), acts_split.get(k, {}))
        params = make_message_params(prompt, max_tokens=1024, effort=args.effort)
        resp = run_ant(["messages", "create"], stdin_obj=params)
        u = resp.get("usage", {})
        tot_in += u.get("input_tokens", 0)
        tot_out += u.get("output_tokens", 0)
        tot_cache_r += u.get("cache_read_input_tokens", 0)
        tot_cache_w += u.get("cache_creation_input_tokens", 0)
        text_blocks = [b["text"] for b in resp.get("content", []) if b.get("type") == "text"]
        parsed = json.loads(text_blocks[0]) if text_blocks else {}
        np_desc = np_exp.get(k, {}).get("description", "(none)")
        rec = {
            "fid": fid,
            "q": active_feats[fid]["q"],
            "haiku": parsed,
            "neuronpedia_hidden": np_desc,
            "usage": u,
            "stop_reason": resp.get("stop_reason"),
        }
        results.append(rec)
        print(
            f"  #{fid:5d} [{active_feats[fid]['q']:15s}] "
            f"Haiku: {parsed.get('label')!r} ({parsed.get('abstraction')}/{parsed.get('domain')}/m={parsed.get('monosemanticity')}/{parsed.get('mechanism')})\n"
            f"         NP(hidden): {np_desc!r}\n"
            f"         Summary: {parsed.get('summary')}",
            flush=True,
        )
    (cache / "pilot_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    n = len(sample_ids)
    avg_in = (tot_in + tot_cache_r + tot_cache_w) / n
    avg_out = tot_out / n
    print(f"\nPilot summary (n={n}): avg_total_in={avg_in:.0f} tok, avg_out={avg_out:.0f} tok (cache_r={tot_cache_r}, cache_w={tot_cache_w})", flush=True)
    print(f"Projected 8,081 features: ~{8081*avg_in/1e6:.2f}M in, ~{8081*avg_out/1e6:.2f}M out", flush=True)


AUDIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["matching_indices"],
    "properties": {
        "matching_indices": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "List of snippet numbers (1-8) that match the described feature and would strongly activate it.",
        }
    },
}

AUDIT_SYSTEM = """You are evaluating whether a Sparse Autoencoder (SAE) feature description accurately predicts which unseen text windows activate that feature.

You will be given:
- A feature description (either a short label + 1-sentence summary, or a short baseline phrase).
- 8 numbered short text windows (1 to 8) with NO activation highlights. Some of them genuinely activate this feature and some are random decoys from unrelated features.

Select ALL snippet numbers (1 through 8) that clearly contain the exact pattern, token/syntax trigger, or semantic concept described. Be precise—do not include decoys that only vaguely overlap. Return strictly valid JSON."""


def strip_highlights(text: str) -> str:
    return text.replace("[[", "").replace("]]", "").replace("<<", "").replace(">>", "")


def cmd_audit_submit(args):
    cache = Path(args.cache_dir)
    labels_doc = json.loads((ROOT / "results" / "atlas_concept_labels.json").read_text())
    labels = labels_doc["features"]
    acts_split = json.loads((cache / "s3_activations_split.json").read_text())

    # Stratified 200-feature sample among features with >= 4 held-out snippets
    eligible_by_q = defaultdict(list)
    all_heldout_pool = []
    for k, rec in labels.items():
        ho = acts_split.get(k, {}).get("heldout_snips", [])
        if len(ho) >= 4:
            eligible_by_q[rec["quadrant"]].append(int(k))
            for s in ho[:4]:
                all_heldout_pool.append((int(k), strip_highlights(s["text"])))

    rng = random.Random(2026)
    quotas = {
        "Q_Universal": 100,
        "Q_Partial": 50,
        "Q_LocalNone": 20,
        "Q_Uncertain": 15,
        "Q_CrossDisagree": 10,
        "Q_GemmaOnly": 5,
    }
    sampled = []
    for q, n in quotas.items():
        pool = sorted(eligible_by_q[q])
        rng.shuffle(pool)
        sampled.extend(pool[:n])
    print(f"Sampled {len(sampled)} features for strictly held-out detection audit", flush=True)

    audit_spec = []
    requests = []
    for fid in sampled:
        k = str(fid)
        rec = labels[k]
        ho = acts_split[k]["heldout_snips"][:4]
        pos_texts = [strip_highlights(s["text"]) for s in ho]
        # Draw 4 decoy snippets from other features
        decoys = []
        used_fids = {fid}
        while len(decoys) < 4:
            dfid, dtxt = rng.choice(all_heldout_pool)
            if dfid not in used_fids and len(dtxt) > 25:
                used_fids.add(dfid)
                decoys.append(dtxt)
        items = [(True, t) for t in pos_texts] + [(False, t) for t in decoys]
        rng.shuffle(items)
        gold_indices = [i + 1 for i, (is_pos, _) in enumerate(items) if is_pos]
        snips_block = "\n".join(
            f"[{i+1}] {t.replace(chr(10), ' ')[:260]}" for i, (_, t) in enumerate(items)
        )
        audit_spec.append(
            {
                "fid": fid,
                "quadrant": rec["quadrant"],
                "monosemanticity": rec["monosemanticity"],
                "abstraction": rec["abstraction"],
                "domain": rec["domain"],
                "has_np": bool(rec.get("neuronpedia_baseline")),
                "gold_indices": gold_indices,
            }
        )

        # Request A: Haiku 5.5 label + summary
        prompt_h = (
            f"Feature description:\nLabel: {rec['label']}\nSummary: {rec['summary']}\n\n"
            f"Unseen text windows:\n{snips_block}"
        )
        requests.append(
            {
                "custom_id": f"aud_haiku_{fid}",
                "params": {
                    "model": MODEL_ID,
                    "max_tokens": 512,
                    "system": [
                        {
                            "type": "text",
                            "text": AUDIT_SYSTEM,
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                    "output_config": {
                        "effort": "low",
                        "format": {"type": "json_schema", "schema": AUDIT_SCHEMA},
                    },
                    "messages": [{"role": "user", "content": prompt_h}],
                },
            }
        )

        # Request B: Neuronpedia baseline (if present) on exact same 8 windows
        if rec.get("neuronpedia_baseline"):
            prompt_np = (
                f"Feature description:\nLabel: {rec['neuronpedia_baseline']}\n\n"
                f"Unseen text windows:\n{snips_block}"
            )
            requests.append(
                {
                    "custom_id": f"aud_np_{fid}",
                    "params": {
                        "model": MODEL_ID,
                        "max_tokens": 512,
                        "system": [
                            {
                                "type": "text",
                                "text": AUDIT_SYSTEM,
                                "cache_control": {"type": "ephemeral", "ttl": "1h"},
                            }
                        ],
                        "output_config": {
                            "effort": "low",
                            "format": {"type": "json_schema", "schema": AUDIT_SCHEMA},
                        },
                        "messages": [{"role": "user", "content": prompt_np}],
                    },
                }
            )

    (cache / "audit_spec.json").write_text(json.dumps(audit_spec, indent=2))
    payload_bytes = json.dumps({"requests": requests}, ensure_ascii=False).encode("utf-8")
    print(f"Submitting audit batch: {len(requests)} requests ({len(payload_bytes)/1e6:.2f} MB)...", flush=True)
    p = subprocess.run(
        ["ant", "--format", "json", "messages:batches", "create"],
        input=payload_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if p.returncode != 0:
        raise RuntimeError(f"Audit batch failed: {p.stderr.decode('utf-8', 'replace')}")
    resp = json.loads(p.stdout.decode("utf-8"))
    manifest = {"model": MODEL_ID, "batches": [{"chunk_idx": 0, "batch_id": resp["id"], "n_requests": len(requests), "response": resp}]}
    (cache / "audit_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Created audit batch id={resp['id']} status={resp['processing_status']} counts={resp.get('request_counts')}", flush=True)


def score_detection(pred_indices, gold_indices):
    p = set(i for i in pred_indices if 1 <= i <= 8)
    g = set(gold_indices)
    tp = len(p & g)
    fp = len(p - g)
    fn = len(g - p)
    tn = len((set(range(1, 9)) - p) & (set(range(1, 9)) - g))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    tpr = tp / 4.0
    tnr = tn / 4.0
    bal_acc = 0.5 * (tpr + tnr)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1, "bal_acc": bal_acc}


def cmd_audit_collect(args):
    cache = Path(args.cache_dir)
    manifest = json.loads((cache / "audit_manifest.json").read_text())
    spec = json.loads((cache / "audit_spec.json").read_text())
    spec_by_id = {s["fid"]: s for s in spec}

    bid = manifest["batches"][0]["batch_id"]
    txt = run_ant(
        ["messages:batches", "results", "--message-batch-id", bid, "--max-items", "-1"],
        fmt="jsonl",
    )
    (cache / f"audit_results_{bid}.jsonl").write_text(txt)

    preds = {"haiku": {}, "np": {}}
    for line in txt.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        parts = obj["custom_id"].split("_")
        arm, fid = parts[1], int(parts[2])
        res = obj.get("result", {})
        if res.get("type") != "succeeded":
            continue
        tblocks = [b["text"] for b in res["message"].get("content", []) if b.get("type") == "text"]
        parsed = json.loads(tblocks[0])
        preds[arm][fid] = parsed.get("matching_indices", [])

    def summarize(rows):
        if not rows:
            return {}
        n = len(rows)
        return {
            "n": n,
            "mean_bal_acc": round(sum(r["bal_acc"] for r in rows) / n, 4),
            "mean_f1": round(sum(r["f1"] for r in rows) / n, 4),
            "mean_precision": round(sum(r["precision"] for r in rows) / n, 4),
            "mean_recall": round(sum(r["recall"] for r in rows) / n, 4),
        }

    haiku_rows, np_rows = [], []
    paired_h, paired_np = [], []
    by_quad = defaultdict(list)
    by_mono = defaultdict(list)
    per_feat = []

    for s in spec:
        fid = s["fid"]
        if fid not in preds["haiku"]:
            continue
        sh = score_detection(preds["haiku"][fid], s["gold_indices"])
        haiku_rows.append(sh)
        by_quad[s["quadrant"]].append(sh)
        by_mono[str(s["monosemanticity"])].append(sh)
        rec = {"fid": fid, "quadrant": s["quadrant"], "monosemanticity": s["monosemanticity"], "haiku": sh}
        if fid in preds["np"]:
            snp = score_detection(preds["np"][fid], s["gold_indices"])
            np_rows.append(snp)
            paired_h.append(sh)
            paired_np.append(snp)
            rec["neuronpedia"] = snp
        per_feat.append(rec)

    # Paired bootstrap 95% CI on Haiku - Neuronpedia balanced accuracy and F1
    rng = random.Random(42)
    n_pair = len(paired_h)
    diffs_acc, diffs_f1 = [], []
    if n_pair > 0:
        for _ in range(2000):
            idxs = [rng.randrange(n_pair) for _ in range(n_pair)]
            diffs_acc.append(sum(paired_h[i]["bal_acc"] - paired_np[i]["bal_acc"] for i in idxs) / n_pair)
            diffs_f1.append(sum(paired_h[i]["f1"] - paired_np[i]["f1"] for i in idxs) / n_pair)
        diffs_acc.sort()
        diffs_f1.sort()

    summary = {
        "n_evaluated": len(haiku_rows),
        "haiku_overall": summarize(haiku_rows),
        "haiku_by_quadrant": {q: summarize(v) for q, v in sorted(by_quad.items())},
        "haiku_by_monosemanticity": {m: summarize(v) for m, v in sorted(by_mono.items())},
        "paired_vs_neuronpedia": {
            "n_paired": n_pair,
            "haiku": summarize(paired_h),
            "neuronpedia": summarize(paired_np),
            "diff_bal_acc": round(summarize(paired_h).get("mean_bal_acc", 0) - summarize(paired_np).get("mean_bal_acc", 0), 4) if n_pair else None,
            "diff_bal_acc_95ci": [round(diffs_acc[50], 4), round(diffs_acc[1949], 4)] if n_pair else None,
            "diff_f1": round(summarize(paired_h).get("mean_f1", 0) - summarize(paired_np).get("mean_f1", 0), 4) if n_pair else None,
            "diff_f1_95ci": [round(diffs_f1[50], 4), round(diffs_f1[1949], 4)] if n_pair else None,
        },
        "per_feature": per_feat,
    }
    out_p = ROOT / "results" / "atlas_label_audit.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_feature"}, indent=2), flush=True)
    print(f"Saved audit results to {out_p}", flush=True)


def cmd_viewer(args):
    """Bake all 8,081 Haiku 5.5 labels, metadata, clusters, and compact top snippets into viewer/atlas_data.json."""
    cache = Path(args.cache_dir)
    atlas = json.loads(ATLAS_PATH.read_text())
    labels_doc = json.loads((ROOT / "results" / "atlas_concept_labels.json").read_text())
    labels = labels_doc["features"]
    acts_split = json.loads((cache / "s3_activations_split.json").read_text())
    tax_path = ROOT / "results" / "atlas_taxonomy_analysis.json"
    tax = json.loads(tax_path.read_text()) if tax_path.exists() else {}
    feat_clusters = tax.get("feature_subclusters", {})

    updated = 0
    for f in atlas["features"]:
        k = str(f["id"])
        rec = labels.get(k)
        if not rec:
            continue
        f["label"] = rec["label"]
        f["sum"] = rec["summary"]
        f["abs"] = rec["abstraction"]
        f["dom"] = rec["domain"]
        f["mech"] = rec["mechanism"]
        f["mono"] = rec["monosemanticity"]
        if rec.get("neuronpedia_baseline"):
            f["np"] = rec["neuronpedia_baseline"]
        if rec.get("pos_tokens"):
            f["pos"] = rec["pos_tokens"][:6]
        if k in feat_clusters:
            f["sub"] = feat_clusters[k]
        # Include 2 compact Neuronpedia top activating snippets if feature doesn't already have local snips
        if not f.get("snips"):
            ho_all = acts_split.get(k, {}).get("label_snips", [])[:2]
            if ho_all:
                f["nsnips"] = [
                    {"v": round(s["max_val"], 1), "t": s["text"][:180]}
                    for s in ho_all
                ]
        updated += 1

    atlas["labeling_meta"] = labels_doc["meta"]
    if tax:
        atlas["taxonomy"] = {
            k: v for k, v in tax.items() if k != "feature_subclusters"
        }
    audit_path = ROOT / "results" / "atlas_label_audit.json"
    if audit_path.exists():
        aud = json.loads(audit_path.read_text())
        atlas["audit"] = {k: v for k, v in aud.items() if k != "per_feature"}

    ATLAS_PATH.write_text(json.dumps(atlas, separators=(",", ":"), ensure_ascii=False))
    print(f"Updated {updated}/{len(atlas['features'])} features in {ATLAS_PATH} ({ATLAS_PATH.stat().st_size/1e6:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--force", action="store_true")

    p_pilot = sub.add_parser("pilot")
    p_pilot.add_argument("-n", type=int, default=10)
    p_pilot.add_argument("--effort", default="low")

    p_submit = sub.add_parser("submit")
    p_submit.add_argument("--effort", default="low")
    p_submit.add_argument("--chunk-size", type=int, default=4100)
    p_submit.add_argument("--limit", type=int, default=0)

    p_status = sub.add_parser("status")
    p_status.add_argument("--manifest", default="batch_manifest.json")

    p_collect = sub.add_parser("collect")
    p_collect.add_argument("--force", action="store_true")

    sub.add_parser("audit-submit")
    sub.add_parser("audit-collect")
    sub.add_parser("viewer")

    args = ap.parse_args()
    if args.cmd == "fetch":
        cmd_fetch(args)
    elif args.cmd == "pilot":
        cmd_pilot(args)
    elif args.cmd == "submit":
        cmd_submit(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "audit-submit":
        cmd_audit_submit(args)
    elif args.cmd == "audit-collect":
        cmd_audit_collect(args)
    elif args.cmd == "viewer":
        cmd_viewer(args)


if __name__ == "__main__":
    main()
