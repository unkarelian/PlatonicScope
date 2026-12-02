#!/usr/bin/env python3
"""
Blinded Claude Haiku 5.5 Batch Labeler for Post-Gemma-3 Universal Frontier Delta_2k SAE Features.
Labels `results/delta2k_annot_packets.json` strictly blinded to model/era scores,
using the exact same schema as `label_atlas_concepts.py`.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

MODEL_ID = "claude-haiku-5-5"
ROOT = Path(__file__).resolve().parent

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

DELTA_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "summary", "abstraction", "domain", "monosemanticity"],
    "properties": {
        "label": {
            "type": "string",
            "description": "Crisp 3-7 word canonical concept name. No filler like 'References to' or 'Activates on'.",
        },
        "summary": {
            "type": "string",
            "description": "One concise sentence describing what triggers this residual SAE feature across the activating contexts.",
        },
        "abstraction": {"type": "string", "enum": ABSTRACTION_ENUM},
        "domain": {"type": "string", "enum": DOMAIN_ENUM},
        "monosemanticity": {
            "type": "integer",
            "description": "1=noisy/unrelated contexts, 2=broadly polysemantic, 3=coherent with some bleed, 4=clear single concept, 5=razor-sharp monosemantic concept.",
        },
    },
}

SYSTEM_PROMPT = """You are an expert mechanistic interpretability researcher labeling Sparse Autoencoder (SAE) features extracted from a language model's middle residual stream.

For each feature, you are given up to 6 top-activating text windows from a diverse held-out corpus. Inside each window, `[[*]]` marks the exact character position immediately after the activating token.

Rules:
- Identify the crispest concept, reasoning step, discourse pattern, syntactic role, code/math construct, or multilingual pattern unified across the activating windows.
- `label`: 3 to 7 words, crisp noun phrase or concept title. NEVER start with "Activates on", "Fires on", "References to", "Mentions of", or "This feature".
- `monosemanticity` (integer 1-5): Be honest and calibrated. Assign 1-2 if the windows appear unrelated or noisy.
Return strictly valid JSON matching the requested schema."""


def run_ant(args_list, fmt="json", input_bytes=None):
    p = subprocess.run(
        ["ant", "--format", fmt] + args_list,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if p.returncode != 0:
        raise RuntimeError(
            f"ant failed ({p.returncode}): {p.stderr.decode('utf-8', 'replace')[:1000]}\n"
            f"stdout: {p.stdout.decode('utf-8', 'replace')[:400]}"
        )
    out = p.stdout.decode("utf-8", "replace").strip()
    return json.loads(out) if fmt == "json" else out


def build_prompt(pkt: dict) -> str:
    lines = [f"Feature ID: delta_{pkt['delta_fid']}", "Top activating contexts (`[[*]]` marks exact activating position):"]
    for i, s in enumerate(pkt.get("annot_pool_snips", []), 1):
        lines.append(f"{i}. [domain={s['domain']}, act={s['act']}] {s['snippet']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packets", default=str(ROOT / "results" / "delta2k_annot_packets.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "delta2k_concept_labels.json"))
    ap.add_argument("--poll-s", type=int, default=15)
    args = ap.parse_args()

    packets = json.loads(Path(args.packets).read_text())
    packets = [p for p in packets if p.get("annot_pool_snips")]
    if not packets:
        print("No Delta_2k packets with snippets to label.", flush=True)
        return

    requests = []
    for pkt in packets:
        requests.append({
            "custom_id": f"delta_{pkt['delta_fid']}",
            "params": {
                "model": MODEL_ID,
                "max_tokens": 1024,
                "system": [
                    {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
                ],
                "messages": [{"role": "user", "content": build_prompt(pkt)}],
                "output_config": {
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": DELTA_SCHEMA},
                },
            },
        })

    payload_bytes = json.dumps({"requests": requests}, ensure_ascii=False).encode("utf-8")
    print(f"Submitting {len(requests)} Delta_2k features to {MODEL_ID} Batch API...", flush=True)
    resp = run_ant(["messages:batches", "create"], fmt="json", input_bytes=payload_bytes)
    bid = resp["id"]
    print(f"Created batch {bid} (status={resp.get('processing_status')})", flush=True)

    while True:
        st = run_ant(["messages:batches", "retrieve", "--message-batch-id", bid], fmt="json")
        print(f"  Batch {bid}: status={st.get('processing_status')} counts={st.get('request_counts')}", flush=True)
        if st.get("processing_status") == "ended":
            break
        time.sleep(args.poll_s)

    raw_jsonl = run_ant(["messages:batches", "results", "--message-batch-id", bid, "--max-items", "-1"], fmt="jsonl")
    pkt_by_id = {f"delta_{p['delta_fid']}": p for p in packets}
    labeled = {}
    errors = 0
    for line in raw_jsonl.splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        cid = rec["custom_id"]
        res = rec.get("result", {})
        if res.get("type") != "succeeded":
            errors += 1
            continue
        msg = res["message"]
        txt = "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text")
        parsed = json.loads(txt)
        pkt = pkt_by_id[cid]
        labeled[str(pkt["delta_fid"])] = {
            **parsed,
            "delta_fid": pkt["delta_fid"],
            "is_post_gemma3_discovered": pkt["is_post_gemma3_discovered"],
            "foldB_modern_mean_r": pkt["foldB_modern_mean_r"],
            "foldB_early_mean_r": pkt["foldB_early_mean_r"],
            "foldB_per_model": pkt["foldB_per_model"],
            "annot_pool_snips": pkt["annot_pool_snips"],
        }

    out_doc = {
        "model": MODEL_ID,
        "batch_id": bid,
        "n_labeled": len(labeled),
        "n_errors": errors,
        "features": labeled,
    }
    Path(args.out).write_text(json.dumps(out_doc, indent=2, ensure_ascii=False))
    print(f"Saved {len(labeled)} Delta_2k labels ({errors} errors) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
