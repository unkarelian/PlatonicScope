#!/usr/bin/env python3
"""Localhost server for the PlatonicScope Interactive Concept Atlas & Live Genealogy Dashboard (port 8765).
Serves viewer/ static files, proxies /api/neuronpedia/<fid> with local caching, and serves
/api/genealogy_live with real-time parsed metrics while the 22-model Colab sweep runs (and full
Stage 1 + Stage 2 + Haiku 5.5 Delta_2k results once saved).
"""
import ast
import http.server
import io
import json
import math
import re
import socketserver
import struct
import time
import urllib.request
import zipfile
from pathlib import Path

VIEWER_DIR = Path(__file__).resolve().parent
ROOT_DIR = VIEWER_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"
CACHE_PATH = VIEWER_DIR / "neuronpedia_cache.json"
TASKS_DIR = Path("/home/aureal/.gemini/antigravity-cli/brain/9f24ba59-8a17-4626-bd99-142a9b492206/.system_generated/tasks")

NP_CACHE = json.load(CACHE_PATH.open()) if CACHE_PATH.exists() else {}
_NEURONS_CACHE = {"mtime": None, "payload": None}


def _read_npy_bytes(buf: bytes):
    """Tiny zero-dependency .npy reader supporting <f4, <f2, <i8, <i4, <U* arrays."""
    assert buf[:6] == b"\x93NUMPY"
    major = buf[6]
    if major == 1:
        hlen = struct.unpack("<H", buf[8:10])[0]
        off = 10 + hlen
    else:
        hlen = struct.unpack("<I", buf[8:12])[0]
        off = 12 + hlen
    hdr = ast.literal_eval(buf[off - hlen:off].decode("latin1").strip())
    descr = hdr["descr"]
    shape = hdr["shape"]
    raw = buf[off:]
    n = 1
    for s in shape:
        n *= s
    if descr == "<f4":
        vals = list(struct.unpack(f"<{n}f", raw[:n * 4]))
    elif descr == "<f2":
        vals = list(struct.unpack(f"<{n}e", raw[:n * 2]))
    elif descr == "<i8":
        vals = list(struct.unpack(f"<{n}q", raw[:n * 8]))
    elif descr == "<i4":
        vals = list(struct.unpack(f"<{n}i", raw[:n * 4]))
    elif descr.startswith("<U"):
        chars = int(descr[2:])
        stride = chars * 4
        vals = [raw[i * stride:(i + 1) * stride].decode("utf-32-le").rstrip("\x00") for i in range(n)]
    else:
        raise ValueError(f"Unsupported npy descr: {descr}")
    return vals, shape


def _load_npz_pure(path: Path):
    out = {}
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".npy"):
                out[name[:-4]] = _read_npy_bytes(zf.read(name))
    return out


def _to_milli(val: float) -> int:
    if not math.isfinite(val):
        return 0
    v = int(round(val * 1000.0))
    return -1000 if v < -1000 else (1000 if v > 1000 else v)


def build_genealogy_neurons():
    """Serve per-neuron chronological 2019-2026 trajectories for all 8,081 universal neurons.
    Reads final results/concept_genealogy_matrices.npz when complete, OR live-assembles from
    results/live_ckpts/*.npz while the final models finish on Colab! Zero external dependencies.
    """
    npz_p = RESULTS_DIR / "concept_genealogy_matrices.npz"
    live_dir = RESULTS_DIR / "live_ckpts"
    delta_p = RESULTS_DIR / "delta2k_concept_labels.json"
    atlas_p = VIEWER_DIR / "atlas_data.json"
    live_npzs = sorted(live_dir.glob("*.npz")) if live_dir.exists() else []
    mtime = (
        npz_p.stat().st_mtime if npz_p.exists() else 0.0,
        delta_p.stat().st_mtime if delta_p.exists() else 0.0,
        len(live_npzs),
        max((p.stat().st_mtime for p in live_npzs), default=0.0),
    )
    if _NEURONS_CACHE["mtime"] == mtime and _NEURONS_CACHE["payload"] is not None:
        return _NEURONS_CACHE["payload"]

    atlas = json.loads(atlas_p.read_text()) if atlas_p.exists() else {"features": []}
    feat_by_id = {int(f["id"]): f for f in atlas.get("features", [])}

    if not npz_p.exists() and not live_npzs:
        live = build_genealogy_live()
        return {"ready": False, "n_done": live["n_done"], "n_total": live["n_total"], "stage": live["stage"], "models": []}

    roster_map = {e[0]: e for e in ROSTER}
    if npz_p.exists():
        d = _load_npz_pure(npz_p)
        m_ids = [str(x) for x in d["model_ids"][0]]
        a_ids = [int(x) for x in d["active_ids"][0]]
        rb_flat, rb_shape = d["R_best"]
        rf_flat, _ = d["R_fix65"]
        M, F_dim = rb_shape
        rb_rows = [[_to_milli(rb_flat[i * F_dim + j]) for j in range(F_dim)] for i in range(M)]
        rf_rows = [[_to_milli(rf_flat[i * F_dim + j]) for j in range(F_dim)] for i in range(M)]
    else:
        a_ids = sorted(feat_by_id.keys())
        m_ids = []
        rb_rows, rf_rows = [], []
        for e in ROSTER:
            sid = e[0]
            p = live_dir / f"{sid}.npz"
            if not p.exists():
                continue
            d = _load_npz_pure(p)
            m_ids.append(sid)
            rb_rows.append([_to_milli(v) for v in d["r_te"][0]])
            rf_rows.append([_to_milli(v) for v in d["r_f65"][0]])
        M = len(m_ids)

    models_meta = []
    for mid in m_ids:
        e = roster_map.get(mid)
        models_meta.append({
            "id": mid,
            "date": e[1] if e else "",
            "year": e[2] if e else 2025.0,
            "family": e[4] if e else "",
            "params_b": e[5] if e else 7.0,
            "regime": e[6] if e else "base",
            "parent": e[7] if e else None,
        })

    neurons = []
    for j, fid in enumerate(a_ids):
        f = feat_by_id.get(fid, {})
        neurons.append({
            "id": fid,
            "l": f.get("label", f"Feature #{fid}"),
            "s": f.get("sum", ""),
            "a": f.get("abs", ""),
            "d": f.get("dom", ""),
            "sub": f.get("sub", ""),
            "m": f.get("mono", 0),
            "q": f.get("q", ""),
            "rs": round(float(f.get("rs") or 0.0), 3),
            "rx": round(float(min(f.get("rq") or 0.0, f.get("rl") or 0.0)), 3),
            "rb": [rb_rows[i][j] for i in range(M)],
            "rf": [rf_rows[i][j] for i in range(M)],
        })

    delta_feats = []
    if delta_p.exists():
        dl = json.loads(delta_p.read_text()).get("features", {})
        delta_feats = sorted(
            dl.values(),
            key=lambda x: (not x.get("is_post_gemma3_discovered", False), -(x.get("foldB_modern_mean_r") or 0.0)),
        )

    payload = {
        "ready": True,
        "partial": not npz_p.exists(),
        "models": models_meta,
        "neurons": neurons,
        "delta2k": delta_feats,
    }
    _NEURONS_CACHE["mtime"] = mtime
    _NEURONS_CACHE["payload"] = payload
    return payload

ROSTER = [
    ("gpt2_xl",         "2019-11", 2019.85, "openai-community/gpt2-xl",                "GPT-2",     1.5, "base",     None),
    ("gpt_j_6b",        "2021-06", 2021.45, "EleutherAI/gpt-j-6b",                     "GPT-J",     6.0, "base",     None),
    ("opt_6.7b",        "2022-05", 2022.35, "facebook/opt-6.7b",                       "OPT",       6.7, "base",     None),
    ("pythia_6.9b",     "2023-02", 2023.15, "EleutherAI/pythia-6.9b-deduped",          "Pythia",    6.9, "base",     None),
    ("llama2_7b_base",  "2023-07", 2023.54, "NousResearch/Llama-2-7b-hf",              "Llama-2",   7.0, "base",     None),
    ("llama2_7b_chat",  "2023-07", 2023.55, "NousResearch/Llama-2-7b-chat-hf",         "Llama-2",   7.0, "instruct", "llama2_7b_base"),
    ("mistral_7b_it",   "2023-12", 2023.95, "unsloth/mistral-7b-instruct-v0.2",        "Mistral",   7.2, "instruct", None),
    ("gemma2_9b_it",    "2024-07", 2024.50, "unsloth/gemma-2-9b-it",                   "Gemma-2",   9.2, "instruct", None),
    ("llama31_8b_base", "2024-07", 2024.55, "unsloth/Meta-Llama-3.1-8B",               "Llama-3.1", 8.0, "base",     None),
    ("llama31_8b_it",   "2024-07", 2024.56, "unsloth/Meta-Llama-3.1-8B-Instruct",      "Llama-3.1", 8.0, "instruct", "llama31_8b_base"),
    ("qwen25_7b_base",  "2024-09", 2024.70, "Qwen/Qwen2.5-7B",                         "Qwen2.5",   7.6, "base",     None),
    ("qwen25_7b_it",    "2024-09", 2024.71, "Qwen/Qwen2.5-7B-Instruct",                "Qwen2.5",   7.6, "instruct", "qwen25_7b_base"),
    ("qwen25_math_7b",  "2024-09", 2024.72, "Qwen/Qwen2.5-Math-7B",                    "Qwen2.5",   7.6, "base_math","qwen25_7b_base"),
    ("r1_distill_qwen", "2025-01", 2025.05, "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "Qwen2.5-R1",7.6, "think",    "qwen25_math_7b"),
    ("r1_distill_llama","2025-01", 2025.06, "deepseek-ai/DeepSeek-R1-Distill-Llama-8B","Llama-R1",  8.0, "think",    "llama31_8b_base"),
    ("qwen3_8b_base",   "2025-04", 2025.32, "Qwen/Qwen3-8B-Base",                      "Qwen3",     8.2, "base",     None),
    ("qwen3_8b",        "2025-04", 2025.33, "Qwen/Qwen3-8B",                           "Qwen3",     8.2, "think",    "qwen3_8b_base"),
    ("olmo3_7b_base",   "2025-11", 2025.88, "allenai/Olmo-3-1025-7B",                  "OLMo-3",    7.0, "base",     None),
    ("olmo3_7b_it",     "2025-11", 2025.89, "allenai/Olmo-3-7B-Instruct",              "OLMo-3",    7.0, "instruct", "olmo3_7b_base"),
    ("olmo3_7b_think",  "2025-11", 2025.90, "allenai/Olmo-3-7B-Think",                 "OLMo-3",    7.0, "think",    "olmo3_7b_base"),
    ("qwen35_9b",       "2026-02", 2026.15, "Qwen/Qwen3.5-9B",                         "Qwen3.5",   9.0, "think",    None),
    ("gemma4_e4b_it",   "2026-03", 2026.25, "google/gemma-4-E4B-it",                   "Gemma-4",   8.0, "instruct", None),
]

RE_START = re.compile(r"=== \[(\d+)/22\] (\S+) \(")
RE_LAYERS = re.compile(r"layers=(\d+) \(([^)]+)\) \| val_select CKAs=(\{[^}]+\}) \| best=L(\d+), fix65=L(\d+)")
RE_DONE = re.compile(
    r"DONE (\S+) in ([0-9.]+)s \| med_r\(all\)=([0-9.\-]+) \| med_r\(Q_Univ\)=([0-9.\-]+) "
    r"\(fix65=([0-9.\-]+)\) \| r>=0\.45: ([0-9.]+)% \| mean_DM=([0-9.\-]+)"
)
RE_DELTA_PROJ = re.compile(r"Delta_2k projection (\S+)\s*: foldA med_r=([0-9.\-]+) \| foldB med_r=([0-9.\-]+)")
RE_STAGE2 = re.compile(r"=== Stage 2:")


def spearman_simple(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    def ranks(arr):
        order = sorted(range(n), key=lambda i: arr[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 4) if den > 1e-12 else 0.0


def build_genealogy_live():
    summary_p = RESULTS_DIR / "concept_genealogy_summary.json"
    delta_lbl_p = RESULTS_DIR / "delta2k_concept_labels.json"

    if summary_p.exists():
        data = json.loads(summary_p.read_text())
        delta_labels = json.loads(delta_lbl_p.read_text()) if delta_lbl_p.exists() else None
        rows = []
        for entry in ROSTER:
            sid, dt, yr, repo, fam, pb, reg, parent = entry
            m = data.get("models", {}).get(sid)
            if m:
                rows.append({**m, "status": "done"})
            else:
                rows.append({
                    "id": sid, "date": dt, "year": yr, "repo": repo, "family": fam,
                    "params_b": pb, "regime": reg, "parent": parent, "status": "skipped",
                })
        return {
            "mode": "complete",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_done": data.get("n_models_completed", len(data.get("models", {}))),
            "n_total": len(ROSTER),
            "stage": "Complete" + (" + Haiku 5.5 Delta_2k Labels" if delta_labels else " (Labeling Delta_2k next)"),
            "rows": rows,
            "summary": data,
            "delta_labels": delta_labels,
        }

    # Live-parse Colab task logs (in chronological order so resumed models retain full metrics!)
    log_files = [
        TASKS_DIR / "task-654.log",
        TASKS_DIR / "task-687.log",
        TASKS_DIR / "task-705.log",
        TASKS_DIR / "task-774.log",
    ]
    parsed = {}
    current_sid = None
    in_stage2 = False
    delta_live = {}
    tail_lines = []

    for lf in log_files:
        if not lf.exists():
            continue
        txt = lf.read_text(errors="replace")
        lines = txt.splitlines()
        if lf.name == "task-774.log":
            tail_lines = lines[-18:]
        cur = None
        for line in lines:
            ms = RE_START.search(line)
            if ms:
                cur = ms.group(2)
                current_sid = cur
                parsed.setdefault(cur, {})
                continue
            ml = RE_LAYERS.search(line)
            if ml and cur:
                try:
                    ckas = json.loads(ml.group(3).replace("'", '"'))
                except Exception:
                    ckas = {}
                parsed[cur].update({
                    "n_layers": int(ml.group(1)),
                    "layer_path": ml.group(2),
                    "val_ckas": ckas,
                    "best_layer": int(ml.group(4)),
                    "fix65_layer": int(ml.group(5)),
                })
                continue
            md = RE_DONE.search(line)
            if md:
                sid = md.group(1)
                parsed.setdefault(sid, {}).update({
                    "status": "done",
                    "elapsed_s": float(md.group(2)),
                    "median_r_all": float(md.group(3)),
                    "median_r_q_univ": float(md.group(4)),
                    "median_r_q_univ_fix65": float(md.group(5)),
                    "frac_r_ge_045": round(float(md.group(6)) / 100.0, 4),
                    "mean_dark_matter": float(md.group(7)),
                })
                continue
            if RE_STAGE2.search(line):
                in_stage2 = True
            mdp = RE_DELTA_PROJ.search(line)
            if mdp:
                delta_live[mdp.group(1)] = {
                    "foldA_med_r": float(mdp.group(2)),
                    "foldB_med_r": float(mdp.group(3)),
                }

    rows = []
    n_done = 0
    for entry in ROSTER:
        sid, dt, yr, repo, fam, pb, reg, parent = entry
        p = parsed.get(sid, {})
        st = p.get("status")
        if st == "done":
            n_done += 1
        elif sid == current_sid and not in_stage2:
            st = "running"
        else:
            st = "pending"
        rows.append({
            "id": sid, "date": dt, "year": yr, "repo": repo, "family": fam,
            "params_b": pb, "regime": reg, "parent": parent,
            "status": st,
            **{k: v for k, v in p.items() if k != "status"},
        })

    done_6b = [r for r in rows if r["status"] == "done" and r["params_b"] >= 5.5]
    live_h1_best = spearman_simple([r["year"] for r in done_6b], [r["median_r_q_univ"] for r in done_6b])
    live_h1_f65 = spearman_simple([r["year"] for r in done_6b], [r["median_r_q_univ_fix65"] for r in done_6b])
    live_h1_all = spearman_simple([r["year"] for r in done_6b], [r["median_r_all"] for r in done_6b])

    stage_label = (
        f"Stage 2: Frontier Delta_2k ({len(delta_live)}/21 projected)"
        if in_stage2
        else f"Stage 1: Running [{n_done + 1}/{len(ROSTER)}] {current_sid or '...'}"
    )

    return {
        "mode": "live",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_done": n_done,
        "n_total": len(ROSTER),
        "current_model": current_sid,
        "in_stage2": in_stage2,
        "stage": stage_label,
        "gpu": "Colab NVIDIA L4 (23.7 GB VRAM, VRAM=0.34 GB baseline)",
        "common_anchors": {
            "n_docs": 1200,
            "n_anchors": 76583,
            "retention": {"encyclopedic": 0.7559, "code": 0.7133, "math": 0.7621, "dialogue": 0.7926, "fiction": 0.8156, "multilingual": 0.4606},
        },
        "live_h1": {
            "n_6b_plus": len(done_6b),
            "spearman_quniv_best": live_h1_best,
            "spearman_quniv_fix65": live_h1_f65,
            "spearman_all_best": live_h1_all,
        },
        "rows": rows,
        "delta_live": delta_live,
        "tail_log": tail_lines,
        "summary": None,
        "delta_labels": None,
    }


def fetch_neuronpedia(fid: int):
    key = str(fid)
    if key in NP_CACHE:
        return NP_CACHE[key]
    url = f"https://www.neuronpedia.org/api/feature/gemma-3-4b-it/22-gemmascope-2-res-16k/{fid}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        d = json.load(urllib.request.urlopen(req, timeout=12))
        exps = [e.get("description", "").strip() for e in d.get("explanations", []) if e.get("description")]
        pos_str = d.get("pos_str", [])[:10]
        neg_str = d.get("neg_str", [])[:6]
        acts = []
        for a in d.get("activations", [])[:4]:
            toks = a.get("tokens", [])
            vals = a.get("values", [])
            if toks and vals:
                mx = max(vals) if vals else 0.0
                if mx > 0:
                    peak = vals.index(mx)
                    lo, hi = max(0, peak - 12), min(len(toks), peak + 10)
                    parts = []
                    for i in range(lo, hi):
                        t = toks[i].replace("▁", " ")
                        if vals[i] >= 0.5 * mx:
                            parts.append(f"[[{t}]]")
                        else:
                            parts.append(t)
                    acts.append({"max_val": round(mx, 2), "text": "".join(parts)})
        out = {
            "fid": fid,
            "description": exps[0] if exps else "(No Neuronpedia description)",
            "pos_tokens": pos_str,
            "neg_tokens": neg_str,
            "np_activations": acts,
            "url": f"https://www.neuronpedia.org/gemma-3-4b-it/22-gemmascope-2-res-16k/{fid}",
        }
        NP_CACHE[key] = out
        json.dump(NP_CACHE, CACHE_PATH.open("w"), indent=1, ensure_ascii=False)
        return out
    except Exception as e:
        return {"fid": fid, "description": f"(Neuronpedia lookup error: {e})", "pos_tokens": [], "np_activations": [],
                "url": f"https://www.neuronpedia.org/gemma-3-4b-it/22-gemmascope-2-res-16k/{fid}"}


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    def send_json(self, obj):
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path_only = self.path.split("?")[0]
        if path_only == "/api/genealogy_live":
            self.send_json(build_genealogy_live())
            return
        if path_only == "/api/genealogy_neurons":
            self.send_json(build_genealogy_neurons())
            return
        if path_only.startswith("/api/neuronpedia/"):
            try:
                fid = int(path_only.split("/")[-1])
                self.send_json(fetch_neuronpedia(fid))
                return
            except Exception as e:
                self.send_error(400, str(e))
                return
        if path_only == "/api/v03":
            v03_p = RESULTS_DIR / "v03_summary.json"
            payload = (v03_p.read_bytes() if v03_p.exists() else b'{"status":"running"}')
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        return super().do_GET()

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", 8765), Handler) as httpd:
        print("PlatonicScope Atlas & Live Genealogy live at http://127.0.0.1:8765/genealogy.html", flush=True)
        httpd.serve_forever()
