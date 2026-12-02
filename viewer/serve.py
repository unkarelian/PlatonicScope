#!/usr/bin/env python3
"""Localhost server for the PlatonicScope Interactive Concept Atlas (port 8765).
Serves viewer/ static files and proxies /api/neuronpedia/<fid> with local caching so clicking
ANY of the 8,081 dots immediately displays its official Gemma Scope 2 Neuronpedia label & top tokens!
"""
import http.server
import json
import socketserver
import urllib.request
from pathlib import Path

VIEWER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = VIEWER_DIR.parent / "results"
CACHE_PATH = VIEWER_DIR / "neuronpedia_cache.json"

NP_CACHE = json.load(CACHE_PATH.open()) if CACHE_PATH.exists() else {}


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

    def do_GET(self):
        if self.path.startswith("/api/neuronpedia/"):
            try:
                fid = int(self.path.split("/")[-1].split("?")[0])
                payload = json.dumps(fetch_neuronpedia(fid), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            except Exception as e:
                self.send_error(400, str(e))
                return
        if self.path == "/api/v03":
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
        print("PlatonicScope Interactive Atlas live at http://127.0.0.1:8765", flush=True)
        httpd.serve_forever()
