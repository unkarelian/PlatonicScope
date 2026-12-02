#!/usr/bin/env python3
"""SparseNeuralese v0.2 — Zero-Shot-at-Reader Cross-Family Latent Communication
via an Auditable Universal SAE Bottleneck.

Implements PREREG_SPARSE_NEURALESE_LOCKED.md (v0.2):
  1. Deterministic upstream Llama L26 -> Gemma L22 Ridge W_fwd + val_calib JumpReLU
     thresholds + chunk-max positive median scales s_j^G, s_j^L on PlatonicScope
     corpus_manifest.json (zero overlap with Neuralese dataset).
  2. Strictly deduplicated 4-domain Neuralese dataset (news, wiki, code, science_math;
     2,400 train / 200 dev / 300 test) with clean human-written target summaries.
  3. Frozen 8-equal-char-span packetizer: skip t<8, max-pool positive JumpReLU acts,
     per-feature log1p(m / s_j) capped at 4.0, keep <= top-64 strictly positive entries.
  4. Preflight Packet Correspondence Gate on dev (n=200) BEFORE training Qwen:
     same-passage vs within-domain length-matched wrong-passage cosine & Jaccard.
  5. Frozen Qwen2.5-7B-Instruct + tiny Layer-0 ReaderAdapter (~12.1M) trained STRICTLY
     on Gemma-3-4B packets, evaluated zero-shot on unseen Llama-3.1-8B packets.
  6. Fair matched-budget 8-token text controls (First8 & Keywords8, BOTH raw & adapted),
     sender-matched domain+length derangement shuffles (3 seeds), A0_NoContext, A0_ZeroPacket.
  7. Proper 2x2 Sender x Mask H3 comparison on exact 1:1 prevalence & doc-coverage matched
     625 vs 625 feature cohort (Univ625 vs NonUniv625).
  8. Non-circular SN-H5 mid-flight concept surgery (n=80) using 6 concept clusters locked
     strictly from independent synthetic probe/foil suites before touching Qwen outputs,
     with activation- & prevalence-matched random ablation controls.

Run `--unit-test` on CPU to verify all operators before GPU execution.
"""
import argparse
import collections
import gc
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GEMMA_REPO = "unsloth/gemma-3-4b-it"
GEMMA_LAYER = 22
LLAMA_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
LLAMA_LAYER = 26
QWEN_REPO = "Qwen/Qwen2.5-7B-Instruct"
SAE_REPO = "google/gemma-scope-2-4b-it"
SAE_SUBDIR = "resid_post/layer_22_width_16k_l0_medium"

NUM_SLOTS = 8
TOP_M = 64
LOG_CAP = 4.0
DOMAINS = ["news", "wiki", "code", "science_math"]
SPLIT_PER_DOMAIN = {"train": 600, "dev": 50, "test": 75}


# ===================================================================== Independent SN-H5 Probes
# 6 broad concepts x (12 positive, 12 contrastive foil) sentences, 100% disjoint from all eval sets.
CONCEPT_PROBES = {
    "python_code": {
        "description": "Python programming syntax, functions, imports, loops, or software code",
        "pos": [
            "import numpy as np\ndef compute_mean(values):\n    return sum(values) / len(values)",
            "for item in records:\n    if item.get('active'):\n        results.append(item['id'])",
            "class DataLoader:\n    def __init__(self, batch_size=32):\n        self.batch_size = batch_size",
            "try:\n    with open('config.json', 'r') as f:\n        cfg = json.load(f)\nexcept FileNotFoundError:\n    cfg = {}",
            "from collections import defaultdict\ncounts = defaultdict(int)\nfor word in tokens:\n    counts[word] += 1",
            "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]",
            "import pandas as pd\ndf = pd.read_csv('sales.csv')\ndf['total'] = df['price'] * df['qty']",
            "while left < right:\n    mid = (left + right) // 2\n    if nums[mid] == target:\n        return mid",
            "lambda x: x ** 2 if x > 0 else 0\nfiltered = list(map(lambda v: v.strip(), lines))",
            "async def fetch_data(session, url):\n    async with session.get(url) as resp:\n        return await resp.json()",
            "assert isinstance(matrix, list) and len(matrix) > 0, 'Matrix must be non-empty'",
            "import re\nmatches = re.findall(r'\\b\\d{4}\\b', raw_text)\nprint(len(matches))",
        ],
        "neg": [
            "The python slithered quietly through the tall grass along the riverbank at dusk.",
            "She imported silk scarves from northern Italy for the autumn fashion exhibition.",
            "The bakery opened its doors at six in the morning with warm sourdough loaves.",
            "Returning home after a decade abroad, he noticed how much the old harbor had changed.",
            "The orchestra tuned their violins before the conductor stepped onto the wooden podium.",
            "Volunteers collected warm coats and blankets for families affected by the winter storm.",
            "During the afternoon lecture, the historian described medieval trade routes across the sea.",
            "The mountain trail winds past pine forests and opens onto a wide alpine meadow.",
            "Several neighbors gathered in the courtyard to discuss plans for the community garden.",
            "A light drizzle fell across the cobblestone square while café awnings dripped softly.",
            "The museum curator arranged ceramic bowls from the third century inside glass cases.",
            "The ferry departed promptly at noon, carrying commuters across the calm gray bay.",
        ],
    },
    "money_finance": {
        "description": "Money, dollar amounts, prices, revenue, stock markets, banking, or financial costs",
        "pos": [
            "The company reported quarterly revenue of $4.2 billion and net income of $610 million.",
            "Investors pushed the stock price up 8% after the bank announced a $150 million buyback.",
            "The auction house sold the rare painting for $12.5 million, doubling its pre-sale estimate.",
            "Consumers paid an average of $3.85 per gallon as crude oil futures rose on the exchange.",
            "The startup raised $45 million in Series B funding to expand its payment processing network.",
            "Federal regulators fined the brokerage $28 million over improper mortgage lending disclosures.",
            "Annual tuition and fees increased by $2,400, bringing total yearly costs to $54,900.",
            "The central bank raised interest rates by 25 basis points to curb inflation in consumer prices.",
            "Ticket sales grossed $92 million domestically during the film's opening weekend at theaters.",
            "Municipal bonds worth $300 million were issued to finance repairs to bridges and highways.",
            "The retailer cut prices by 30 percent, discounting winter jackets from $180 to $126.",
            "Shareholders approved the $7.8 billion cash-and-stock acquisition during Thursday's vote.",
        ],
        "neg": [
            "The geologist measured quartz crystal layers embedded within the granite cliff face.",
            "Three wooden sailboats drifted past the lighthouse as the evening tide turned outward.",
            "The novelist revised the third chapter twice before sending the manuscript to her editor.",
            "Botanists cataloged forty species of wild orchids growing in the highland cloud forest.",
            "Children built sandcastles near the shoreline while gulls circled above the foaming waves.",
            "The astronomy club set up brass telescopes on the hilltop to observe Saturn's rings.",
            "After a long hike through cedar woods, the campers boiled water over a portable stove.",
            "The violinist practiced scales slowly each morning to refine her intonation and bow control.",
            "Migrating geese flew south in wide formations over the golden wheat fields at sunset.",
            "The carpenter planed oak boards smoothly before assembling the dining table frame.",
            "Heavy snow blanketed the valley overnight, silencing the narrow village streets by dawn.",
            "The librarian cataloged donated atlases and nineteenth-century maps in the archive room.",
        ],
    },
    "sports_athletics": {
        "description": "Sports, athletic competitions, tournaments, players, teams, scores, or championships",
        "pos": [
            "The quarterback threw three touchdown passes to lead his team to a 28-17 playoff victory.",
            "She won the Wimbledon singles championship in straight sets with twelve aces in the final.",
            "The striker scored in stoppage time to clinch a 2-1 win in the Champions League semifinal.",
            "Olympic swimmers broke two world records during the 200-meter freestyle finals in Paris.",
            "The point guard finished with 34 points and 11 assists as the Lakers edged the Celtics.",
            "The marathon runner maintained a steady pace to cross the finish line in two hours and six minutes.",
            "Baseball pitchers struck out fourteen batters during the nine-inning shutout at Fenway Park.",
            "The coach called a timeout with nine seconds left on the clock to draw up the final play.",
            "Gymnasts earned top marks on the balance beam to secure the team gold medal at the games.",
            "The hockey goalkeeper made forty-two saves before his squad prevailed in overtime.",
            "Cyclists climbed three steep mountain passes during the fifteenth stage of the Tour de France.",
            "The midfielder received a yellow card for a late tackle near the penalty box.",
        ],
        "neg": [
            "The botanist pressed fern fronds between absorbent paper sheets for the herbarium.",
            "The parliament debated amendments to the coastal zoning ordinance late into Tuesday night.",
            "A porcelain teapot sat beside two folded linen napkins on the sunlit kitchen counter.",
            "Engineers inspected concrete pillars beneath the suspension bridge after the spring thaw.",
            "The documentary examined how printing presses transformed literacy across Renaissance Europe.",
            "Sulfur vents on the ocean floor support colonies of tube worms far below sunlight.",
            "The playwright attended rehearsal to adjust lighting cues before Friday's opening night.",
            "Farmers harvested ripe olives by hand throughout the terraced Mediterranean hillside.",
            "The chemist distilled ethanol carefully using a glass condenser over a gentle heat bath.",
            "Passengers boarded the overnight sleeper train bound for Vienna from the central station.",
            "Archaeologists uncovered bronze coins and pottery shards beneath the Roman courtyard.",
            "The meteorologist tracked a low-pressure ridge drifting slowly across the northern plains.",
        ],
    },
    "medicine_biology": {
        "description": "Medicine, biology, diseases, cells, anatomy, clinical treatment, or living organisms",
        "pos": [
            "Antibiotics target bacterial cell walls without harming surrounding human eukaryotic cells.",
            "Clinical trials showed the new vaccine reduced severe respiratory infections by 84 percent.",
            "Neurons transmit electrical impulses across synapses using chemical neurotransmitters like dopamine.",
            "Patients diagnosed with hypertension are advised to monitor blood pressure and reduce sodium intake.",
            "Mitochondria generate adenosine triphosphate through oxidative phosphorylation inside living cells.",
            "Surgeons performed a minimally invasive cardiac procedure to repair the damaged mitral valve.",
            "The virus replicates rapidly inside epithelial tissue of the lungs and triggers an immune response.",
            "Photosynthesis converts sunlight, water, and carbon dioxide into glucose inside plant chloroplasts.",
            "Genetic mutations in the BRCA1 gene significantly elevate lifetime risk of breast cancer.",
            "White blood cells engulf invading pathogens and release antibodies during adaptive immunity.",
            "The neurologist ordered an MRI scan to evaluate inflammation along the optic nerve.",
            "Enzymes catalyze biochemical reactions by lowering activation energy inside the digestive tract.",
        ],
        "neg": [
            "The symphony premiered in Leipzig to enthusiastic applause from the packed concert hall.",
            "A freight train hauling timber locomotives crossed the iron trestle above the canyon.",
            "The cabinet minister signed a bilateral trade treaty covering textiles and machinery.",
            "Ceramic tiles painted in cobalt blue lined the courtyard fountain of the palace.",
            "The software engineer configured reverse proxy routing rules inside the nginx server.",
            "Skiers rode the chairlift up the ridge while fresh powder drifted over the pines.",
            "The watchmaker aligned tiny brass gears under a magnifying loupe at his workbench.",
            "An editorial in the morning newspaper criticized delays in repairing downtown sidewalks.",
            "The sailor coiled hemp ropes neatly on the teak deck before anchoring in the cove.",
            "Sculptors carved limestone reliefs depicting maritime legends along the harbor facade.",
            "The accountant reconciled quarterly invoices and depreciation schedules before the audit.",
            "A vintage locomotive was restored and placed on permanent display at the railway museum.",
        ],
    },
    "politics_law": {
        "description": "Politics, government, elections, legislation, courts, presidents, treaties, or law",
        "pos": [
            "The Senate voted 58 to 42 to pass the bipartisan infrastructure bill and send it to the president.",
            "The Supreme Court ruled unanimously that the state statute violated constitutional due process.",
            "Voters headed to polling stations across the province to elect a new prime minister and parliament.",
            "Federal prosecutors filed an indictment charging the former governor with bribery and fraud.",
            "The ambassador met with foreign ministry officials to negotiate a ceasefire and diplomatic accord.",
            "Lawmakers debated amendments to the tax code during a marathon legislative committee hearing.",
            "The mayor vetoed the city council's zoning proposal, citing objections from neighborhood groups.",
            "Defense attorneys appealed the felony conviction before a three-judge panel at the federal courthouse.",
            "Opposition parties formed a governing coalition after winning a narrow majority of parliamentary seats.",
            "The executive order imposed economic sanctions on officials linked to election interference.",
            "Constitutional scholars argued that the judicial injunction exceeded the district court's authority.",
            "Campaign rallies drew thousands of supporters ahead of next Tuesday's primary election.",
        ],
        "neg": [
            "The pastry chef whipped egg whites until stiff glossy peaks formed in the copper bowl.",
            "Volcanic ash drifted forty kilometers downwind from the erupting fissure on the island.",
            "A red fox trotted silently across the snow-covered orchard in the early morning mist.",
            "Astronomers detected water vapor absorption lines in the atmosphere of a distant exoplanet.",
            "The violinist replaced a frayed E-string before tuning carefully with the piano.",
            "Hikers filled their canteens at a clear spring cascading down mossy granite boulders.",
            "The greenhouse remained humid and fragrant with blooming jasmine and citrus saplings.",
            "Thunder rumbled over the distant prairie as dark cumulonimbus clouds towered above.",
            "The potter centered wet stoneware clay on the spinning wheel to shape a tall pitcher.",
            "Dolphins leapt playfully beside the bow of the research vessel in warm coastal waters.",
            "The carpenter sanded the walnut bookcase thoroughly before applying linseed oil finish.",
            "Autumn maple leaves drifted down onto the quiet dirt lane beside the stone wall.",
        ],
    },
    "food_cooking": {
        "description": "Food, cooking, recipes, ingredients, baking, restaurants, or culinary preparation",
        "pos": [
            "Saute chopped garlic and diced onions in olive oil until fragrant, then stir in crushed tomatoes.",
            "Preheat the oven to 375 degrees and bake the cinnamon apple pie until the crust turns golden brown.",
            "The chef simmered the beef broth with thyme, bay leaves, and roasted carrots for four hours.",
            "Whisk the eggs, buttermilk, and melted butter together before folding in the sifted flour.",
            "Fresh basil leaves, mozzarella cheese, and balsamic vinegar topped the warm flatbread pizza.",
            "Marinate the salmon fillets in soy sauce, grated ginger, and sesame oil before grilling.",
            "The restaurant serves handmade pasta tossed in creamy mushroom sauce with shaved parmesan.",
            "Boil the potatoes until fork-tender, drain thoroughly, and mash them with warm cream and chives.",
            "Caramelize the sugar gently in a heavy saucepan to prepare the glaze for the chocolate tart.",
            "Chop fresh cilantro and squeeze lime juice over the spiced black bean tacos before serving.",
            "The bakery kneaded sourdough starter with rye flour and sea salt for an overnight cold rise.",
            "Roast the Brussels sprouts with smoked paprika and maple syrup until the edges are crisp.",
        ],
        "neg": [
            "The satellite entered a polar orbit five hundred kilometers above the Arctic ice sheet.",
            "Geographers mapped glacial moraines formed during the last Pleistocene ice advance.",
            "The district court adjourned until Monday after hearing closing arguments from both counsels.",
            "Copper wires carried alternating current from the hydroelectric turbine to the substation.",
            "The goalkeeper dove to his right to deflect the free kick past the goalpost.",
            "Historians translated cuneiform clay tablets recording grain shipments in ancient Sumer.",
            "The violin concerto opened with a quiet solo passage accompanied by muted cellos.",
            "Meteorologists issued a gale warning for small vessels navigating the outer strait.",
            "The architect sketched cantilevered concrete balconies overlooking the steep coastal ravine.",
            "Subatomic particles collided at relativistic velocities inside the superconducting ring.",
            "The librarian repaired the leather spine of an eighteenth-century botanical encyclopedia.",
            "Railroad crews replaced worn steel ties along the mountain freight corridor overnight.",
        ],
    },
}


# ===================================================================== Math & Deduplication Helpers
def norm_prefix(text, n=64):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()[:n]


def word_shingles(text, k=6):
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


class Deduplicator:
    """Fast exact-prefix + 6-gram Jaccard (< threshold) deduplicator."""
    def __init__(self, jaccard_thresh=0.25):
        self.thresh = jaccard_thresh
        self.prefixes = set()
        self.shingle_sets = []
        self.inv_index = collections.defaultdict(list)

    def _is_dup(self, pfx, sh):
        if pfx in self.prefixes:
            return True
        if not sh:
            return True
        counts = collections.Counter()
        for g in sh:
            for doc_i in self.inv_index.get(g, ()):
                counts[doc_i] += 1
        n_sh = len(sh)
        for doc_i, inter in counts.items():
            # Jaccard = inter / (len(sh) + len(other) - inter)
            union = n_sh + len(self.shingle_sets[doc_i]) - inter
            if union > 0 and (inter / union) >= self.thresh:
                return True
        return False

    def add_if_unique(self, text):
        pfx = norm_prefix(text)
        sh = word_shingles(text)
        if self._is_dup(pfx, sh):
            return False
        idx = len(self.shingle_sets)
        self.prefixes.add(pfx)
        self.shingle_sets.append(sh)
        # Index every 2nd shingle to keep memory small while still catching >=0.25 overlap reliably
        for i, g in enumerate(sh):
            if (i & 1) == 0 or len(sh) < 12:
                self.inv_index[g].append(idx)
        return True

    def add_blocked(self, text):
        pfx = norm_prefix(text)
        sh = word_shingles(text)
        idx = len(self.shingle_sets)
        self.prefixes.add(pfx)
        self.shingle_sets.append(sh)
        for g in sh:
            self.inv_index[g].append(idx)


def compute_auroc(pos_scores, neg_scores):
    """Exact Mann-Whitney AUROC without scipy."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def paired_bootstrap(diffs, n_boot=2000, seed=42):
    """Exact paired bootstrap mean, 95% CI, and two-sided p-value."""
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
    # Two-sided p-value via sign flip / proportion crossing zero
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"mean": obs, "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "p_two": p_two, "n": n}


def make_domain_length_derangement(items, seed=42):
    """Return a strict derangement (perm[i] != i) matching domain and nearest character length."""
    rng = random.Random(seed)
    n = len(items)
    perm = [-1] * n
    by_dom = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_dom[it["domain"]].append((len(it["passage"]), i))
    for dom, pairs in by_dom.items():
        pairs.sort()
        idxs = [i for _, i in pairs]
        m = len(idxs)
        assert m >= 2, f"Need >=2 items in domain {dom}"
        # Shift within length-sorted neighborhood by a small random nonzero offset in {1, 2, 3}
        shift = 1 + (seed % min(3, m - 1))
        # Also apply slight local pair-swaps by seed while guaranteeing perm[i] != i
        for pos, orig_i in enumerate(idxs):
            target_pos = (pos + shift) % m
            if idxs[target_pos] == orig_i:
                target_pos = (pos + 1) % m
            perm[orig_i] = idxs[target_pos]
        # Verify strict derangement
        for orig_i in idxs:
            assert perm[orig_i] != orig_i
    assert all(p >= 0 and p != i for i, p in enumerate(perm))
    return perm


# ===================================================================== Gemma Scope 2 & Ridge Helpers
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
        w = self.w_enc if feat_slice is None else self.w_enc[:, feat_slice]
        b = self.b_enc if feat_slice is None else self.b_enc[feat_slice]
        outs = []
        for i in range(0, len(X), bs):
            xb = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=self.device)
            outs.append((xb @ w + b).cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def encode_masked_gpu(self, X_gpu, feat_ids_t, thresholds_t):
        """Fast GPU JumpReLU encode for a selected feature index tensor feat_ids_t."""
        w = self.w_enc[:, feat_ids_t]
        b = self.b_enc[feat_ids_t]
        th = thresholds_t[feat_ids_t]
        pa = X_gpu.float() @ w + b
        mask = (pa > th[None, :]) & (pa > 0.0)
        return torch.where(mask, pa, torch.zeros_like(pa))


def fit_ridge_select(X_B_tr, X_A_tr, X_B_val, X_A_val, lambdas=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Exact normalized-MSE ridge via FP64 SVD."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B64 = torch.as_tensor(X_B_tr, dtype=torch.float64, device=dev)
    A64 = torch.as_tensor(X_A_tr, dtype=torch.float64, device=dev)
    mu_B = B64.mean(dim=0)
    mu_A = A64.mean(dim=0)
    Bc = B64 - mu_B
    Ac = A64 - mu_A
    n = float(Bc.shape[0])

    U, s, Vt = torch.linalg.svd(Bc, full_matrices=False)
    UtA = U.T @ Ac

    Bv = torch.as_tensor(X_B_val, dtype=torch.float64, device=dev) - mu_B
    Av = torch.as_tensor(X_A_val, dtype=torch.float64, device=dev) - mu_A

    best = None
    for lam in lambdas:
        filt = s / (s * s + n * lam)
        W = (Vt.T * filt[None, :]) @ UtA
        pred = Bv @ W
        mse = float(torch.mean((pred - Av) ** 2).item())
        if best is None or mse < best["val_mse"]:
            best = {
                "W": W.to(torch.float32).cpu().numpy(),
                "mu_B": mu_B.to(torch.float32).cpu().numpy(),
                "mu_A": mu_A.to(torch.float32).cpu().numpy(),
                "lam": float(lam),
                "val_mse": mse,
            }
    return best


def apply_linear_map(X_B, mp):
    return mp["mu_A"][None, :] + (X_B.astype(np.float32) - mp["mu_B"][None, :]) @ mp["W"]


def calibrate_thresholds(sae, X_A_cal, X_hat_cal, doc_ids_cal, min_fires=10, min_docs=3, chunk=2048):
    """Per-feature JumpReLU threshold calibration strictly on val_calib."""
    d_sae = sae.d_sae
    N = len(X_A_cal)
    doc_ids_cal = np.asarray(doc_ids_cal)
    native_th = sae.threshold.cpu().numpy()
    cal_th = native_th.copy()
    is_per_feat = np.zeros(d_sae, dtype=bool)
    native_l0_sum = 0.0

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
                    cal_th[j] = 0.0
                else:
                    k = max(1, min(N - 1, n_f))
                    q_val = float(np.partition(col, N - k - 1)[N - k - 1])
                    cal_th[j] = max(0.0, q_val)
                is_per_feat[j] = True

    target_l0 = native_l0_sum / N
    low_mask = ~is_per_feat
    best_c = 1.0
    if low_mask.any():
        per_l0 = 0.0
        low_pa_list, low_th_list = [], []
        for s in range(0, d_sae, chunk):
            e = min(d_sae, s + chunk)
            sl = slice(s, e)
            pa_hat = sae.pre_acts(X_hat_cal, sl)
            pf_sub = is_per_feat[sl]
            if pf_sub.any():
                per_l0 += float(((pa_hat[:, pf_sub] > cal_th[sl][pf_sub][None, :]) & (pa_hat[:, pf_sub] > 0.0)).sum()) / N
            if (~pf_sub).any():
                low_pa_list.append(pa_hat[:, ~pf_sub])
                low_th_list.append(native_th[sl][~pf_sub])
        c_grid = np.linspace(0.5, 1.5, 41)
        best_err = 1e18
        for c in c_grid:
            l0_low = sum(
                float(((pa_sub > (c * th_sub)[None, :]) & (pa_sub > 0.0)).sum()) / N
                for pa_sub, th_sub in zip(low_pa_list, low_th_list)
            )
            err = abs((per_l0 + l0_low) - target_l0)
            if err < best_err:
                best_err = err
                best_c = float(c)
        cal_th[low_mask] = np.maximum(0.0, best_c * native_th[low_mask])

    return {
        "thresholds": cal_th.astype(np.float32),
        "n_per_feat": int(is_per_feat.sum()),
        "fallback_scale_c": best_c,
        "target_val_l0": target_l0,
    }


def quick_verify_r_within(sae, X_A, X_hat, doc_ids, thresholds, feat_ids):
    """Compute median r_within across feat_ids on verification split."""
    doc_ids = np.asarray(doc_ids)
    uniq_docs = np.unique(doc_ids)
    doc_slices = [np.where(doc_ids == d)[0] for d in uniq_docs]
    native_th = sae.threshold.cpu().numpy()
    feat_ids = np.asarray(feat_ids, dtype=np.int64)
    pa_nat = sae.pre_acts(X_A)[:, feat_ids]
    pa_hat = sae.pre_acts(X_hat)[:, feat_ids]
    z_nat = np.where((pa_nat > native_th[feat_ids][None, :]) & (pa_nat > 0.0), np.maximum(0.0, pa_nat), 0.0)
    z_hat = np.where((pa_hat > thresholds[feat_ids][None, :]) & (pa_hat > 0.0), np.maximum(0.0, pa_hat), 0.0)
    # Within-doc center
    zn_c = z_nat.copy()
    zh_c = z_hat.copy()
    for sl in doc_slices:
        zn_c[sl] -= zn_c[sl].mean(axis=0, keepdims=True)
        zh_c[sl] -= zh_c[sl].mean(axis=0, keepdims=True)
    num = np.sum(zn_c * zh_c, axis=0)
    den = np.sqrt(np.sum(zn_c ** 2, axis=0) * np.sum(zh_c ** 2, axis=0))
    r = np.where(den > 1e-8, num / (den + 1e-12), np.nan)
    return {
        "n_valid": int(np.isfinite(r).sum()),
        "median_r_within": float(np.nanmedian(r)),
        "mean_r_within": float(np.nanmean(r)),
        "native_l0_sub": float((z_nat > 0).sum(axis=1).mean()),
        "hat_l0_sub": float((z_hat > 0).sum(axis=1).mean()),
    }


# ===================================================================== Frozen Packetizer Operator
def assign_tokens_to_spans(offsets, text_len, num_slots=NUM_SLOTS, min_tok_idx=8):
    """Assign each token idx >= min_tok_idx to one of num_slots equal-character spans [0, text_len).
    Uses character end offset (end - 1) clamped to [0, text_len - 1]."""
    slot_ids = np.full(len(offsets), -1, dtype=np.int32)
    L = max(1, int(text_len))
    for t, (st, en) in enumerate(offsets):
        if t < min_tok_idx:
            continue
        if en <= st:
            continue
        char_pos = min(L - 1, max(0, int(en) - 1))
        slot = min(num_slots - 1, (char_pos * num_slots) // L)
        slot_ids[t] = slot
    return slot_ids


def max_pool_spans(acts_np, slot_ids, num_slots=NUM_SLOTS):
    """Max-pool non-negative activations (T, d) into (num_slots, d)."""
    d = acts_np.shape[1]
    out = np.zeros((num_slots, d), dtype=np.float32)
    for k in range(num_slots):
        m = slot_ids == k
        if np.any(m):
            out[k] = acts_np[m].max(axis=0)
    return out


def fit_chunk_max_scales(chunk_max_matrix, min_pos=5, floor=1e-3):
    """Fit per-feature positive chunk-max median scale s_j on upstream val_calib chunks.
    chunk_max_matrix: (N_chunks, d_mask) non-negative."""
    d = chunk_max_matrix.shape[1]
    all_pos = chunk_max_matrix[chunk_max_matrix > 0.0]
    global_med = float(np.median(all_pos)) if len(all_pos) > 0 else 1.0
    global_med = max(floor, global_med)
    scales = np.full(d, global_med, dtype=np.float32)
    n_supported = 0
    for j in range(d):
        col = chunk_max_matrix[:, j]
        pos = col[col > 0.0]
        if len(pos) >= min_pos:
            scales[j] = max(floor, float(np.median(pos)))
            n_supported += 1
    return scales, {"global_fallback_scale": global_med, "n_supported": n_supported, "d": d}


def normalize_and_sparsify_packet(chunk_max, scales, top_m=TOP_M, cap=LOG_CAP):
    """Apply u = min(log1p(m / s_j), cap) and keep AT MOST top_m strictly positive entries per slot."""
    u = np.minimum(np.log1p(np.maximum(0.0, chunk_max) / scales[None, :]), cap).astype(np.float32)
    out = np.zeros_like(u)
    K, d = u.shape
    for k in range(K):
        row = u[k]
        pos_idx = np.where(row > 0.0)[0]
        if len(pos_idx) == 0:
            continue
        if len(pos_idx) <= top_m:
            out[k, pos_idx] = row[pos_idx]
        else:
            pos_vals = row[pos_idx]
            top_loc = np.argpartition(pos_vals, -top_m)[-top_m:]
            keep = pos_idx[top_loc]
            out[k, keep] = row[keep]
    return out


def packet_correspondence_metrics(P_gemma, P_llama, items):
    """Compute Preflight Packet Correspondence Gate on dev:
    same-passage vs within-domain length-matched wrong-passage cosine & support Jaccard."""
    N, K, _ = P_gemma.shape
    perm = make_domain_length_derangement(items, seed=999)

    def pair_scores(A, B):
        # A, B: (N, K, d)
        dot = np.sum(A * B, axis=2)  # (N, K)
        na = np.linalg.norm(A, axis=2)
        nb = np.linalg.norm(B, axis=2)
        cos = np.where((na > 1e-8) & (nb > 1e-8), dot / (na * nb + 1e-12), 0.0)
        ma = A > 0.0
        mb = B > 0.0
        inter = np.sum(ma & mb, axis=2).astype(np.float64)
        union = np.sum(ma | mb, axis=2).astype(np.float64)
        jacc = np.where(union > 0, inter / union, 0.0)
        return cos.mean(axis=1), jacc.mean(axis=1)  # per-doc means (N,)

    cos_same, jacc_same = pair_scores(P_gemma, P_llama)
    cos_wrong, jacc_wrong = pair_scores(P_gemma, P_llama[perm])

    cos_diff = paired_bootstrap(cos_same - cos_wrong)
    jacc_diff = paired_bootstrap(jacc_same - jacc_wrong)

    g_active = (P_gemma > 0.0).sum(axis=2)
    l_active = (P_llama > 0.0).sum(axis=2)
    finite_ok = bool(np.isfinite(P_gemma).all() and np.isfinite(P_llama).all())
    g_empty = float((g_active == 0).mean())
    l_empty = float((l_active == 0).mean())

    gate_pass = bool(
        finite_ok
        and g_empty < 0.05
        and l_empty < 0.05
        and cos_diff["mean"] > 0.0
        and cos_diff["p_two"] < 0.001
        and jacc_diff["mean"] > 0.0
        and jacc_diff["p_two"] < 0.001
    )
    return {
        "gate_pass": gate_pass,
        "finite_ok": finite_ok,
        "gemma_empty_slot_rate": g_empty,
        "llama_empty_slot_rate": l_empty,
        "gemma_mean_nnz_per_slot": float(g_active.mean()),
        "llama_mean_nnz_per_slot": float(l_active.mean()),
        "same_slot_cosine_mean": float(cos_same.mean()),
        "wrong_slot_cosine_mean": float(cos_wrong.mean()),
        "cosine_advantage": cos_diff,
        "same_slot_jaccard_mean": float(jacc_same.mean()),
        "wrong_slot_jaccard_mean": float(jacc_wrong.mean()),
        "jaccard_advantage": jacc_diff,
    }


# ===================================================================== TF-IDF Keywords-8 Helper
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "as", "is", "was", "are", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "can", "it", "its", "this", "that", "these",
    "those", "he", "she", "they", "them", "their", "his", "her", "we", "our", "you", "your", "i", "my",
    "not", "no", "if", "then", "than", "so", "also", "just", "about", "into", "over", "after", "before",
    "between", "out", "up", "down", "all", "any", "some", "one", "two", "more", "most", "other", "such",
    "when", "where", "which", "who", "whom", "what", "how", "there", "here", "said", "says", "new",
}


def fit_tfidf_idf(train_texts):
    """Fit document frequency strictly on train_texts."""
    df = collections.Counter()
    N = len(train_texts)
    for txt in train_texts:
        toks = {w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9_]{1,}", txt.lower()) if w not in STOPWORDS}
        for w in toks:
            df[w] += 1
    idf = {w: math.log((N + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    default_idf = math.log((N + 1.0) / 1.0) + 1.0
    return idf, default_idf


def extract_8_text_token_ids(text, qwen_tok, idf, default_idf, mode="first8", num_tokens=NUM_SLOTS):
    """Return exact `num_tokens` Qwen token IDs for First8 or Keywords8."""
    pad_id = qwen_tok.eos_token_id
    if mode == "first8":
        ids = qwen_tok.encode(text, add_special_tokens=False)[:num_tokens]
    elif mode == "keywords8":
        words = re.findall(r"[a-zA-Z][a-zA-Z0-9_]{1,}", text)
        counts = collections.Counter(w.lower() for w in words if w.lower() not in STOPWORDS)
        # Preserve original capitalization of first occurrence
        orig_case = {}
        for w in words:
            wl = w.lower()
            if wl not in orig_case:
                orig_case[wl] = w
        scored = sorted(
            counts.items(),
            key=lambda kv: (-(kv[1] * idf.get(kv[0], default_idf)), kv[0]),
        )
        kw_str = " ".join(orig_case[w] for w, _ in scored[:16])
        if not kw_str.strip():
            kw_str = text[:120]
        ids = qwen_tok.encode(kw_str, add_special_tokens=False)[:num_tokens]
    else:
        raise ValueError(mode)
    if len(ids) < num_tokens:
        ids = ids + [pad_id] * (num_tokens - len(ids))
    return ids[:num_tokens]


# ===================================================================== Neuralese Dataset Builder
def clean_sentences(text, max_sents=2, max_words=60):
    t = re.sub(r"\s+", " ", (text or "").strip())
    sents = re.split(r"(?<=[.!?])\s+", t)
    out = " ".join(sents[:max_sents]).strip()
    words = out.split()
    if len(words) > max_words:
        out = " ".join(words[:max_words]).rstrip(",;:") + "."
    return out


def build_neuralese_dataset(upstream_manifest_path, out_path, seed=42):
    """Build 2,900 strictly deduplicated 4-domain passages + gold summaries."""
    if os.path.exists(out_path):
        print(f"[data] Loading cached dataset from {out_path}", flush=True)
        return json.load(open(out_path))

    from datasets import load_dataset
    rng = random.Random(seed)
    dedup = Deduplicator(jaccard_thresh=0.25)

    # Block all 1,200 upstream PlatonicScope docs first!
    up = json.load(open(upstream_manifest_path))
    for d in up["docs"]:
        dedup.add_blocked(d["text"])
    print(f"[data] Blocked {len(up['docs'])} upstream PlatonicScope docs in deduplicator.", flush=True)

    need_per_dom = sum(SPLIT_PER_DOMAIN.values())  # 725

    def take_stream(it, parser_fn, target_n, domain_name):
        rows = []
        scanned = 0
        for r in it:
            scanned += 1
            parsed = parser_fn(r)
            if parsed is None:
                continue
            passage, summary = parsed
            pw = passage.split()
            sw = summary.split()
            if len(pw) < 55 or len(sw) < 10 or len(sw) > 75:
                continue
            if len(pw) > 280:
                passage = " ".join(pw[:280])
            if not dedup.add_if_unique(passage):
                continue
            rows.append({"domain": domain_name, "passage": passage, "summary": summary})
            if len(rows) >= target_n:
                break
        print(f"[data] {domain_name}: collected {len(rows)}/{target_n} (scanned {scanned})", flush=True)
        assert len(rows) >= target_n, f"Shortfall in {domain_name}: {len(rows)} < {target_n}"
        return rows

    # 1. News (CNN/DailyMail)
    def parse_news(r):
        art = re.sub(r"^\([^)]{1,30}\)\s*--\s*", "", (r.get("article") or "").strip())
        art = re.sub(r"\s+", " ", art)
        hl = re.sub(r"\s*\n+\s*", " ", (r.get("highlights") or "").strip())
        hl = re.sub(r"\s+", " ", hl)
        if not art or not hl:
            return None
        return art, clean_sentences(hl, max_sents=2, max_words=60)

    news_rows = take_stream(
        load_dataset("abisee/cnn_dailymail", "3.0.0", split="train", streaming=True),
        parse_news, need_per_dom, "news",
    )

    # 2. Wiki (body after lead -> lead 1-2 sentences, zero verbatim overlap)
    def parse_wiki(r):
        txt = (r.get("text") or "").strip()
        paras = [p.strip() for p in re.split(r"\n+", txt) if len(p.strip()) > 60]
        if len(paras) < 3:
            return None
        lead = clean_sentences(paras[0], max_sents=2, max_words=55)
        body = re.sub(r"\s+", " ", " ".join(paras[1:6]))
        if len(lead.split()) < 14 or len(body.split()) < 110:
            return None
        if lead[:40].lower() in body.lower():
            return None
        return body, lead

    wiki_rows = take_stream(
        load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True),
        parse_wiki, need_per_dom, "wiki",
    )

    # 3. Code (Python code -> concise task summary)
    def parse_code(r):
        code = (r.get("output") or "").strip()
        inst = re.sub(r"\s+", " ", (r.get("instruction") or "").strip())
        inp = re.sub(r"\s+", " ", (r.get("input") or "").strip())
        if len(code) < 180 or len(inst) < 25:
            return None
        # Strip leading markdown fences if any
        code = re.sub(r"^```[a-zA-Z]*\n?", "", code)
        code = re.sub(r"\n?```$", "", code).strip()
        summ = inst if not inp or len(inp) > 80 else f"{inst} Input: {inp}"
        summ = clean_sentences(summ, max_sents=2, max_words=55)
        return code, summ

    code_rows = take_stream(
        load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True),
        parse_code, need_per_dom, "code",
    )

    # 4. Science & Math (50% SciQ support -> Q+A summary, 50% GSM8K worked solution -> problem+answer)
    n_sciq = need_per_dom // 2
    n_gsm = need_per_dom - n_sciq

    def parse_sciq(r):
        sup = re.sub(r"\s+", " ", (r.get("support") or "").strip())
        q = re.sub(r"\s+", " ", (r.get("question") or "").strip())
        ans = re.sub(r"\s+", " ", (r.get("correct_answer") or "").strip())
        if len(sup.split()) < 55 or not q or not ans:
            return None
        summ = clean_sentences(f"This scientific passage explains: {q} The answer is {ans}.", max_sents=2, max_words=55)
        return sup, summ

    def parse_gsm(r):
        sol = re.sub(r"\s+", " ", (r.get("answer") or "").strip())
        q = re.sub(r"\s+", " ", (r.get("question") or "").strip())
        if "####" not in sol or len(sol.split()) < 55 or not q:
            return None
        body, final_ans = sol.rsplit("####", 1)
        body = re.sub(r"<<[^>]+>>", "", body).strip()
        final_ans = final_ans.strip()
        summ = clean_sentences(f"This math solution answers: {q} The final answer is {final_ans}.", max_sents=2, max_words=60)
        return body, summ

    sciq_rows = take_stream(
        load_dataset("allenai/sciq", split="train", streaming=True),
        parse_sciq, n_sciq, "science_math",
    )
    gsm_rows = take_stream(
        load_dataset("openai/gsm8k", "main", split="train", streaming=True),
        parse_gsm, n_gsm, "science_math",
    )
    sm_rows = sciq_rows + gsm_rows

    splits = {"train": [], "dev": [], "test": []}
    for dom_rows in [news_rows, wiki_rows, code_rows, sm_rows]:
        rng.shuffle(dom_rows)
        ptr = 0
        for sp in ("train", "dev", "test"):
            cnt = SPLIT_PER_DOMAIN[sp]
            splits[sp].extend(dom_rows[ptr:ptr + cnt])
            ptr += cnt

    for sp in splits:
        rng.shuffle(splits[sp])
        for idx, it in enumerate(splits[sp]):
            it["id"] = f"{sp}_{idx:04d}"

    data = {"seed": seed, "splits": splits}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(data, open(out_path, "w"), ensure_ascii=False)
    print(f"[data] Saved { {k: len(v) for k, v in splits.items()} } -> {out_path}", flush=True)
    return data


# ===================================================================== Reader Adapters
class SparseReaderAdapter(nn.Module):
    """Tiny Layer-0 Reader Adapter: sparse concept packets (B, K, d_in) -> Qwen L0 embeddings (B, K, d_model)."""
    def __init__(self, d_in, d_model=3584, hidden=1536, num_slots=NUM_SLOTS, init_rms=0.025):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.pos_emb = nn.Parameter(torch.randn(num_slots, d_model) * (init_rms * 0.25))
        # Initialize fc2 small so initial RMS matches Qwen's embedding RMS
        nn.init.normal_(self.fc2.weight, std=init_rms / math.sqrt(hidden))
        nn.init.zeros_(self.fc2.bias)
        self.out_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, z):
        # z: (B, K, d_in)
        h = self.ln(F.gelu(self.fc1(z)))
        e = self.fc2(h) + self.pos_emb[None, :, :]
        return self.out_scale * e


class Text8ResidualAdapter(nn.Module):
    """Matched-capacity residual Layer-0 adapter for fair 8-token text control (A2_*_adapted)."""
    def __init__(self, d_model=3584, hidden=1536, num_slots=NUM_SLOTS):
        super().__init__()
        self.ln0 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(num_slots, d_model))
        # Zero-init residual so step 0 == exact frozen Qwen raw embeddings!
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, e_text):
        h = self.ln1(F.gelu(self.fc1(self.ln0(e_text))))
        return e_text + self.fc2(h) + self.pos_emb[None, :, :]


def corrupt_packets_train(z, feat_drop=0.15, noise_std=0.15):
    """Feature dropout + multiplicative Gaussian jitter on active entries during Gemma training."""
    if feat_drop > 0.0:
        keep = (torch.rand_like(z) >= feat_drop).to(z.dtype)
        z = z * keep
    if noise_std > 0.0:
        mult = torch.clamp(1.0 + torch.randn_like(z) * noise_std, min=0.0)
        z = z * mult
    return z


# ===================================================================== SN-H5 Surgery Helpers
def build_matched_random_ablation(packet, target_local_ids, prev_vec, rng):
    """Given packet (K, d_mask) and target_local_ids to zero, return:
      - ablated_target: packet with target_local_ids zeroed (no refilling!)
      - ablated_random: packet with exact same per-slot count of non-target active entries zeroed,
        greedily matched on (value, log(prev)).
      - n_removed_entries: total (slot, feat) entries zeroed."""
    K, d = packet.shape
    target_set = set(int(i) for i in target_local_ids)
    abl_t = packet.copy()
    abl_r = packet.copy()
    log_prev = np.log(np.asarray(prev_vec, dtype=np.float64) + 1e-8)

    n_removed = 0
    for k in range(K):
        row = packet[k]
        active = np.where(row > 0.0)[0]
        t_active = [int(j) for j in active if int(j) in target_set]
        if not t_active:
            continue
        for j in t_active:
            abl_t[k, j] = 0.0
        n_removed += len(t_active)

        cand = [int(j) for j in active if int(j) not in target_set]
        if not cand:
            continue
        # Greedy match each target active entry to closest unused non-target active entry
        avail = set(cand)
        rng.shuffle(t_active)
        for tj in t_active:
            if not avail:
                break
            tv = float(row[tj])
            tlp = float(log_prev[tj])
            best_c = min(
                avail,
                key=lambda cj: abs(float(row[cj]) - tv) + 0.25 * abs(float(log_prev[cj]) - tlp),
            )
            abl_r[k, best_c] = 0.0
            avail.remove(best_c)
    return abl_t, abl_r, n_removed


# ===================================================================== GPU Extraction Pipeline
@torch.no_grad()
def align_pair_docs(docs, tok_gemma, tok_llama, max_anchors=80, max_tokens=256):
    """Exact cross-tokenizer character-end anchor alignment between Gemma & Llama (skip t<8)."""
    aligned = []
    for d in docs:
        txt = d["text"]
        eg = tok_gemma(txt, return_offsets_mapping=True, truncation=True, max_length=max_tokens, add_special_tokens=True)
        el = tok_llama(txt, return_offsets_mapping=True, truncation=True, max_length=max_tokens, add_special_tokens=True)
        mg, ml = {}, {}
        for idx, (s, e) in enumerate(eg["offset_mapping"]):
            if idx >= 8 and e > s and e not in mg:
                mg[e] = idx
        for idx, (s, e) in enumerate(el["offset_mapping"]):
            if idx >= 8 and e > s and e not in ml:
                ml[e] = idx
        common = sorted(set(mg.keys()) & set(ml.keys()))
        if len(common) > max_anchors:
            pick = np.linspace(0, len(common) - 1, max_anchors).round().astype(int)
            common = [common[i] for i in sorted(set(pick))]
        if not common:
            continue
        aligned.append({
            "doc_id": d["doc_id"],
            "split": d["split"],
            "text": txt,
            "g_ids": eg["input_ids"],
            "l_ids": el["input_ids"],
            "g_pos": [mg[c] for c in common],
            "l_pos": [ml[c] for c in common],
        })
    return aligned


@torch.no_grad()
def extract_anchors_for_model(model, layer_idx, aligned_docs, key_prefix, bs=16):
    """Extract anchored post-block residuals in bf16 -> fp32 numpy array + split/doc metadata."""
    layers = get_layers(model)
    buf = {}
    def hook_fn(_m, _inp, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
    handle = layers[layer_idx].register_forward_hook(hook_fn)
    dev = next(model.parameters()).device

    xs, splits, doc_ids = [], [], []
    for i in range(0, len(aligned_docs), bs):
        batch = aligned_docs[i:i + bs]
        seqs = [b[f"{key_prefix}_ids"] for b in batch]
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
        mask = torch.zeros((len(batch), max_l), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            inp[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, :len(s)] = 1
        _ = model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
        H = buf["h"]  # (B, L, d) in bf16
        for bi, b in enumerate(batch):
            pos = b[f"{key_prefix}_pos"]
            xs.append(H[bi, pos].float().cpu().numpy())
            splits.extend([b["split"]] * len(pos))
            doc_ids.extend([b["doc_id"]] * len(pos))
    handle.remove()
    return np.concatenate(xs, axis=0), np.array(splits), np.array(doc_ids)


@torch.no_grad()
def extract_span_chunk_max(
    model, tok, layer_idx, texts, sae, feat_ids_np, thresholds_np,
    ridge_mp=None, max_tokens=384, bs=16,
):
    """Run model once over `texts`, optionally project via ridge_mp -> Gemma L22 space,
    encode JumpReLU on feat_ids_np, and max-pool into (N, 8, len(feat_ids_np)) float32."""
    layers = get_layers(model)
    buf = {}
    def hook_fn(_m, _inp, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
    handle = layers[layer_idx].register_forward_hook(hook_fn)
    dev = next(model.parameters()).device

    feat_ids_t = torch.tensor(feat_ids_np, dtype=torch.long, device=sae.device)
    th_t = torch.tensor(thresholds_np, dtype=torch.float32, device=sae.device)

    if ridge_mp is not None:
        mu_B = torch.tensor(ridge_mp["mu_B"], dtype=torch.float32, device=sae.device)
        mu_A = torch.tensor(ridge_mp["mu_A"], dtype=torch.float32, device=sae.device)
        W_r = torch.tensor(ridge_mp["W"], dtype=torch.float32, device=sae.device)
    else:
        mu_B = mu_A = W_r = None

    N = len(texts)
    d_m = len(feat_ids_np)
    out = np.zeros((N, NUM_SLOTS, d_m), dtype=np.float32)

    for i in range(0, N, bs):
        bt = texts[i:i + bs]
        enc = tok(
            bt, return_offsets_mapping=True, padding=True, truncation=True,
            max_length=max_tokens, add_special_tokens=True, return_tensors="pt",
        )
        inp = enc["input_ids"].to(dev)
        mask = enc["attention_mask"].to(dev)
        offsets_batch = enc["offset_mapping"]
        _ = model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
        H = buf["h"]  # (B, L, d) in bf16
        for bi, txt in enumerate(bt):
            valid_len = int(mask[bi].sum().item())
            h_doc = H[bi, :valid_len].to(sae.device, dtype=torch.float32)
            if ridge_mp is not None:
                h_doc = mu_A[None, :] + (h_doc - mu_B[None, :]) @ W_r
            acts = sae.encode_masked_gpu(h_doc, feat_ids_t, th_t).cpu().numpy()  # (valid_len, d_m)
            offs = offsets_batch[bi][:valid_len].tolist()
            slot_ids = assign_tokens_to_spans(offs, len(txt), num_slots=NUM_SLOTS, min_tok_idx=8)
            out[i + bi] = max_pool_spans(acts, slot_ids, num_slots=NUM_SLOTS)

    handle.remove()
    return out


@torch.no_grad()
def extract_probe_doc_max(
    model, tok, layer_idx, texts, sae, feat_ids_np, thresholds_np,
    ridge_mp=None, max_tokens=128, bs=24,
):
    """Max post-JumpReLU activation across tokens t>=2 per probe sentence (probes are 1-sentence)."""
    layers = get_layers(model)
    buf = {}
    def hook_fn(_m, _inp, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()
    handle = layers[layer_idx].register_forward_hook(hook_fn)
    dev = next(model.parameters()).device

    feat_ids_t = torch.tensor(feat_ids_np, dtype=torch.long, device=sae.device)
    th_t = torch.tensor(thresholds_np, dtype=torch.float32, device=sae.device)
    if ridge_mp is not None:
        mu_B = torch.tensor(ridge_mp["mu_B"], dtype=torch.float32, device=sae.device)
        mu_A = torch.tensor(ridge_mp["mu_A"], dtype=torch.float32, device=sae.device)
        W_r = torch.tensor(ridge_mp["W"], dtype=torch.float32, device=sae.device)
    else:
        mu_B = mu_A = W_r = None

    out = np.zeros((len(texts), len(feat_ids_np)), dtype=np.float32)
    for i in range(0, len(texts), bs):
        bt = texts[i:i + bs]
        enc = tok(bt, padding=True, truncation=True, max_length=max_tokens, add_special_tokens=True, return_tensors="pt")
        inp = enc["input_ids"].to(dev)
        mask = enc["attention_mask"].to(dev)
        _ = model(input_ids=inp, attention_mask=mask, use_cache=False, logits_to_keep=1)
        H = buf["h"]
        for bi in range(len(bt)):
            vlen = int(mask[bi].sum().item())
            start = 2 if vlen > 3 else 1
            h_doc = H[bi, start:vlen].to(sae.device, dtype=torch.float32)
            if ridge_mp is not None:
                h_doc = mu_A[None, :] + (h_doc - mu_B[None, :]) @ W_r
            acts = sae.encode_masked_gpu(h_doc, feat_ids_t, th_t)
            out[i + bi] = acts.max(dim=0).values.cpu().numpy()
    handle.remove()
    return out


# ===================================================================== Qwen Receiver Training & Eval
def build_qwen_prompt_parts(qwen_tok):
    """Return fixed prefix_ids and suffix_ids wrapping the 8-position slot cleanly in Qwen ChatML."""
    prefix_str = (
        "<|im_start|>system\nYou are a concise, faithful summarizer.<|im_end|>\n"
        "<|im_start|>user\nHidden passage representation:\n<|neuralese|>"
    )
    suffix_str = (
        "</|neuralese|>\nWrite a concise 1-2 sentence factual summary of the hidden passage.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    prefix_ids = qwen_tok.encode(prefix_str, add_special_tokens=False)
    suffix_ids = qwen_tok.encode(suffix_str, add_special_tokens=False)
    eos_id = qwen_tok.encode("<|im_end|>", add_special_tokens=False)[0]
    return prefix_ids, suffix_ids, eos_id


def tokenize_targets(items, qwen_tok, eos_id, max_target_len=96):
    targs = []
    for it in items:
        ids = qwen_tok.encode(it["summary"].strip(), add_special_tokens=False)[:max_target_len - 1]
        ids.append(eos_id)
        targs.append(ids)
    return targs


def make_batch_embeds_and_labels(
    qwen_embed, prefix_emb, suffix_emb, slot_embeds, target_id_list, pad_id, dev,
):
    """Construct right-padded (inputs_embeds, attention_mask, labels) for exact causal LM NLL.
    slot_embeds: (B, K, d_model) or None (for A0_NoContext)."""
    B = len(target_id_list)
    Lp = prefix_emb.shape[0]
    Ls = suffix_emb.shape[0]
    K = 0 if slot_embeds is None else slot_embeds.shape[1]
    ctx_len = Lp + K + Ls
    max_t = max(len(t) for t in target_id_list)
    total_len = ctx_len + max_t

    d_model = prefix_emb.shape[1]
    dtype = prefix_emb.dtype
    embeds = torch.zeros((B, total_len, d_model), dtype=dtype, device=dev)
    attn = torch.zeros((B, total_len), dtype=torch.long, device=dev)
    labels = torch.full((B, total_len), -100, dtype=torch.long, device=dev)

    embeds[:, :Lp, :] = prefix_emb[None, :, :]
    if slot_embeds is not None:
        embeds[:, Lp:Lp + K, :] = slot_embeds.to(dtype)
    embeds[:, Lp + K:ctx_len, :] = suffix_emb[None, :, :]
    attn[:, :ctx_len] = 1

    pad_emb = qwen_embed(torch.tensor([pad_id], device=dev))[0].to(dtype)
    for bi, tids in enumerate(target_id_list):
        t_len = len(tids)
        t_tensor = torch.tensor(tids, dtype=torch.long, device=dev)
        embeds[bi, ctx_len:ctx_len + t_len, :] = qwen_embed(t_tensor).to(dtype)
        attn[bi, ctx_len:ctx_len + t_len] = 1
        labels[bi, ctx_len:ctx_len + t_len] = t_tensor
        if t_len < max_t:
            embeds[bi, ctx_len + t_len:, :] = pad_emb

    return embeds, attn, labels


@torch.no_grad()
def evaluate_nll_per_item(
    qwen, qwen_embed, prefix_emb, suffix_emb, target_id_list, pad_id,
    slot_fn, n_items, bs=16,
):
    """Compute exact per-document mean token NLL (nats/token) on target summaries."""
    dev = prefix_emb.device
    nlls = np.zeros(n_items, dtype=np.float64)
    for i in range(0, n_items, bs):
        j = min(n_items, i + bs)
        slots = slot_fn(i, j)  # (b, K, d_model) or None
        embeds, attn, labels = make_batch_embeds_and_labels(
            qwen_embed, prefix_emb, suffix_emb, slots, target_id_list[i:j], pad_id, dev,
        )
        out = qwen(inputs_embeds=embeds, attention_mask=attn, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        loss_tok = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape(shift_labels.shape)
        valid = (shift_labels != -100).float()
        doc_nll = (loss_tok * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        nlls[i:j] = doc_nll.cpu().numpy()
    return nlls


@torch.no_grad()
def generate_summaries(
    qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, slot_fn, n_items,
    bs=32, max_new_tokens=72,
):
    """Batched greedy generation (exact fixed prompt length -> zero padding needed!)."""
    dev = prefix_emb.device
    dtype = prefix_emb.dtype
    Lp = prefix_emb.shape[0]
    Ls = suffix_emb.shape[0]
    gens = []
    for i in range(0, n_items, bs):
        j = min(n_items, i + bs)
        b = j - i
        slots = slot_fn(i, j)
        if slots is None:
            prompt_emb = torch.cat([
                prefix_emb[None, :, :].expand(b, -1, -1),
                suffix_emb[None, :, :].expand(b, -1, -1),
            ], dim=1)
        else:
            prompt_emb = torch.cat([
                prefix_emb[None, :, :].expand(b, -1, -1),
                slots.to(dtype),
                suffix_emb[None, :, :].expand(b, -1, -1),
            ], dim=1)
        attn = torch.ones((b, prompt_emb.shape[1]), dtype=torch.long, device=dev)
        out_ids = qwen.generate(
            inputs_embeds=prompt_emb,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=[eos_id, qwen_tok.eos_token_id],
            pad_token_id=qwen_tok.eos_token_id,
        )
        # When inputs_embeds is passed, transformers returns ONLY the generated token IDs
        for row in out_ids:
            txt = qwen_tok.decode(row.tolist(), skip_special_tokens=True).strip()
            gens.append(txt)
    return gens


def train_adapter(
    adapter, qwen, qwen_embed, prefix_emb, suffix_emb,
    train_inputs, train_targets, dev_inputs, dev_targets, pad_id,
    is_sparse=True, epochs=4, bs=16, lr=3e-4, seed=42, tag="adapter",
):
    """Train SparseReaderAdapter or Text8ResidualAdapter on Gemma/text train split, select best dev NLL."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = prefix_emb.device
    adapter = adapter.to(dev)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)
    n_tr = len(train_targets)
    steps_per_ep = math.ceil(n_tr / bs)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def eval_dev():
        adapter.eval()
        def slot_fn(i, j):
            if is_sparse:
                z = torch.as_tensor(dev_inputs[i:j], dtype=torch.float32, device=dev)
                return adapter(z)
            else:
                tids = torch.as_tensor(dev_inputs[i:j], dtype=torch.long, device=dev)
                return adapter(qwen_embed(tids).float())
        return float(evaluate_nll_per_item(
            qwen, qwen_embed, prefix_emb, suffix_emb, dev_targets, pad_id, slot_fn, len(dev_targets), bs=bs,
        ).mean())

    best_dev = eval_dev()
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    print(f"[train:{tag}] ep0 (init) dev_nll={best_dev:.4f}", flush=True)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        adapter.train()
        order = np.random.permutation(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for s in range(0, n_tr, bs):
            idx = order[s:s + bs]
            if is_sparse:
                z = torch.as_tensor(train_inputs[idx], dtype=torch.float32, device=dev)
                z = corrupt_packets_train(z, feat_drop=0.15, noise_std=0.15)
                slots = adapter(z)
            else:
                tids = torch.as_tensor(train_inputs[idx], dtype=torch.long, device=dev)
                slots = adapter(qwen_embed(tids).float())
            targs = [train_targets[k] for k in idx]
            embeds, attn, labels = make_batch_embeds_and_labels(
                qwen_embed, prefix_emb, suffix_emb, slots, targs, pad_id, dev,
            )
            out = qwen(inputs_embeds=embeds, attention_mask=attn, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        dev_nll = eval_dev()
        mark = ""
        if dev_nll < best_dev:
            best_dev = dev_nll
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            mark = " *best*"
        print(
            f"[train:{tag}] ep{ep}/{epochs} tr_nll={tr_loss_sum/max(1,n_batches):.4f} "
            f"dev_nll={dev_nll:.4f}{mark} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    adapter.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    adapter.eval()
    return adapter, best_dev


# ===================================================================== CPU Unit Tests
def run_unit_tests():
    print("Running SparseNeuralese v0.2 CPU unit tests...", flush=True)
    # 1. Deduplicator test
    dd = Deduplicator(jaccard_thresh=0.25)
    t1 = "The quick brown fox jumps over the lazy dog in the quiet sunlit forest meadow."
    t2 = "The quick brown fox jumps over the lazy dog near a completely different river."
    t3 = "Quantum mechanics describes discrete energy levels of electrons orbiting atomic nuclei."
    assert dd.add_if_unique(t1) is True
    assert dd.add_if_unique(t2) is False, "Deduplicator failed to catch prefix/shingle overlap"
    assert dd.add_if_unique(t3) is True

    # 2. Equal-char span assignment & max-pooling + top-64 post-normalization
    txt = "0123456789" * 8  # len 80 -> 8 spans of 10 chars each
    offsets = [(0, 0)] + [(i * 4, (i + 1) * 4) for i in range(20)]  # 21 tokens
    sids = assign_tokens_to_spans(offsets, len(txt), num_slots=8, min_tok_idx=8)
    assert np.all(sids[:8] == -1), "Tokens < 8 must be skipped!"
    assert np.all((sids[8:] >= 0) & (sids[8:] < 8))

    rng = np.random.default_rng(7)
    acts = np.maximum(0.0, rng.standard_normal((21, 200)).astype(np.float32) - 0.8)
    cm = max_pool_spans(acts, sids, num_slots=8)
    assert cm.shape == (8, 200) and np.all(cm >= 0.0)
    scales, meta = fit_chunk_max_scales(np.vstack([cm, cm + 0.1, cm + 0.2, cm + 0.3, cm + 0.4, cm + 0.5]))
    assert scales.shape == (200,) and np.all(scales >= 1e-3)
    pkt = normalize_and_sparsify_packet(cm, scales, top_m=16, cap=4.0)
    assert pkt.shape == (8, 200)
    assert np.all(pkt <= 4.0 + 1e-6) and np.all(pkt >= 0.0)
    assert np.all((pkt > 0).sum(axis=1) <= 16), "Top-M sparsity violated!"
    # Genuine zeros preserved: if slot 0 had no tokens (t<8 skipped), slot 0 must stay all-zero!
    assert np.all(pkt[0] == 0.0), "Empty slot 0 should remain zero!"

    # 3. Domain+length matched strict derangement
    fake_items = [{"domain": DOMAINS[i % 4], "passage": "x" * (100 + 7 * i)} for i in range(40)]
    for sd in (0, 1, 2):
        perm = make_domain_length_derangement(fake_items, seed=sd)
        for i, p in enumerate(perm):
            assert p != i and fake_items[p]["domain"] == fake_items[i]["domain"]

    # 4. Preflight packet correspondence gate sanity (identical vs independent noise)
    P_g = np.maximum(0.0, rng.standard_normal((40, 8, 128)).astype(np.float32) - 1.2)
    P_l = np.maximum(0.0, P_g + 0.15 * rng.standard_normal(P_g.shape).astype(np.float32))
    gate = packet_correspondence_metrics(P_g, P_l, fake_items)
    assert gate["gate_pass"] is True, f"Expected preflight gate PASS on correlated packets: {gate}"

    # 5. Matched random ablation operator (exact count & no refill)
    p0 = np.zeros((8, 100), dtype=np.float32)
    for k in range(8):
        p0[k, :20] = np.linspace(0.5, 3.0, 20)
    prev_vec = np.linspace(0.001, 0.05, 100)
    abl_t, abl_r, n_rem = build_matched_random_ablation(p0, [0, 1, 2, 3, 4], prev_vec, random.Random(42))
    assert n_rem == 8 * 5
    assert int((abl_t > 0).sum()) == int((p0 > 0).sum()) - n_rem
    assert int((abl_r > 0).sum()) == int((p0 > 0).sum()) - n_rem
    assert np.all(abl_t[:, :5] == 0.0)
    assert np.all(abl_r[:, :5] == p0[:, :5]), "Random ablation must never touch target features!"

    # 6. Adapter shapes & residual zero-init
    sr = SparseReaderAdapter(d_in=4298, d_model=128, hidden=64)
    z = torch.randn(4, 8, 4298)
    out = sr(z)
    assert out.shape == (4, 8, 128)
    tr = Text8ResidualAdapter(d_model=128, hidden=64)
    e0 = torch.randn(4, 8, 128)
    assert torch.allclose(tr(e0), e0, atol=1e-6), "Text8ResidualAdapter must start as exact identity!"

    # 7. Exact AUROC
    assert abs(compute_auroc([2, 3, 4], [0, 1]) - 1.0) < 1e-9
    assert abs(compute_auroc([0, 1], [2, 3, 4]) - 0.0) < 1e-9
    print("ALL 7 CPU UNIT TESTS PASSED!", flush=True)


# ===================================================================== Main GPU Pipeline
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--work-dir", default="/content/sn")
    ap.add_argument("--masks-json", default="/content/sn/feature_masks.json")
    ap.add_argument("--upstream-manifest", default="/content/sn/corpus_manifest.json")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    t_global = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    work = Path(args.work_dir)
    res_dir = work / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Load locked feature masks
    masks = json.load(open(args.masks_json))
    q_univ_ids = np.array(masks["q_universal_ids"], dtype=np.int64)          # 4,298
    h3_univ_ids = np.array(masks["h3_univ_matched_ids"], dtype=np.int64)     # 625
    h3_nonuniv_ids = np.array(masks["h3_nonuniv_matched_ids"], dtype=np.int64)  # 625
    # Union of all features we ever need (4,298 + 625 = 4,923) -> extract ONCE per sender!
    union_ids = np.array(sorted(set(q_univ_ids.tolist()) | set(h3_univ_ids.tolist()) | set(h3_nonuniv_ids.tolist())), dtype=np.int64)
    id_to_union = {int(fid): idx for idx, fid in enumerate(union_ids)}
    idx_q_univ = np.array([id_to_union[int(fid)] for fid in q_univ_ids], dtype=np.int64)
    idx_h3_univ = np.array([id_to_union[int(fid)] for fid in h3_univ_ids], dtype=np.int64)
    idx_h3_nonuniv = np.array([id_to_union[int(fid)] for fid in h3_nonuniv_ids], dtype=np.int64)
    print(f"[init] Masks loaded: Q_Univ={len(q_univ_ids)}, H3={len(h3_univ_ids)} vs {len(h3_nonuniv_ids)}, union={len(union_ids)}", flush=True)

    # Build/load strictly deduplicated Neuralese dataset
    dataset = build_neuralese_dataset(args.upstream_manifest, str(work / "neuralese_dataset.json"), seed=args.seed)
    train_items = dataset["splits"]["train"]
    dev_items = dataset["splits"]["dev"]
    test_items = dataset["splits"]["test"]

    # Upstream corpus docs
    up_docs = json.load(open(args.upstream_manifest))["docs"]
    val_calib_texts = [d["text"] for d in up_docs if d["split"] == "val_calib"]

    # Flatten SN-H5 probe sentences
    probe_names = list(CONCEPT_PROBES.keys())
    probe_texts = []
    probe_slices = {}
    for cname in probe_names:
        s0 = len(probe_texts)
        probe_texts.extend(CONCEPT_PROBES[cname]["pos"])
        s1 = len(probe_texts)
        probe_texts.extend(CONCEPT_PROBES[cname]["neg"])
        s2 = len(probe_texts)
        probe_slices[cname] = (s0, s1, s2)

    from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration

    # Align upstream anchors across Gemma & Llama tokenizers
    tok_gemma = AutoTokenizer.from_pretrained(GEMMA_REPO)
    tok_llama = AutoTokenizer.from_pretrained(LLAMA_REPO)
    tok_gemma.padding_side = "right"
    tok_llama.padding_side = "right"
    if tok_gemma.pad_token is None:
        tok_gemma.pad_token = tok_gemma.eos_token
    if tok_llama.pad_token is None:
        tok_llama.pad_token = tok_llama.eos_token
    aligned_docs = align_pair_docs(up_docs, tok_gemma, tok_llama, max_anchors=80, max_tokens=256)
    print(f"[stage1] Aligned {len(aligned_docs)} upstream docs between Gemma & Llama.", flush=True)

    # Load frozen Gemma Scope 2 SAE
    sae = JumpReLUSAE.from_hf(device="cuda")
    native_th = sae.threshold.cpu().numpy()

    # ===================================================================== STAGE 1A: GEMMA-3-4B-IT
    print(f"\n[stage1A] Loading {GEMMA_REPO}...", flush=True)
    t1 = time.time()
    gemma = Gemma3ForConditionalGeneration.from_pretrained(GEMMA_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    gemma.eval()

    X_gemma_up, up_splits, up_doc_ids = extract_anchors_for_model(gemma, GEMMA_LAYER, aligned_docs, "g", bs=16)
    print(f"[stage1A] Upstream Gemma anchors: {X_gemma_up.shape} ({time.time()-t1:.1f}s)", flush=True)

    # Gemma val_calib chunks -> chunk-max scales s_j^G
    cm_g_valcal = extract_span_chunk_max(
        gemma, tok_gemma, GEMMA_LAYER, val_calib_texts, sae, union_ids, native_th, ridge_mp=None, bs=16,
    )
    scales_g_union, scales_g_meta = fit_chunk_max_scales(cm_g_valcal.reshape(-1, len(union_ids)))
    print(f"[stage1A] Gemma chunk-max scales fit: {scales_g_meta}", flush=True)

    # Gemma packets for train (2,400), dev (200), test (300)
    print("[stage1A] Extracting Gemma Neuralese packets (train/dev/test)...", flush=True)
    cm_g_train = extract_span_chunk_max(
        gemma, tok_gemma, GEMMA_LAYER, [x["passage"] for x in train_items], sae, union_ids, native_th, bs=16,
    )
    cm_g_dev = extract_span_chunk_max(
        gemma, tok_gemma, GEMMA_LAYER, [x["passage"] for x in dev_items], sae, union_ids, native_th, bs=16,
    )
    cm_g_test = extract_span_chunk_max(
        gemma, tok_gemma, GEMMA_LAYER, [x["passage"] for x in test_items], sae, union_ids, native_th, bs=16,
    )

    # Gemma SN-H5 probe scores (on Q_Universal)
    probe_g = extract_probe_doc_max(
        gemma, tok_gemma, GEMMA_LAYER, probe_texts, sae, q_univ_ids, native_th, bs=24,
    )
    print(f"[stage1A] Gemma complete in {time.time()-t1:.1f}s! Freeing Gemma VRAM...", flush=True)
    del gemma
    gc.collect()
    torch.cuda.empty_cache()

    # ===================================================================== STAGE 1B: LLAMA-3.1-8B-INSTRUCT
    print(f"\n[stage1B] Loading {LLAMA_REPO}...", flush=True)
    t2 = time.time()
    llama = AutoModelForCausalLM.from_pretrained(LLAMA_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    llama.eval()

    X_llama_up, _, _ = extract_anchors_for_model(llama, LLAMA_LAYER, aligned_docs, "l", bs=16)
    print(f"[stage1B] Upstream Llama anchors: {X_llama_up.shape} ({time.time()-t2:.1f}s)", flush=True)

    # Fit Ridge W_fwd strictly on train_align / val_select
    m_tr = up_splits == "train_align"
    m_vs = up_splits == "val_select"
    m_vc = up_splits == "val_calib"
    m_te = (up_splits == "test_fold_A") | (up_splits == "test_fold_B")

    ridge_mp = fit_ridge_select(X_llama_up[m_tr], X_gemma_up[m_tr], X_llama_up[m_vs], X_gemma_up[m_vs])
    print(f"[stage1B] Llama->Gemma Ridge fit: lam={ridge_mp['lam']}, val_mse={ridge_mp['val_mse']:.2f}", flush=True)

    X_hat_vc = apply_linear_map(X_llama_up[m_vc], ridge_mp)
    cal_out = calibrate_thresholds(sae, X_gemma_up[m_vc], X_hat_vc, up_doc_ids[m_vc])
    llama_th = cal_out["thresholds"]
    print(f"[stage1B] JumpReLU val_calib thresholds: n_per_feat={cal_out['n_per_feat']}, c={cal_out['fallback_scale_c']:.3f}", flush=True)

    # Verify refit on upstream test_fold_A+B
    X_hat_te = apply_linear_map(X_llama_up[m_te], ridge_mp)
    refit_verify = quick_verify_r_within(sae, X_gemma_up[m_te], X_hat_te, up_doc_ids[m_te], llama_th, q_univ_ids)
    print(f"[stage1B] Upstream refit verify on Q_Universal: {refit_verify}", flush=True)

    # Free big upstream arrays
    del X_gemma_up, X_llama_up, X_hat_vc, X_hat_te
    gc.collect()

    # Llama val_calib chunks -> chunk-max scales s_j^L
    cm_l_valcal = extract_span_chunk_max(
        llama, tok_llama, LLAMA_LAYER, val_calib_texts, sae, union_ids, llama_th, ridge_mp=ridge_mp, bs=16,
    )
    scales_l_union, scales_l_meta = fit_chunk_max_scales(cm_l_valcal.reshape(-1, len(union_ids)))
    print(f"[stage1B] Llama chunk-max scales fit: {scales_l_meta}", flush=True)

    # Llama packets ONLY for dev (200) & test (300) — NEVER train!
    cm_l_dev = extract_span_chunk_max(
        llama, tok_llama, LLAMA_LAYER, [x["passage"] for x in dev_items], sae, union_ids, llama_th, ridge_mp=ridge_mp, bs=16,
    )
    cm_l_test = extract_span_chunk_max(
        llama, tok_llama, LLAMA_LAYER, [x["passage"] for x in test_items], sae, union_ids, llama_th, ridge_mp=ridge_mp, bs=16,
    )

    # Llama SN-H5 probe scores (on Q_Universal)
    probe_l = extract_probe_doc_max(
        llama, tok_llama, LLAMA_LAYER, probe_texts, sae, q_univ_ids, llama_th, ridge_mp=ridge_mp, bs=24,
    )
    print(f"[stage1B] Llama complete in {time.time()-t2:.1f}s! Freeing Llama & SAE VRAM...", flush=True)
    del llama, sae
    gc.collect()
    torch.cuda.empty_cache()

    # ===================================================================== STAGE 2: PACKETIZE & PREFLIGHT GATE
    def build_packets_from_cm(cm, idx_sub, scales_sub):
        N = cm.shape[0]
        P = np.zeros((N, NUM_SLOTS, len(idx_sub)), dtype=np.float32)
        for i in range(N):
            P[i] = normalize_and_sparsify_packet(cm[i][:, idx_sub], scales_sub, top_m=TOP_M, cap=LOG_CAP)
        return P

    # Primary Q_Universal (4,298) packets
    P_g_tr_univ = build_packets_from_cm(cm_g_train, idx_q_univ, scales_g_union[idx_q_univ])
    P_g_dv_univ = build_packets_from_cm(cm_g_dev, idx_q_univ, scales_g_union[idx_q_univ])
    P_g_te_univ = build_packets_from_cm(cm_g_test, idx_q_univ, scales_g_union[idx_q_univ])
    P_l_dv_univ = build_packets_from_cm(cm_l_dev, idx_q_univ, scales_l_union[idx_q_univ])
    P_l_te_univ = build_packets_from_cm(cm_l_test, idx_q_univ, scales_l_union[idx_q_univ])

    # H3 625-matched packets (Univ625 vs NonUniv625)
    P_g_tr_u625 = build_packets_from_cm(cm_g_train, idx_h3_univ, scales_g_union[idx_h3_univ])
    P_g_dv_u625 = build_packets_from_cm(cm_g_dev, idx_h3_univ, scales_g_union[idx_h3_univ])
    P_g_te_u625 = build_packets_from_cm(cm_g_test, idx_h3_univ, scales_g_union[idx_h3_univ])
    P_l_dv_u625 = build_packets_from_cm(cm_l_dev, idx_h3_univ, scales_l_union[idx_h3_univ])
    P_l_te_u625 = build_packets_from_cm(cm_l_test, idx_h3_univ, scales_l_union[idx_h3_univ])

    P_g_tr_nu625 = build_packets_from_cm(cm_g_train, idx_h3_nonuniv, scales_g_union[idx_h3_nonuniv])
    P_g_dv_nu625 = build_packets_from_cm(cm_g_dev, idx_h3_nonuniv, scales_g_union[idx_h3_nonuniv])
    P_g_te_nu625 = build_packets_from_cm(cm_g_test, idx_h3_nonuniv, scales_g_union[idx_h3_nonuniv])
    P_l_dv_nu625 = build_packets_from_cm(cm_l_dev, idx_h3_nonuniv, scales_l_union[idx_h3_nonuniv])
    P_l_te_nu625 = build_packets_from_cm(cm_l_test, idx_h3_nonuniv, scales_l_union[idx_h3_nonuniv])

    del cm_g_train, cm_g_dev, cm_g_test, cm_l_dev, cm_l_test, cm_g_valcal, cm_l_valcal
    gc.collect()

    # PREFLIGHT PACKET CORRESPONDENCE GATE (BEFORE TRAINING QWEN!)
    gate_univ = packet_correspondence_metrics(P_g_dv_univ, P_l_dv_univ, dev_items)
    gate_u625 = packet_correspondence_metrics(P_g_dv_u625, P_l_dv_u625, dev_items)
    gate_nu625 = packet_correspondence_metrics(P_g_dv_nu625, P_l_dv_nu625, dev_items)
    preflight = {
        "upstream_refit_verify": refit_verify,
        "ridge_lam": ridge_mp["lam"],
        "scales_gemma_meta": scales_g_meta,
        "scales_llama_meta": scales_l_meta,
        "dev_gate_Q_Universal": gate_univ,
        "dev_gate_H3_Univ625": gate_u625,
        "dev_gate_H3_NonUniv625": gate_nu625,
    }
    json.dump(preflight, open(res_dir / "preflight_gate.json", "w"), indent=2)
    print("\n[PREFLIGHT GATE — Q_Universal (dev, n=200)]:", flush=True)
    print(json.dumps(gate_univ, indent=2), flush=True)
    print(f"[PREFLIGHT H3 check] Univ625 cos={gate_u625['same_slot_cosine_mean']:.4f} (adv {gate_u625['cosine_advantage']['mean']:+.4f}) "
          f"vs NonUniv625 cos={gate_nu625['same_slot_cosine_mean']:.4f} (adv {gate_nu625['cosine_advantage']['mean']:+.4f})", flush=True)

    if not gate_univ["gate_pass"]:
        print("HARD STOP: Preflight Packet Correspondence Gate FAILED! Stopping before Qwen training.", flush=True)
        return

    # ===================================================================== LOCK SN-H5 CLUSTERS & CASES (BEFORE QWEN!)
    concept_clusters = {}
    for cname in probe_names:
        s0, s1, s2 = probe_slices[cname]
        scored = []
        for loc_j in range(len(q_univ_ids)):
            gp, gn = probe_g[s0:s1, loc_j], probe_g[s1:s2, loc_j]
            lp, ln = probe_l[s0:s1, loc_j], probe_l[s1:s2, loc_j]
            if float(lp.mean()) <= 0.0 or float(gp.mean()) <= 0.0:
                continue
            auc_g = compute_auroc(gp, gn)
            auc_l = compute_auroc(lp, ln)
            gap_l = float(lp.mean() - ln.mean())
            if auc_g >= 0.85 and auc_l >= 0.85 and gap_l > 0.0:
                # Combined specificity score: min AUROC + normalized mean gap
                score = min(auc_g, auc_l) + 0.001 * (gap_l / (float(lp.std()) + 1.0))
                scored.append({
                    "local_idx": int(loc_j),
                    "fid": int(q_univ_ids[loc_j]),
                    "auroc_gemma": auc_g,
                    "auroc_llama": auc_l,
                    "gap_llama": gap_l,
                    "score": score,
                })
        scored.sort(key=lambda x: (-x["auroc_llama"], -x["auroc_gemma"], -x["gap_llama"]))
        top5 = scored[:5]
        full_cluster = scored[:20]
        concept_clusters[cname] = {
            "description": CONCEPT_PROBES[cname]["description"],
            "n_verified": len(scored),
            "top5": top5,
            "full_cluster": full_cluster,
        }
        print(f"[SN-H5 cluster] {cname}: n_verified={len(scored)}, top5 fids={[x['fid'] for x in top5]}", flush=True)

    json.dump(concept_clusters, open(res_dir / "h5_concept_clusters.json", "w"), indent=2)

    # Select n=80 held-out Llama test cases strictly by Llama packet cluster mass (ZERO peeking at Qwen!)
    # Balance across concepts with non-empty verified clusters (up to ~14 per concept, filling to 80 total)
    candidate_cases = []
    for cname in probe_names:
        cl = concept_clusters[cname]["full_cluster"]
        t5 = concept_clusters[cname]["top5"]
        if len(t5) < 3:
            continue
        cl_loc = [x["local_idx"] for x in cl]
        t5_loc = [x["local_idx"] for x in t5]
        # Score each test passage by total Llama packet mass in full_cluster (requiring >=2 active entries in top5)
        per_doc = []
        for ti in range(len(test_items)):
            pkt = P_l_te_univ[ti]  # (8, 4298)
            mass_cl = float(pkt[:, cl_loc].sum())
            nnz_t5 = int((pkt[:, t5_loc] > 0.0).sum())
            nnz_cl = int((pkt[:, cl_loc] > 0.0).sum())
            if nnz_t5 >= 1 and nnz_cl >= 2 and mass_cl > 0.5:
                per_doc.append((mass_cl, nnz_cl, nnz_t5, ti))
        per_doc.sort(reverse=True)
        for rank, (mass_cl, nnz_cl, nnz_t5, ti) in enumerate(per_doc[:25]):
            candidate_cases.append({
                "concept": cname,
                "rank_in_concept": rank,
                "test_idx": ti,
                "item_id": test_items[ti]["id"],
                "domain": test_items[ti]["domain"],
                "cluster_mass": mass_cl,
                "nnz_cluster": nnz_cl,
                "nnz_top5": nnz_t5,
            })

    # Round-robin across concepts by rank_in_concept, max 1 concept per test_idx until 80 cases reached
    candidate_cases.sort(key=lambda x: (x["rank_in_concept"], -x["cluster_mass"]))
    h5_cases = []
    used_ti = set()
    for c in candidate_cases:
        if c["test_idx"] in used_ti:
            continue
        used_ti.add(c["test_idx"])
        h5_cases.append(c)
        if len(h5_cases) >= 80:
            break
    print(f"[SN-H5] Locked {len(h5_cases)} zero-peeking Llama surgery cases across concepts: "
          f"{dict(collections.Counter(c['concept'] for c in h5_cases))}", flush=True)

    # Save decoded packet sample for human interpretability audit (first 20 test passages)
    sample_packets = []
    for ti in range(20):
        g_slots, l_slots = [], []
        for k in range(NUM_SLOTS):
            gr = P_g_te_univ[ti, k]
            lr = P_l_te_univ[ti, k]
            gt = np.argsort(-gr)[:10]
            lt = np.argsort(-lr)[:10]
            g_slots.append([(int(q_univ_ids[j]), round(float(gr[j]), 3)) for j in gt if gr[j] > 0])
            l_slots.append([(int(q_univ_ids[j]), round(float(lr[j]), 3)) for j in lt if lr[j] > 0])
        sample_packets.append({
            "id": test_items[ti]["id"],
            "domain": test_items[ti]["domain"],
            "passage_preview": test_items[ti]["passage"][:220],
            "gold_summary": test_items[ti]["summary"],
            "gemma_top10_per_slot": g_slots,
            "llama_top10_per_slot": l_slots,
        })
    json.dump(sample_packets, open(res_dir / "sample_decoded_packets.json", "w"), indent=2)

    # ===================================================================== STAGE 3: FROZEN QWEN2.5-7B-INSTRUCT
    print(f"\n[stage3] Loading frozen {QWEN_REPO}...", flush=True)
    t3 = time.time()
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_REPO)
    qwen = AutoModelForCausalLM.from_pretrained(QWEN_REPO, torch_dtype=torch.bfloat16, device_map="auto")
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)

    dev = next(qwen.parameters()).device
    qwen_embed = qwen.get_input_embeddings()
    d_model = qwen.config.hidden_size
    embed_rms = float(qwen_embed.weight.detach().float().pow(2).mean().sqrt().item())
    print(f"[stage3] Qwen loaded ({time.time()-t3:.1f}s) | d_model={d_model}, embed_rms={embed_rms:.5f}", flush=True)

    prefix_ids, suffix_ids, eos_id = build_qwen_prompt_parts(qwen_tok)
    pad_id = qwen_tok.eos_token_id
    with torch.no_grad():
        prefix_emb = qwen_embed(torch.tensor(prefix_ids, dtype=torch.long, device=dev)).detach()
        suffix_emb = qwen_embed(torch.tensor(suffix_ids, dtype=torch.long, device=dev)).detach()

    train_targs = tokenize_targets(train_items, qwen_tok, eos_id)
    dev_targs = tokenize_targets(dev_items, qwen_tok, eos_id)
    test_targs = tokenize_targets(test_items, qwen_tok, eos_id)

    # Prepare exact 8-token text inputs (First8 & Keywords8, IDF fit strictly on train!)
    idf, def_idf = fit_tfidf_idf([x["passage"] for x in train_items])
    first8_tr = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "first8") for x in train_items], dtype=np.int64)
    first8_dv = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "first8") for x in dev_items], dtype=np.int64)
    first8_te = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "first8") for x in test_items], dtype=np.int64)

    kw8_tr = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "keywords8") for x in train_items], dtype=np.int64)
    kw8_dv = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "keywords8") for x in dev_items], dtype=np.int64)
    kw8_te = np.array([extract_8_text_token_ids(x["passage"], qwen_tok, idf, def_idf, "keywords8") for x in test_items], dtype=np.int64)

    # 1. Train Main Reader Adapter (Q_Universal 4,298, strictly on Gemma!)
    ad_main = SparseReaderAdapter(len(q_univ_ids), d_model=d_model, hidden=1536, init_rms=embed_rms)
    ad_main, best_dev_main = train_adapter(
        ad_main, qwen, qwen_embed, prefix_emb, suffix_emb,
        P_g_tr_univ, train_targs, P_g_dv_univ, dev_targs, pad_id,
        is_sparse=True, epochs=args.epochs, bs=args.bs, lr=3e-4, seed=args.seed, tag="Main_QUniv_4298",
    )

    # 2. Train Fair Adapted 8-Token Text Controls (First8 & Keywords8)
    ad_first8 = Text8ResidualAdapter(d_model=d_model, hidden=1536)
    ad_first8, best_dev_f8 = train_adapter(
        ad_first8, qwen, qwen_embed, prefix_emb, suffix_emb,
        first8_tr, train_targs, first8_dv, dev_targs, pad_id,
        is_sparse=False, epochs=args.epochs, bs=args.bs, lr=3e-4, seed=args.seed, tag="A2_First8_adapted",
    )
    ad_kw8 = Text8ResidualAdapter(d_model=d_model, hidden=1536)
    ad_kw8, best_dev_kw8 = train_adapter(
        ad_kw8, qwen, qwen_embed, prefix_emb, suffix_emb,
        kw8_tr, train_targs, kw8_dv, dev_targs, pad_id,
        is_sparse=False, epochs=args.epochs, bs=args.bs, lr=3e-4, seed=args.seed, tag="A2_Keywords8_adapted",
    )

    # 3. Train 2x2 H3 Matched Readers (Univ625 & NonUniv625, strictly on Gemma!)
    ad_u625 = SparseReaderAdapter(len(h3_univ_ids), d_model=d_model, hidden=1536, init_rms=embed_rms)
    ad_u625, best_dev_u625 = train_adapter(
        ad_u625, qwen, qwen_embed, prefix_emb, suffix_emb,
        P_g_tr_u625, train_targs, P_g_dv_u625, dev_targs, pad_id,
        is_sparse=True, epochs=args.epochs, bs=args.bs, lr=3e-4, seed=args.seed, tag="H3_Univ625",
    )
    ad_nu625 = SparseReaderAdapter(len(h3_nonuniv_ids), d_model=d_model, hidden=1536, init_rms=embed_rms)
    ad_nu625, best_dev_nu625 = train_adapter(
        ad_nu625, qwen, qwen_embed, prefix_emb, suffix_emb,
        P_g_tr_nu625, train_targs, P_g_dv_nu625, dev_targs, pad_id,
        is_sparse=True, epochs=args.epochs, bs=args.bs, lr=3e-4, seed=args.seed, tag="H3_NonUniv625",
    )

    # ===================================================================== STAGE 4: HELD-OUT EVALUATION (n=300)
    print(f"\n[stage4] Evaluating ALL arms on strictly held-out test set (n={len(test_items)})...", flush=True)
    n_te = len(test_items)
    derang = [make_domain_length_derangement(test_items, seed=sd) for sd in (101, 202, 303)]

    def make_sparse_slot_fn(adapter, arr):
        def fn(i, j):
            return adapter(torch.as_tensor(arr[i:j], dtype=torch.float32, device=dev))
        return fn

    def make_text_slot_fn(arr, adapter=None):
        def fn(i, j):
            e = qwen_embed(torch.as_tensor(arr[i:j], dtype=torch.long, device=dev))
            return e if adapter is None else adapter(e.float())
        return fn

    def eval_shuf_3seeds(adapter, arr):
        nll_list = [
            evaluate_nll_per_item(
                qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id,
                make_sparse_slot_fn(adapter, arr[p]), n_te, bs=16,
            )
            for p in derang
        ]
        return np.mean(nll_list, axis=0)

    nlls = {}
    nlls["A0_NoContext"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, lambda i, j: None, n_te, bs=16,
    )
    zeros_main = np.zeros_like(P_g_te_univ)
    nlls["A0_ZeroPacket"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_slot_fn(ad_main, zeros_main), n_te, bs=16,
    )
    nlls["A1_Shuffled_Gemma"] = eval_shuf_3seeds(ad_main, P_g_te_univ)
    nlls["A1_Shuffled_Llama"] = eval_shuf_3seeds(ad_main, P_l_te_univ)
    nlls["A2_First8_raw"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_text_slot_fn(first8_te, None), n_te, bs=16,
    )
    nlls["A2_First8_adapted"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_text_slot_fn(first8_te, ad_first8), n_te, bs=16,
    )
    nlls["A2_Keywords8_raw"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_text_slot_fn(kw8_te, None), n_te, bs=16,
    )
    nlls["A2_Keywords8_adapted"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_text_slot_fn(kw8_te, ad_kw8), n_te, bs=16,
    )
    nlls["A3_Gemma_SameSender"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_slot_fn(ad_main, P_g_te_univ), n_te, bs=16,
    )
    nlls["A4_Llama_ZeroShot"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_slot_fn(ad_main, P_l_te_univ), n_te, bs=16,
    )

    # H3 2x2 cells + sender-and-mask-matched shuffles
    nlls["H3_Gemma_Univ625"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_slot_fn(ad_u625, P_g_te_u625), n_te, bs=16,
    )
    nlls["H3_ShufGemma_Univ625"] = eval_shuf_3seeds(ad_u625, P_g_te_u625)
    nlls["H3_Llama_Univ625"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_slot_fn(ad_u625, P_l_te_u625), n_te, bs=16,
    )
    nlls["H3_ShufLlama_Univ625"] = eval_shuf_3seeds(ad_u625, P_l_te_u625)

    nlls["H3_Gemma_NonUniv625"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_slot_fn(ad_nu625, P_g_te_nu625), n_te, bs=16,
    )
    nlls["H3_ShufGemma_NonUniv625"] = eval_shuf_3seeds(ad_nu625, P_g_te_nu625)
    nlls["H3_Llama_NonUniv625"] = evaluate_nll_per_item(
        qwen, qwen_embed, prefix_emb, suffix_emb, test_targs, pad_id, make_sparse_slot_fn(ad_nu625, P_l_te_nu625), n_te, bs=16,
    )
    nlls["H3_ShufLlama_NonUniv625"] = eval_shuf_3seeds(ad_nu625, P_l_te_nu625)

    print("\n=== TEST NLL SUMMARY (n=300, lower is better) ===", flush=True)
    for k, v in nlls.items():
        print(f"  {k:28s}: {v.mean():.4f} nats", flush=True)

    # Compute exact paired bootstrap NLL contrasts
    gemma_lift = nlls["A1_Shuffled_Gemma"] - nlls["A3_Gemma_SameSender"]
    llama_lift = nlls["A1_Shuffled_Llama"] - nlls["A4_Llama_ZeroShot"]
    u625_g_lift = nlls["H3_ShufGemma_Univ625"] - nlls["H3_Gemma_Univ625"]
    u625_l_lift = nlls["H3_ShufLlama_Univ625"] - nlls["H3_Llama_Univ625"]
    nu625_g_lift = nlls["H3_ShufGemma_NonUniv625"] - nlls["H3_Gemma_NonUniv625"]
    nu625_l_lift = nlls["H3_ShufLlama_NonUniv625"] - nlls["H3_Llama_NonUniv625"]
    h3_interaction = (nu625_g_lift - nu625_l_lift) - (u625_g_lift - u625_l_lift)

    nll_stats = {
        "means": {k: float(v.mean()) for k, v in nlls.items()},
        "per_item": {k: [round(float(x), 5) for x in v] for k, v in nlls.items()},
        "SN_H1_gemma_lift_vs_shuf": paired_bootstrap(gemma_lift),
        "SN_H2_llama_lift_vs_shuf": paired_bootstrap(llama_lift),
        "SN_H2_retention_ratio": float(llama_lift.mean() / max(1e-8, gemma_lift.mean())),
        "SN_H2_retention_margin_60pct": paired_bootstrap(llama_lift - 0.60 * gemma_lift),
        "SN_H3_u625_gemma_lift": paired_bootstrap(u625_g_lift),
        "SN_H3_u625_llama_lift": paired_bootstrap(u625_l_lift),
        "SN_H3_nu625_gemma_lift": paired_bootstrap(nu625_g_lift),
        "SN_H3_nu625_llama_lift": paired_bootstrap(nu625_l_lift),
        "SN_H3_interaction_penalty": paired_bootstrap(h3_interaction),
        "SN_H3_direct_llama_u_minus_nu": paired_bootstrap(u625_l_lift - nu625_l_lift),
        "SN_H4_llama_vs_first8_raw": paired_bootstrap(nlls["A2_First8_raw"] - nlls["A4_Llama_ZeroShot"]),
        "SN_H4_llama_vs_first8_adapted": paired_bootstrap(nlls["A2_First8_adapted"] - nlls["A4_Llama_ZeroShot"]),
        "SN_H4_llama_vs_kw8_raw": paired_bootstrap(nlls["A2_Keywords8_raw"] - nlls["A4_Llama_ZeroShot"]),
        "SN_H4_llama_vs_kw8_adapted": paired_bootstrap(nlls["A2_Keywords8_adapted"] - nlls["A4_Llama_ZeroShot"]),
    }
    json.dump(nll_stats, open(res_dir / "summary_metrics.json", "w"), indent=2)
    print(f"\n[KEY NLL LIFTS] Gemma={gemma_lift.mean():+.4f} | Llama={llama_lift.mean():+.4f} "
          f"(retention={nll_stats['SN_H2_retention_ratio']*100:.1f}%) | "
          f"H3 interaction={h3_interaction.mean():+.4f} (p={nll_stats['SN_H3_interaction_penalty']['p_two']:.4g})", flush=True)

    # Batched greedy generations for all arms (derangement 0 for shuffled arms)
    print("\n[stage4] Generating blinded summaries for all arms (n=300 each)...", flush=True)
    gen_specs = {
        "A0_NoContext": lambda i, j: None,
        "A1_Shuffled_Gemma": make_sparse_slot_fn(ad_main, P_g_te_univ[derang[0]]),
        "A1_Shuffled_Llama": make_sparse_slot_fn(ad_main, P_l_te_univ[derang[0]]),
        "A2_First8_raw": make_text_slot_fn(first8_te, None),
        "A2_First8_adapted": make_text_slot_fn(first8_te, ad_first8),
        "A2_Keywords8_raw": make_text_slot_fn(kw8_te, None),
        "A2_Keywords8_adapted": make_text_slot_fn(kw8_te, ad_kw8),
        "A3_Gemma_SameSender": make_sparse_slot_fn(ad_main, P_g_te_univ),
        "A4_Llama_ZeroShot": make_sparse_slot_fn(ad_main, P_l_te_univ),
        "H3_Gemma_Univ625": make_sparse_slot_fn(ad_u625, P_g_te_u625),
        "H3_ShufGemma_Univ625": make_sparse_slot_fn(ad_u625, P_g_te_u625[derang[0]]),
        "H3_Llama_Univ625": make_sparse_slot_fn(ad_u625, P_l_te_u625),
        "H3_ShufLlama_Univ625": make_sparse_slot_fn(ad_u625, P_l_te_u625[derang[0]]),
        "H3_Gemma_NonUniv625": make_sparse_slot_fn(ad_nu625, P_g_te_nu625),
        "H3_ShufGemma_NonUniv625": make_sparse_slot_fn(ad_nu625, P_g_te_nu625[derang[0]]),
        "H3_Llama_NonUniv625": make_sparse_slot_fn(ad_nu625, P_l_te_nu625),
        "H3_ShufLlama_NonUniv625": make_sparse_slot_fn(ad_nu625, P_l_te_nu625[derang[0]]),
    }
    all_gens = {}
    for arm_name, sfn in gen_specs.items():
        tg = time.time()
        all_gens[arm_name] = generate_summaries(
            qwen, qwen_tok, prefix_emb, suffix_emb, eos_id, sfn, n_te, bs=32, max_new_tokens=72,
        )
        print(f"  [gen] {arm_name:26s} done in {time.time()-tg:.1f}s | ex0: {all_gens[arm_name][0][:90]!r}", flush=True)

    # Save test generations + metadata
    gen_records = []
    for i, it in enumerate(test_items):
        rec = {
            "idx": i,
            "id": it["id"],
            "domain": it["domain"],
            "passage": it["passage"],
            "gold_summary": it["summary"],
            "first8_text": qwen_tok.decode(first8_te[i].tolist()),
            "keywords8_text": qwen_tok.decode(kw8_te[i].tolist()),
            "outputs": {arm: all_gens[arm][i] for arm in all_gens},
        }
        gen_records.append(rec)
    json.dump(gen_records, open(res_dir / "test_generations.json", "w"), ensure_ascii=False)

    # ===================================================================== STAGE 5: SN-H5 CONCEPT SURGERY (n=80)
    print(f"\n[stage5] Running SN-H5 non-circular mid-flight concept surgery (n={len(h5_cases)})...", flush=True)
    prev_vec = np.array([masks["q_universal_prev_nat"][str(int(fid))] for fid in q_univ_ids], dtype=np.float64)
    rng_h5 = random.Random(args.seed + 77)

    pk_uned = np.zeros((len(h5_cases), NUM_SLOTS, len(q_univ_ids)), dtype=np.float32)
    pk_t5 = np.zeros_like(pk_uned)
    pk_rt5 = np.zeros_like(pk_uned)
    pk_cl = np.zeros_like(pk_uned)
    pk_rcl = np.zeros_like(pk_uned)

    for ci, case in enumerate(h5_cases):
        ti = case["test_idx"]
        cname = case["concept"]
        pkt = P_l_te_univ[ti]
        t5_loc = [x["local_idx"] for x in concept_clusters[cname]["top5"]]
        cl_loc = [x["local_idx"] for x in concept_clusters[cname]["full_cluster"]]
        abl_t5, abl_rt5, n_t5 = build_matched_random_ablation(pkt, t5_loc, prev_vec, rng_h5)
        abl_cl, abl_rcl, n_cl = build_matched_random_ablation(pkt, cl_loc, prev_vec, rng_h5)
        pk_uned[ci] = pkt
        pk_t5[ci] = abl_t5
        pk_rt5[ci] = abl_rt5
        pk_cl[ci] = abl_cl
        pk_rcl[ci] = abl_rcl
        case["n_entries_removed_top5"] = int(n_t5)
        case["n_entries_removed_cluster"] = int(n_cl)
        case["concept_description"] = concept_clusters[cname]["description"]

    surg_arms = {
        "unedited": pk_uned,
        "top5_ablated": pk_t5,
        "random_top5_ablated": pk_rt5,
        "cluster_ablated": pk_cl,
        "random_cluster_ablated": pk_rcl,
    }
    surg_gens = {}
    for sname, arr in surg_arms.items():
        surg_gens[sname] = generate_summaries(
            qwen, qwen_tok, prefix_emb, suffix_emb, eos_id,
            make_sparse_slot_fn(ad_main, arr), len(h5_cases), bs=32, max_new_tokens=72,
        )
        print(f"  [surgery] {sname:24s} ex0: {surg_gens[sname][0][:90]!r}", flush=True)

    surg_records = []
    for ci, case in enumerate(h5_cases):
        ti = case["test_idx"]
        rec = dict(case)
        rec["passage"] = test_items[ti]["passage"]
        rec["gold_summary"] = test_items[ti]["summary"]
        rec["outputs"] = {sname: surg_gens[sname][ci] for sname in surg_gens}
        surg_records.append(rec)
    json.dump(surg_records, open(res_dir / "surgery_generations.json", "w"), ensure_ascii=False)

    print(f"\n[DONE] SparseNeuralese v0.2 GPU run finished in {(time.time()-t_global)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
