"""Q4 — prompt-template ablation. Does the bare-word regime invalidate everything?

Ranjan (*SEM 2026, "One Word Is Not Enough") shows that on 7 text embedders -- explicitly
including text-embedding-3-large and Qwen3-Embedding-8B -- embedding an ISOLATED WORD can
be near-degenerate (rho ~ 0 on SimLex-999), and that a simple prompt template ("meaning: w",
"Represent the semantic concept: w") recovers up to +0.73.

Every measurement in this repo so far used bare words. So before interpreting any of it,
we have to know whether the geometry we reported is an artefact of the degenerate regime.

For each (model, template) we recompute:
  cos_opposite   cos(v_north, v_south)      geometry: should be negative for real directions
  months_cyc     closure_gain(months)       does the year wrap around
  compass_cyc    closure_gain(compass)
  anisotropy     mean off-diagonal cosine over the 20 words  (degeneracy proxy)
  spread         1 - mean cos                     (how much the space separates things)

If a template moves these numbers a lot, the bare-word results are not safe to report.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

KEY = os.environ["OPENROUTER_API_KEY"]
BASE = "https://openrouter.ai/api/v1"
HEAD = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

MODELS = ["openai/text-embedding-3-small", "openai/text-embedding-3-large",
          "qwen/qwen3-embedding-8b", "baai/bge-m3",
          "cohere/embed-v4.0", "google/gemini-embedding-001"]

TEMPLATES = {
    "bare":        "{}",
    "concept_of":  "the concept of {}",
    "meaning":     "meaning: {}",
    "repsem":      "Represent the semantic concept: {}",
}

COMPASS = ["north", "northeast", "east", "southeast",
           "south", "southwest", "west", "northwest"]
MONTHS = ["january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december"]
OPP = [("north", "south"), ("east", "west"),
       ("northeast", "southwest"), ("southeast", "northwest")]


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def embed(model: str, texts: list[str], batch: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        for attempt in range(4):
            try:
                r = requests.post(f"{BASE}/embeddings", headers=HEAD,
                                  json={"model": model, "input": texts[i:i + batch]},
                                  timeout=120)
                if r.status_code == 200:
                    out.extend(x["embedding"] for x in
                               sorted(r.json()["data"], key=lambda x: x["index"]))
                    break
                time.sleep(1.2)
            except Exception:  # noqa: BLE001
                time.sleep(1.2)
        else:
            raise RuntimeError(f"{model} batch {i} failed")
    return np.array(out, dtype=np.float64)


def closure_gain(V: np.ndarray) -> float:
    S = unit(V) @ unit(V).T
    N = len(S)
    return float(S[0, N - 1] - np.mean([S[i, i + 1] for i in range(N - 1)]))


def main() -> None:
    res: dict = {}
    print(f"{'model':<26}{'template':<12}{'cos_opp':>9}{'months':>9}{'compass':>9}"
          f"{'aniso':>8}{'spread':>8}")
    print("-" * 82)
    for m in MODELS:
        res[m] = {}
        for tname, tpl in TEMPLATES.items():
            try:
                Vc = embed(m, [tpl.format(w) for w in COMPASS])
                Vm = embed(m, [tpl.format(w) for w in MONTHS])
            except Exception as e:  # noqa: BLE001
                print(f"{m:<26}{tname:<12} FAILED {str(e)[:30]}")
                continue
            idx = {w: i for i, w in enumerate(COMPASS)}
            cs = [float(unit(Vc[idx[a]]) @ unit(Vc[idx[b]])) for a, b in OPP]
            allv = np.vstack([Vc, Vm])
            S = unit(allv) @ unit(allv).T
            N = len(S)
            off = S[~np.eye(N, dtype=bool)]
            r = {"cos_opposite": float(np.mean(cs)),
                 "months_cyc": closure_gain(Vm),
                 "compass_cyc": closure_gain(Vc),
                 "anisotropy": float(off.mean()),
                 "spread": float(1 - off.mean())}
            res[m][tname] = r
            print(f"{m.split('/')[1][:24]:<26}{tname:<12}{r['cos_opposite']:>9.3f}"
                  f"{r['months_cyc']:>9.3f}{r['compass_cyc']:>9.3f}"
                  f"{r['anisotropy']:>8.3f}{r['spread']:>8.3f}")
        print()
    OUT.joinpath("q4_templates.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # ---------------- does the template change the qualitative verdict?
    print("=" * 82)
    print("DOES THE TEMPLATE FLIP THE VERDICTS?   (bare vs mean of the 3 templates)")
    print("=" * 82)
    print(f"{'model':<26}{'cos_opp bare':>13}{'templated':>11}{'months b/t':>14}"
          f"{'compass b/t':>14}")
    flips = 0
    for m in res:
        b = res[m].get("bare")
        if not b:
            continue
        others = [res[m][k] for k in TEMPLATES if k != "bare" and k in res[m]]
        t = {k: float(np.mean([o[k] for o in others])) for k in b}
        mb_pos = b["months_cyc"] > 0
        mt_pos = t["months_cyc"] > 0
        cb_pos = b["compass_cyc"] > 0
        ct_pos = t["compass_cyc"] > 0
        flips += int(mb_pos != mt_pos) + int(cb_pos != ct_pos)
        print(f"{m.split('/')[1][:24]:<26}{b['cos_opposite']:>13.3f}{t['cos_opposite']:>11.3f}"
              f"{b['months_cyc']:>7.3f}/{t['months_cyc']:<6.3f}"
              f"{b['compass_cyc']:>7.3f}/{t['compass_cyc']:<6.3f}")
    print(f"\nsign flips between bare and templated: {flips}")


if __name__ == "__main__":
    main()
