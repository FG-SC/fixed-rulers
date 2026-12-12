"""Q1 — circle vs line. The statistic that actually discriminates.

Why the previous two statistics failed (kept here as a documented negative result):

  * var2_share / axis_ratio ("a circle has two equal radii")
      Random N-subsets of WordNet nouns already have axis_ratio ~0.89 in d=1024..4096,
      because the top singular values of a small high-dimensional sample are near-equal
      by construction. Observed values are often LOWER than the null. The statistic is
      degenerate: in high dimension a circle is the null, not the signal.

  * circ_corr (angle on the PC1-PC2 plane vs domain index)
      Collinear points collapse onto theta in {0, pi}, where sin(theta) ~ 0 and the
      Fisher-Lee denominator vanishes. Symptom: the sign flips across providers
      (+0.98, -0.95, -0.98, -0.97) on the same domain. Unusable.

The fix — the spectrum must be examined, not the point cloud.

For a CYCLIC domain (a circle), real embeddings give |F_k| = |F_{N-k}| for free, so
energy sits in the CONJUGATE PAIR (k=1 and k=N-1) with EQUAL power. That symmetric
pair IS the 2-D rotation block (Engels et al.'s "circular feature").

For an ORDERED-LINE domain (a ramp 0..N-1), the DFT has 1/k decay: energy at low k
only, with almost nothing at the conjugate partner. Symmetry ~ 0.

So:
    fund_share = (s_1 + s_{N-1}) / sum(s)        how much lives in the +- fundamental
    symmetry   = 2*min(s_1, s_{N-1}) / (s_1 + s_{N-1})   1 = circle, 0 = gradient

A circle needs BOTH high. A line has low fund_share symmetry. This separates
"the model knows the group" from "the model knows the order" -- which is exactly T2.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import requests
from scipy.fft import dct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

KEY = os.environ["OPENROUTER_API_KEY"]
BASE = "https://openrouter.ai/api/v1"
HEAD = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

PROVIDERS = [
    "openai/text-embedding-3-small",
    "openai/text-embedding-3-large",
    "qwen/qwen3-embedding-8b",
    "baai/bge-m3",
]

# ---------------------------------------------------------------- battery
ARROWS = ["arrow pointing up", "arrow pointing right",
          "arrow pointing down", "arrow pointing left"]
COMPASS = ["north", "northeast", "east", "southeast",
           "south", "southwest", "west", "northwest"]
HUE = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december"]
POLYGONS = ["triangle", "square", "pentagon", "hexagon", "heptagon", "octagon"]
INTENSITY = ["none", "slight", "moderate", "strong", "extreme"]
SIZES = ["tiny", "small", "medium", "large", "huge"]
PLANETS = ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus"]
SEASONS = ["spring", "summer", "autumn", "winter"]
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

# expected: "circle" = should behave like a group; "line" = chain; "control" = no prediction
DOMAINS: dict[str, tuple[list[str], str, str, str]] = {
    "months_Z12":       (MONTHS,   "cyclic", "circle", "months of the year"),
    "weekdays_Z7":      (WEEKDAYS, "cyclic", "circle", "days of the week"),
    "compass_Z8":       (COMPASS,  "cyclic", "circle", "8 compass points"),
    "hue_Z8":           (HUE,      "cyclic", "circle", "colour wheel (lexical, not perceptual)"),
    "arrows_Z4":        (ARROWS,   "cyclic", "circle", "4 arrow directions"),
    "polygons_chain6":  (POLYGONS, "chain",  "line",   "triangle -> octagon: more sides"),
    "sizes_chain5":     (SIZES,    "chain",  "line",   "tiny -> huge"),
    "intensity_chain5": (INTENSITY,"chain",  "line",   "0..4 intensity"),
    "digits_Z10":       (DIGITS,   "cyclic", "control","mod-10 is a group, usage is a ramp"),
    "planets_ord7":     (PLANETS,  "cyclic", "control","ordered but NOT cyclic"),
    "seasons_Z4":       (SEASONS,  "cyclic", "control","N=4: only 3 modes, low power"),
}


def power(V: np.ndarray, kind: str) -> np.ndarray:
    X = V - V.mean(axis=0, keepdims=True)
    if kind == "cyclic":
        p = (np.abs(np.fft.fft(X, axis=0)) ** 2).sum(axis=1)
    else:
        p = (dct(X, type=2, axis=0, norm="ortho") ** 2).sum(axis=1)
    p = p[1:]
    return p / p.sum() if p.sum() > 0 else p


def signatures(V: np.ndarray, kind: str) -> dict:
    s = power(V, kind)
    N = len(V)
    if kind != "cyclic" or N < 3:
        return {"fund_share": 0.0, "symmetry": 0.0, "spectrum": s}
    a, b = s[0], s[-1]                       # k=1 and k=N-1, the conjugate pair
    tot = s.sum()
    return {"fund_share": float((a + b) / tot),
            "symmetry": float(2 * min(a, b) / (a + b)) if (a + b) > 0 else 0.0,
            "spectrum": s}


def embed(model: str, texts: list[str], batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(f"{BASE}/embeddings", headers=HEAD,
                          json={"model": model, "input": texts[i:i + batch]}, timeout=180)
        r.raise_for_status()
        out.extend(x["embedding"] for x in
                   sorted(r.json()["data"], key=lambda x: x["index"]))
    return np.array(out, dtype=np.float64)


def wordnet_pool(n: int = 700, seed: int = 0) -> list[str]:
    from nltk.corpus import wordnet as wn
    lemmas = set()
    for syn in wn.all_synsets("n"):
        nm = syn.name().split(".")[0]
        if "_" in nm or not nm.isalpha() or len(nm) < 4:
            continue
        if len(syn.lemmas()) > 1 or any(ch.isupper() for ch in nm):
            continue
        lemmas.add(nm.lower())
    pool = sorted(lemmas)
    rng = np.random.default_rng(seed)
    if len(pool) > n:
        pool = [pool[i] for i in rng.choice(len(pool), n, replace=False)]
    return pool


def main() -> None:
    pool = wordnet_pool()
    print(f"null pool: {len(pool)} nouns\n")
    results: dict = {"pool_size": len(pool), "providers": {}}

    for model in PROVIDERS:
        print(f"=== {model}")
        vec_pool = embed(model, pool)
        rec = {"dim": vec_pool.shape[1], "domains": {}}
        for name, (items, kind, expect, note) in DOMAINS.items():
            V = embed(model, items)
            sg = signatures(V, kind)
            N = len(items)

            # null 1: random N-subsets of the pool (is the WORD SET special?)
            rng = np.random.default_rng(12345)
            nf = []
            for _ in range(400):
                idx = rng.choice(len(pool), N, replace=False)
                nf.append(signatures(vec_pool[idx], kind)["fund_share"])
            nf = np.array(nf)

            # null 2: same words, shuffled order (is the ARRANGEMENT special?)
            rng2 = np.random.default_rng(7)
            pf = [signatures(V[rng2.permutation(N)], kind)["fund_share"]
                  for _ in range(400)]
            pf = np.array(pf)
            p_perm = float((1 + (pf >= sg["fund_share"]).sum()) / (1 + len(pf)))
            p_null = float((1 + (nf >= sg["fund_share"]).sum()) / (1 + len(nf)))

            rec["domains"][name] = {
                "items": items, "kind": kind, "expect": expect, "note": note,
                "fund_share": round(sg["fund_share"], 4),
                "symmetry": round(sg["symmetry"], 4),
                "spectrum": [round(float(x), 4) for x in sg["spectrum"]],
                "null_fund_mean": round(float(nf.mean()), 4),
                "perm_fund_mean": round(float(pf.mean()), 4),
                "p_vs_wordset": p_null,
                "p_vs_perm": p_perm,
            }
            r = rec["domains"][name]
            flag = "OK " if r["p_vs_perm"] <= 0.05 else "   "
            print(f"  {flag}{name:<18} fund={r['fund_share']:.3f} "
                  f"sym={r['symmetry']:.3f} | null={r['null_fund_mean']:.3f} "
                  f"perm={r['perm_fund_mean']:.3f} | p_perm={r['p_vs_perm']:.3f} "
                  f"p_null={r['p_vs_wordset']:.3f}")
        results["providers"][model] = rec
        print()

    (OUT / "q1_circle.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", OUT / "q1_circle.json")


if __name__ == "__main__":
    main()
