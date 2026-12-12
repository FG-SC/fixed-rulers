"""Q1 — the spectrum test, on a palatable POC battery (shapes, directions, colours).

Three observables, all computed from embeddings only, all comparable across providers
because none of them depends on the embedding dimension:

  1. SPECTRUM   s_k = ||F_k||^2 where F = W(X - mean X), W = DFT (cyclic) or DCT-II (chain).
                Tests: does the domain's algebraic type put power in the mode it predicts?

  2. DIMENSION  after centring, the eigenvalue spectrum of the concept set.
                var2_share = (l1+l2)/sum(l)   -> how much of the domain is 2-dimensional
                axis_ratio = l2/l1           -> ~1 means a CIRCLE, ~0 means a LINE
                This is the palatable one: a circle has two equal radii, a line has one.

  3. ORDER      circular correlation between the angle on the PC1-PC2 plane and the
                domain's own index. Tests that the points sit on the circle IN THE RIGHT
                ORDER, not merely spread over a disk.

Both nulls are kept from the earlier run:
  * random-subset null  — 300 random N-subsets of a WordNet noun pool (is the WORD SET special?)
  * permutation control — same words, shuffled order      (is the ARRANGEMENT special?)
The permutation control is the decisive one: it is the only one that can tell
"the model knows the group" from "these words are semantically tight".
"""
from __future__ import annotations

import itertools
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

# ------------------------------------------------------------------ battery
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

# kind: cyclic -> DFT, expect a circle ; chain -> DCT, expect a line
DOMAINS: dict[str, tuple[list[str], str, str]] = {
    # ---- cyclic groups (predict: circle, mode k=1, var2~high, axis_ratio~1)
    "arrows_Z4":        (ARROWS,   "cyclic", "directions on a compass rose"),
    "compass_Z8":       (COMPASS,  "cyclic", "8 compass points"),
    "hue_Z8":           (HUE,      "cyclic", "colours around the wheel"),
    "weekdays_Z7":      (WEEKDAYS, "cyclic", "days of the week"),
    "months_Z12":       (MONTHS,   "cyclic", "months of the year"),
    # ---- chains, NOT groups (predict: line, DCT low-pass, axis_ratio~0)
    "polygons_chain6":  (POLYGONS, "chain",  "triangle -> octagon: more sides, ordered"),
    "intensity_chain5": (INTENSITY,"chain",  "0..4 intensity scale"),
    "sizes_chain5":     (SIZES,    "chain",  "tiny -> huge"),
    # ---- controls (predict: nothing)
    "planets_ord7":     (PLANETS,  "cyclic", "CONTROL: ordered but NOT cyclic"),
    "seasons_Z4":       (SEASONS,  "cyclic", "CONTROL/edge: N too small?"),
    "digits_Z10":       (DIGITS,   "cyclic", "EXPLORATORY: mod-10 is a group, usage is a line"),
}


# ------------------------------------------------------------------ stats
def circle_stats(V: np.ndarray) -> dict:
    """Dimension + shape + order of the concept set, in a rotation-invariant way."""
    X = V - V.mean(axis=0, keepdims=True)
    # singular values of the centred concept matrix == sqrt of covariance eigenvalues
    s = np.linalg.svd(X, compute_uv=False) ** 2
    s = s / s.sum()
    var2 = float(s[0] + s[1])
    axis = float(s[1] / s[0]) if s[0] > 0 else 0.0

    # 2-D coordinates on the top plane
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Y = X @ Vt[:2].T
    theta = np.arctan2(Y[:, 1], Y[:, 0])
    N = len(theta)
    expected = 2 * np.pi * np.arange(N) / N
    rho = circular_corr(theta, expected)
    return {"var2_share": round(var2, 4), "axis_ratio": round(axis, 4),
            "circ_corr": round(float(rho), 4), "theta": theta}


def circular_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Fisher-Lee circular correlation. 1 = same circular order, 0 = unrelated."""
    a = a - np.angle(np.mean(np.exp(1j * a)))
    b = b - np.angle(np.mean(np.exp(1j * b)))
    num = (np.sin(a) * np.sin(b)).sum()
    den = np.sqrt((np.sin(a) ** 2).sum() * (np.sin(b) ** 2).sum())
    return num / den if den > 0 else 0.0


def spectrum(V: np.ndarray, kind: str) -> np.ndarray:
    X = V - V.mean(axis=0, keepdims=True)
    if kind == "cyclic":
        p = (np.abs(np.fft.fft(X, axis=0)) ** 2).sum(axis=1)
    else:
        p = (dct(X, type=2, axis=0, norm="ortho") ** 2).sum(axis=1)
    p = p[1:]
    return p / p.sum() if p.sum() > 0 else p


def perm_control(V: np.ndarray, kind: str, stat: str, n_perm: int = 300,
                 seed: int = 7) -> dict:
    N = len(V)
    if stat == "circ_corr":
        obs = circle_stats(V)["circ_corr"]
    else:  # max spectral share
        obs = float(spectrum(V, kind).max())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_perm):
        Vp = V[rng.permutation(N)]
        vals.append(circle_stats(Vp)["circ_corr"] if stat == "circ_corr"
                    else float(spectrum(Vp, kind).max()))
    vals = np.array(vals)
    p = float((1 + (vals >= obs).sum()) / (1 + n_perm))
    return {"obs": round(float(obs), 4), "perm_mean": round(float(vals.mean()), 4),
            "perm_p": round(p, 4)}


# ------------------------------------------------------------------ io
def embed(model: str, texts: list[str], batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(f"{BASE}/embeddings", headers=HEAD,
                          json={"model": model, "input": texts[i:i + batch]}, timeout=180)
        r.raise_for_status()
        d = sorted(r.json()["data"], key=lambda x: x["index"])
        out.extend(x["embedding"] for x in d)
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


# ------------------------------------------------------------------ main
def main() -> None:
    pool = wordnet_pool()
    print(f"null pool: {len(pool)} WordNet nouns\n")
    results: dict = {"pool_size": len(pool), "providers": {}}

    for model in PROVIDERS:
        print(f"=== {model}")
        vec_pool = embed(model, pool)
        d = vec_pool.shape[1]
        rec = {"dim": d, "domains": {}}
        for name, (items, kind, note) in DOMAINS.items():
            V = embed(model, items)
            cs = circle_stats(V)
            sp = spectrum(V, kind)
            rng = np.random.default_rng(12345)
            null_var2, null_axis, null_corr, null_topshare = [], [], [], []
            for _ in range(300):
                idx = rng.choice(len(pool), len(items), replace=False)
                Vn = vec_pool[idx]
                c = circle_stats(Vn)
                null_var2.append(c["var2_share"])
                null_axis.append(c["axis_ratio"])
                null_corr.append(c["circ_corr"])
                null_topshare.append(float(spectrum(Vn, kind).max()))
            pm_corr = perm_control(V, kind, "circ_corr")
            pm_spec = perm_control(V, kind, "spec")

            rec["domains"][name] = {
                "items": items, "kind": kind, "note": note,
                "var2_share": cs["var2_share"],
                "axis_ratio": cs["axis_ratio"],
                "circ_corr": cs["circ_corr"],
                "spectrum": [round(float(x), 4) for x in sp],
                "null_var2": round(float(np.mean(null_var2)), 4),
                "null_axis": round(float(np.mean(null_axis)), 4),
                "null_circ_corr": round(float(np.mean(null_corr)), 4),
                "null_top_share": round(float(np.mean(null_topshare)), 4),
                "perm_circ_p": pm_corr["perm_p"],
                "perm_spec_p": pm_spec["perm_p"],
            }
            r = rec["domains"][name]
            print(f"   {name:<18} var2={r['var2_share']:.3f}(n{r['null_var2']:.3f}) "
                  f"axis={r['axis_ratio']:.3f}(n{r['null_axis']:.2f}) "
                  f"corr={r['circ_corr']:+.3f} p={r['perm_circ_p']:.3f} "
                  f"| spec p={r['perm_spec_p']:.3f}")
        results["providers"][model] = rec
        print()

    (OUT / "q1_spectrum.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", OUT / "q1_spectrum.json")


if __name__ == "__main__":
    main()
