"""Q1c — is the domain a CYCLE or a LINE? The adjacency test.

Why not the previous statistics:
  * symmetry   = 2*min(s_1,s_{N-1})/(s_1+s_{N-1}) is ALWAYS 1 for real embeddings, because
                 |F_k| = |F_{N-k}| is an identity, not an empirical fact. Tautological.
  * fund_share = (s_1+s_{N-1})/sum(s) tells you the arrangement carries structure (its
                 permutation null is excellent) but a monotone RAMP also has 1/k spectral
                 decay, so it cannot separate cyclic from linear.
  * geometry   (var2_share, axis_ratio, circ_corr) are degenerate in high dimension -- see
                 the negative result in the prior script.

The discriminating question is elementary and does not involve any spectrum at all:

        in a CYCLE, the last item is the neighbour of the first.
        December is next to January.  Sunday is next to Monday.
        In a LINE, the last item is the FARTHEST from the first.
        The octagon is not next to the triangle.  Nine is not next to zero.

So measure, on the raw similarity matrix, whether each item's nearest neighbours are
exactly its cyclic neighbours i-1 and i+1 (mod N). That is:

    cyclic_nn_share = |{i : 2NN(i) == {i-1, i+1} mod N}| / N

  perfect circle -> 1.0
  line           -> the two endpoints lose a neighbour, so <= (N-2)/N, and their
                    neighbour is the *far* end of the line
  random         -> ~2/(N-1)

The heatmap of the similarity matrix, rows/cols in domain order, IS the figure:
a circle lights up the diagonal AND the two opposite corners (the wrap-around);
a line lights up only the diagonal.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results"
VEC = ROOT / "results" / "vectors"
OUT.mkdir(exist_ok=True)
VEC.mkdir(exist_ok=True)

KEY = os.environ["OPENROUTER_API_KEY"]
BASE = "https://openrouter.ai/api/v1"
HEAD = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

PROVIDERS = [
    "openai/text-embedding-3-small",
    "openai/text-embedding-3-large",
    "qwen/qwen3-embedding-8b",
    "baai/bge-m3",
]

ARROWS = ["arrow pointing up", "arrow pointing right",
          "arrow pointing down", "arrow pointing left"]
COMPASS = ["north", "northeast", "east", "southeast",
           "south", "southwest", "west", "northwest"]
HUE = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december"]
POLYGONS = ["triangle", "square", "pentagon", "hexagon", "heptagon", "octagon"]
SIZES = ["tiny", "small", "medium", "large", "huge"]
INTENSITY = ["none", "slight", "moderate", "strong", "extreme"]
PLANETS = ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus"]
SEASONS = ["spring", "summer", "autumn", "winter"]
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

DOMAINS: dict[str, tuple[list[str], str, str]] = {
    "months_Z12":       (MONTHS,   "circle", "months of the year"),
    "weekdays_Z7":      (WEEKDAYS, "circle", "days of the week"),
    "compass_Z8":       (COMPASS,  "circle", "8 compass points"),
    "hue_Z8":           (HUE,      "circle", "colour names"),
    "arrows_Z4":        (ARROWS,   "circle", "4 arrow directions"),
    "polygons_chain6":  (POLYGONS, "line",   "triangle -> octagon"),
    "sizes_chain5":     (SIZES,    "line",   "tiny -> huge"),
    "intensity_chain5": (INTENSITY,"line",   "0..4 intensity"),
    "digits_Z10":       (DIGITS,   "line?",  "group by usage, ramp by meaning"),
    "planets_ord7":     (PLANETS,  "line",   "ordered, not cyclic"),
    "seasons_Z4":       (SEASONS,  "circle", "N=4"),
}


def embed(model: str, texts: list[str], batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(f"{BASE}/embeddings", headers=HEAD,
                          json={"model": model, "input": texts[i:i + batch]}, timeout=180)
        r.raise_for_status()
        out.extend(x["embedding"] for x in
                   sorted(r.json()["data"], key=lambda x: x["index"]))
    return np.array(out, dtype=np.float64)


def cos_sim(V: np.ndarray) -> np.ndarray:
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    return Vn @ Vn.T


def cyclic_nn(V: np.ndarray) -> dict:
    """Fraction of items whose 2 nearest neighbours are exactly the cyclic ones."""
    S = cos_sim(V)
    N = len(S)
    np.fill_diagonal(S, -np.inf)
    hit = 0
    nn_sets = []
    for i in range(N):
        order = np.argsort(-S[i])
        nbrs = set(order[:2].tolist())
        want = {(i - 1) % N, (i + 1) % N}
        nn_sets.append((i, sorted(nbrs), sorted(want)))
        if N > 3:
            hit += int(nbrs == want)
        else:
            hit += int(nbrs <= want)
    # closure: where does the wrap-around partner rank for item 0?
    S0 = S[0].copy()
    S0[0] = -np.inf
    rank_of_last = int(np.argsort(-S0).tolist().index(N - 1)) + 1
    return {"cyclic_nn_share": round(hit / N, 4),
            "closure_rank": rank_of_last,
            "closure_sim": round(float(S[0, N - 1]), 4),
            "adjacent_sim_mean": round(float(np.mean([S[i, (i + 1) % N]
                                                      for i in range(N - 1)])), 4),
            "mean_sim": round(float(S[np.isfinite(S)].mean()), 4),
            "nn_detail": nn_sets}


def main() -> None:
    results: dict = {"providers": {}}
    for model in PROVIDERS:
        print(f"=== {model}")
        rec = {"domains": {}}
        for name, (items, expect, note) in DOMAINS.items():
            V = embed(model, items)
            np.save(VEC / f"{model.replace('/', '__')}__{name}.npy", V)
            r = cyclic_nn(V)
            r.update({"items": items, "expect": expect, "note": note})
            rec["domains"][name] = r
            print(f"   {name:<18} cyc_nn={r['cyclic_nn_share']:.3f} "
                  f"closure_rank={r['closure_rank']}/{len(items)-1} "
                  f"closure_sim={r['closure_sim']:+.3f} "
                  f"(adj {r['adjacent_sim_mean']:+.3f}, mean {r['mean_sim']:+.3f})")
        results["providers"][model] = rec
        print()

    (OUT / "q1_adjacency.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", OUT / "q1_adjacency.json")


if __name__ == "__main__":
    main()
