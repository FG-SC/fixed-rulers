"""Q6 — circle or spiral? The test that reconciles our two contradicting results.

We had a contradiction:
  * months and compass WRAP AROUND  (closure_gain > 0, 4/4 providers)
  * weekdays do NOT wrap            (closure_gain < 0, 4/4)
  * yet weekdays show a nearly constant angular step of ~2*pi/7 (ratio 0.88-0.99)

Constant angular step + no closure = a SPIRAL, not a circle. In the top-2 plane, a closed
circle has constant radius; a spiral has radius that drifts with position.

This matters because Karkada et al. (ICML 2026) derive geometry from the BOUNDARY CONDITION
of the co-occurrence statistics: periodic statistics give a closed circle, open statistics
give an open (curled) curve. Weekdays may be exactly the open case -- the week is used
asymmetricallly (Monday through Friday as a work week, weekend as a block), so the statistics
are not translation-symmetric even though the calendar is.

Statistic: in the top-2 plane, fit radius against position.
  radius_slope_norm = |slope| * (N-1) / mean_radius     how much the radius drifts end-to-end
  radius_cv         = std(radius) / mean(radius)
Closed circle -> both near 0. Spiral -> slope large, and the two ends sit at different radii.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VEC = ROOT / "results" / "vectors"
OUT = ROOT / "results"

PROVIDERS = ["openai/text-embedding-3-small", "openai/text-embedding-3-large",
             "qwen/qwen3-embedding-8b", "baai/bge-m3"]
FAMS = ["months_Z12", "clock_Z12", "weekdays_Z7", "compass_Z8", "zodiac_Z12",
        "moon_Z8", "alphabet_AtoL", "polygons_chain7", "sizes_chain6"]
NICE = {"months_Z12": "months", "clock_Z12": "clock", "weekdays_Z7": "weekdays",
        "compass_Z8": "compass", "zodiac_Z12": "zodiac", "moon_Z8": "moon",
        "alphabet_AtoL": "alphabet", "polygons_chain7": "polygons", "sizes_chain6": "sizes"}


def spiral_stats(V: np.ndarray) -> dict:
    X = V - V.mean(axis=0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Y = X @ Vt[:2].T
    r = np.linalg.norm(Y, axis=1)
    N = len(r)
    i = np.arange(N)
    slope = float(np.polyfit(i, r, 1)[0])
    mean_r = float(r.mean())
    rng = float(r.max() - r.min())
    # closure measured in the plane, relative to the mean step length
    step = float(np.mean([np.linalg.norm(Y[(k + 1) % N] - Y[k]) for k in range(N - 1)]))
    closure_gap = float(np.linalg.norm(Y[0] - Y[N - 1]))
    return {"radius_slope_norm": slope * (N - 1) / mean_r if mean_r else 0.0,
            "radius_cv": float(r.std() / mean_r) if mean_r else 0.0,
            "radius_range_norm": rng / mean_r if mean_r else 0.0,
            "closure_gap_over_step": closure_gap / step if step else 0.0}


def main() -> None:
    res: dict = {}
    print(f"{'family':<10}{'model':<9}{'slope':>8}{'cv':>7}{'range':>7}"
          f"{'gap/step':>9}   shape")
    print("-" * 68)
    for dom in FAMS:
        res[dom] = {}
        for prov in PROVIDERS:
            p = VEC / f"__{prov.replace('/', '__')}__{dom}.npy"
            if not p.exists():
                continue
            V = np.load(p)
            s = spiral_stats(V)
            # closed circle: ends adjacent (gap/step <= 1.5) and radius stable
            closed = s["closure_gap_over_step"] <= 1.5 and abs(s["radius_slope_norm"]) < 0.35
            spiral = s["closure_gap_over_step"] > 1.5 and abs(s["radius_slope_norm"]) >= 0.35
            s["shape"] = "circle" if closed else "spiral" if spiral else "ambiguous"
            res[dom][prov] = s
            print(f"{NICE[dom]:<10}{prov.split('/')[1][:7]:<9}"
                  f"{s['radius_slope_norm']:>8.2f}{s['radius_cv']:>7.2f}"
                  f"{s['radius_range_norm']:>7.2f}{s['closure_gap_over_step']:>9.2f}"
                  f"   {s['shape']}")
        print()

    OUT.joinpath("q6_spiral.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("=" * 68)
    print("SHAPE BY FAMILY (4 providers)")
    print("=" * 68)
    for dom, d in res.items():
        counts: dict[str, int] = {}
        for v in d.values():
            counts[v["shape"]] = counts.get(v["shape"], 0) + 1
        print(f"{NICE[dom]:<10}" + "  ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
