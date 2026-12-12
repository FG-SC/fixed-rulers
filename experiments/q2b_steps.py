"""Q2b — local dynamics: do the STEPS between consecutive concepts obey a rule?

The extrapolation test in q2_dynamics.py failed mostly because cosine similarity has a high
floor between any two semantically related words (embedding anisotropy -- Mu & Viswanath,
"All-but-the-Top", 2018). Absolute-vector prediction is therefore a bad instrument.

Step vectors cancel the shared component. For a family v_0..v_{N-1}:

    d_i = v_{i+1} - v_i

  constant offset (a LINE, or a translation group)
      all d_i parallel                    -> cos(d_i, d_j) ~ 1 for all i,j
  pure rotation by angle omega (a CIRCLE)
      d_{i+1} is d_i rotated by omega     -> cos(d_i, d_{i+1}) = cos(omega), constant,
                                             and equal for every consecutive pair
  nothing
      cos(d_i, d_j) ~ 0, and matching the shuffled-order null

This is the "offset concentration" quantity used in the analogy literature (Levy & Goldberg
2014) but applied to a concept family instead of word pairs.

Two numbers per family:
    step_cos   = mean cos between CONSECUTIVE step vectors
    null       = same after shuffling the family order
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
DOMAINS = ["months_Z12", "clock_Z12", "compass_Z8", "zodiac_Z12", "moon_Z8",
           "weekdays_Z7", "solfege_Z7", "hue_Z8", "polygons_chain7", "sizes_chain6",
           "intensity_chain5", "planets_ord7", "alphabet_AtoL"]
NICE = {"months_Z12": "months", "clock_Z12": "clock", "compass_Z8": "compass",
        "zodiac_Z12": "zodiac", "moon_Z8": "moon", "weekdays_Z7": "weekdays",
        "solfege_Z7": "solfege", "hue_Z8": "hue", "polygons_chain7": "polygons",
        "sizes_chain6": "sizes", "intensity_chain5": "intensity",
        "planets_ord7": "planets", "alphabet_AtoL": "alphabet"}


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def step_stats(V: np.ndarray) -> dict:
    """cos between consecutive steps, and how constant that cos is (a circle predicts constant)."""
    d = unit(np.diff(V, axis=0))
    if len(d) < 2:
        return {"step_cos": float("nan"), "step_cos_sd": float("nan")}
    c = np.sum(d[:-1] * d[1:], axis=1)
    return {"step_cos": float(np.mean(c)), "step_cos_sd": float(np.std(c))}


def main() -> None:
    res: dict = {}
    print(f"{'domain':<11}{'model':<9}{'step_cos':>10}{'null':>9}{'gain':>9}{'sd':>8}")
    print("-" * 58)
    for dom in DOMAINS:
        res[dom] = {}
        for prov in PROVIDERS:
            p = VEC / f"__{prov.replace('/', '__')}__{dom}.npy"
            if not p.exists():
                continue
            V = np.load(p)
            N = len(V)
            real = step_stats(V)
            nulls = [step_stats(V[np.random.default_rng(s).permutation(N)])
                     for s in range(200)]
            nc = float(np.mean([x["step_cos"] for x in nulls]))
            ncs = float(np.std([x["step_cos"] for x in nulls]))
            z = (real["step_cos"] - nc) / ncs if ncs > 0 else 0.0
            res[dom][prov] = {**real, "null_step_cos": nc, "null_sd": ncs,
                              "gain": real["step_cos"] - nc, "z": float(z)}
            print(f"{NICE[dom]:<11}{prov.split('/')[1][:8]:<9}"
                  f"{real['step_cos']:>10.3f}{nc:>9.3f}{real['step_cos']-nc:>9.3f}"
                  f"{real['step_cos_sd']:>8.3f}")
        print()

    OUT.joinpath("q2b_steps.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("=" * 58)
    print("LOCAL-STEP DYNAMICS  (z of step_cos vs shuffled null)")
    print("=" * 58)
    print(f"{'domain':<11}{'z values':>34}{'verdict':>14}")
    for dom, d in res.items():
        zs = [v["z"] for v in d.values()]
        verdict = ("DYNAMICS" if all(z > 2 for z in zs)
                   else "none" if all(z < 2 for z in zs) else "mixed")
        print(f"{NICE[dom]:<11}" + " ".join(f"{z:>7.1f}" for z in zs) + f"{verdict:>15}")
    print("\nwrote", OUT / "q2b_steps.json")


if __name__ == "__main__":
    main()
