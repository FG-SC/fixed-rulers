"""Q5 — the rotation generator, done right.

Why the earlier attempts were wrong:
  * q2_dynamics fitted a "line" (constant step vector) to cyclic families. Dai (2020,
    "Word2vec Conjecture and A Limitative Result", arXiv:2010.12719) proves this CANNOT work:
    in a real vector space a translation has infinite order, so no offset vector can ever
    close a cycle (Z_7, Z_12, Z_24 are his own examples). A constant step is the wrong model.
  * q2_dynamics also fitted the rotation on HALF the family, i.e. ~2 training steps. Too few.

The right object is a rotation, and the right question has a sharp numeric answer:

    project the family onto its top-2 PCs, take the angles theta_i in the domain order,
    compute the increments delta_i = theta_{i+1} - theta_i,
    and ask how CONCENTRATED those increments are around a single value omega.

Two numbers:
  concentration = |mean(e^{i delta})|           1.0 = one constant angular step = a rotation
  omega / (2*pi/N)                             should be +/-1 if the circle has exactly
                                               N-fold symmetry (the group's own period)

For a genuine Z_N representation: concentration ~ 1 and ratio ~ +/-1.
For a line: increments flip between ~0 and ~pi -> concentration ~ 0.
For noise: concentration ~ 0.

This distinguishes "there is a rotation generating this family" (dynamics) from "these words
are mutually similar" (which produced every positive we have seen so far).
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
CYCLIC = ["months_Z12", "clock_Z12", "compass_Z8", "zodiac_Z12", "moon_Z8",
          "weekdays_Z7", "hue_Z8", "solfege_Z7"]
CONTROL = ["alphabet_AtoL", "polygons_chain7", "sizes_chain6", "planets_ord7"]
NICE = {"months_Z12": "months", "clock_Z12": "clock", "compass_Z8": "compass",
        "zodiac_Z12": "zodiac", "moon_Z8": "moon", "weekdays_Z7": "weekdays",
        "hue_Z8": "hue", "solfege_Z7": "solfege", "alphabet_AtoL": "alphabet",
        "polygons_chain7": "polygons", "sizes_chain6": "sizes", "planets_ord7": "planets"}


def rotation_stats(V: np.ndarray) -> dict:
    mu = V.mean(axis=0)
    X = V - mu
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Y = X @ Vt[:2].T
    th = np.arctan2(Y[:, 1], Y[:, 0])
    d = np.diff(th)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    conc = float(np.abs(np.mean(np.exp(1j * d))))
    omega = float(np.angle(np.mean(np.exp(1j * d))))
    N = len(V)
    ratio = omega / (2 * np.pi / N)
    # how much of the family the 2-D plane even explains
    s = np.linalg.svd(X, compute_uv=False) ** 2
    two_d = float((s[0] + s[1]) / s.sum())
    return {"concentration": conc, "omega": omega, "ratio": float(ratio),
            "two_d_share": two_d}


def main() -> None:
    res: dict = {}
    print(f"{'domain':<11}{'model':<9}{'conc':>7}{'null':>7}{'ratio':>8}{'2d':>7}  verdict")
    print("-" * 66)
    for group, doms in (("CYCLIC", CYCLIC), ("CONTROL", CONTROL)):
        print(f"\n--- {group} " + "-" * 50)
        for dom in doms:
            res[dom] = {}
            for prov in PROVIDERS:
                p = VEC / f"__{prov.replace('/', '__')}__{dom}.npy"
                if not p.exists():
                    continue
                V = np.load(p)
                r = rotation_stats(V)
                N = len(V)
                nulls = [rotation_stats(V[np.random.default_rng(s).permutation(N)])
                         ["concentration"] for s in range(200)]
                nc = float(np.mean(nulls))
                ns = float(np.std(nulls)) + 1e-12
                z = (r["concentration"] - nc) / ns
                # a genuine generator: constant step AND the step is the group's own 2pi/N
                gen = (z > 2.6) and (abs(abs(r["ratio"]) - 1) < 0.5)
                res[dom][prov] = {**r, "null_conc": nc, "z": float(z),
                                  "generator": bool(gen)}
                print(f"{NICE[dom]:<11}{prov.split('/')[1][:7]:<9}"
                      f"{r['concentration']:>7.3f}{nc:>7.3f}{r['ratio']:>8.2f}"
                      f"{r['two_d_share']:>7.3f}  "
                      f"{'GENERATOR z=%.1f' % z if gen else 'z=%.1f' % z}")
        print()

    OUT.joinpath("q5_rotation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("=" * 66)
    print("VERDICT: a single rotation with the group's own period, in 4/4 providers")
    print("=" * 66)
    for dom in list(res):
        n = sum(1 for v in res[dom].values() if v["generator"])
        zs = [v["z"] for v in res[dom].values()]
        print(f"{NICE[dom]:<11}{n}/4 providers   z = "
              + " ".join(f"{z:>5.1f}" for z in zs))
    print("\nwrote", OUT / "q5_rotation.json")


if __name__ == "__main__":
    main()
