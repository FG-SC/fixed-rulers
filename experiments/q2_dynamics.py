"""Q2 — dynamics: is there a GENERATOR behind a concept family?

Vector arithmetic ("hexagon = pentagon + step") is a weak test: one equation can fit by
accident. The strong test is extrapolation -- fit the generator on the FIRST HALF of the
family, then predict the SECOND HALF, which the fit never saw.

Three candidate generators, each a different amount of structure:

  LINE  (k=1)   p_{i+1} = a * p_i + b        one scalar, so a straight progression
  ROT   (k=2)   theta_{i+1} = theta_i + omega  one angle, so a circle
  PERSIST       predict v_{m-1} for everything  the "nothing moves" baseline

Plus a NULL that shuffles the order before fitting, so any apparent success has to beat
"the words are just similar to each other".

Both parametric models predict a full d-dimensional vector, so their held-out cosine
scores are directly comparable.

Everything here runs on vectors already cached in results/vectors/, so it costs $0.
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
           "weekdays_Z7", "solfege_Z7", "hue_Z8",
           "polygons_chain7", "sizes_chain6", "intensity_chain5",
           "planets_ord7", "alphabet_AtoL"]

NICE = {"months_Z12": "months Z12", "clock_Z12": "clock Z12", "compass_Z8": "compass Z8",
        "zodiac_Z12": "zodiac Z12", "moon_Z8": "moon Z8", "weekdays_Z7": "weekdays Z7",
        "solfege_Z7": "solfege Z7", "hue_Z8": "hue Z8", "polygons_chain7": "polygons",
        "sizes_chain6": "sizes", "intensity_chain5": "intensity",
        "planets_ord7": "planets", "alphabet_AtoL": "alphabet A-L"}


def cos(a: np.ndarray, b: np.ndarray) -> float:
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n > 0 else 0.0


def circ_mean(a: np.ndarray) -> float:
    return float(np.angle(np.mean(np.exp(1j * a))))


def fit_rotation(Ytr: np.ndarray) -> float:
    """Single angular step omega from consecutive training pairs, in the 2-D plane."""
    th = np.arctan2(Ytr[:, 1], Ytr[:, 0])
    d = np.diff(th)
    d = (d + np.pi) % (2 * np.pi) - np.pi          # wrap to (-pi, pi]
    return circ_mean(d)


def predict_rotation(V: np.ndarray, m: int) -> np.ndarray:
    N = len(V)
    mu = V[:m].mean(axis=0)
    Xtr = V[:m] - mu
    # basis from TRAIN ONLY -> no leakage of held-out geometry
    _, _, Vt = np.linalg.svd(Xtr, full_matrices=False)
    B = Vt[:2].T                                   # d x 2
    Ytr = Xtr @ B
    omega = fit_rotation(Ytr)
    th = np.arctan2(Ytr[:, 1], Ytr[:, 0])
    r = np.linalg.norm(Ytr, axis=1)
    r_hat = r.mean()
    preds = []
    for i in range(m, N):
        t = th[m - 1] + omega * (i - (m - 1))
        preds.append(mu + B @ np.array([r_hat * np.cos(t), r_hat * np.sin(t)]))
    return np.array(preds)


def predict_line(V: np.ndarray, m: int) -> np.ndarray:
    """Scalar affine progression on the first principal direction of the training half."""
    N = len(V)
    mu = V[:m].mean(axis=0)
    Xtr = V[:m] - mu
    _, _, Vt = np.linalg.svd(Xtr, full_matrices=False)
    B = Vt[:1].T
    y = (Xtr @ B)[:, 0]
    # least squares on consecutive pairs y_{i+1} = a y_i + b
    A = np.stack([y[:-1], np.ones(len(y) - 1)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, y[1:], rcond=None)
    cur = y[-1]
    preds = []
    for _ in range(m, N):
        cur = a * cur + b
        preds.append(mu + B @ np.array([cur]))
    return np.array(preds)


def evaluate(V: np.ndarray, m: int, shuffle_seed: int | None = None) -> dict:
    N = len(V)
    if shuffle_seed is not None:
        V = V[np.random.default_rng(shuffle_seed).permutation(N)]
    test = V[m:]
    out = {
        "persist": float(np.mean([cos(V[m - 1], t) for t in test])),
        "rot": float(np.mean([cos(p, t) for p, t in zip(predict_rotation(V, m), test)])),
        "line": float(np.mean([cos(p, t) for p, t in zip(predict_line(V, m), test)])),
    }
    return out


def main() -> None:
    results: dict = {}
    print(f"{'domain':<14}{'model':<8}{'persist':>9}{'rot':>8}{'line':>8}"
          f"{'rot-null':>10}{'line-null':>11}{'best':>7}")
    print("-" * 75)
    for dom in DOMAINS:
        results[dom] = {}
        for prov in PROVIDERS:
            p = VEC / f"__{prov.replace('/', '__')}__{dom}.npy"
            if not p.exists():
                continue
            V = np.load(p)
            N = len(V)
            m = N // 2                      # fit on first half, predict second half
            if N - m < 2:
                continue
            real = evaluate(V, m)
            nulls = [evaluate(V, m, shuffle_seed=s) for s in range(40)]
            n_rot = float(np.mean([x["rot"] for x in nulls]))
            n_line = float(np.mean([x["line"] for x in nulls]))
            best = max(("rot", real["rot"] - n_rot), ("line", real["line"] - n_line),
                       ("persist", 0.0), key=lambda t: t[1])[0]
            results[dom][prov] = {**real, "null_rot": n_rot, "null_line": n_line,
                                  "gain_rot": real["rot"] - n_rot,
                                  "gain_line": real["line"] - n_line, "best": best}
            r = results[dom][prov]
            tag = prov.split("/")[1][:7]
            print(f"{NICE[dom]:<14}{tag:<8}{r['persist']:>9.3f}{r['rot']:>8.3f}"
                  f"{r['line']:>8.3f}{r['gain_rot']:>10.3f}{r['gain_line']:>11.3f}"
                  f"{best:>7}")
        print()

    OUT.joinpath("q2_dynamics.json").write_text(json.dumps(results, indent=2),
                                                encoding="utf-8")

    # ------------------------------------------------ summary: who wins, per domain
    print("=" * 75)
    print("WHICH GENERATOR WINS (across the 4 providers)")
    print("=" * 75)
    print(f"{'domain':<14}{'rotation':>10}{'line':>8}{'neither':>9}   verdict")
    for dom, d in results.items():
        rot = sum(1 for v in d.values() if v["best"] == "rot")
        lin = sum(1 for v in d.values() if v["best"] == "line")
        nei = sum(1 for v in d.values() if v["best"] == "persist")
        verdict = ("ROTATION" if rot >= 3 else "LINE" if lin >= 3
                   else "neither" if nei >= 3 else "mixed")
        print(f"{NICE[dom]:<14}{rot:>10}{lin:>8}{nei:>9}   {verdict}")
    print("\nwrote", OUT / "q2_dynamics.json")


if __name__ == "__main__":
    main()
