"""Q2c — does LINEAR COMBINATION build the right thing?

The compass is the one concept family whose elements are genuine geometric vectors, so the
"correct" linear combination is known from outside the model:

    north = (0, 1)   east = (1, 0)   north + east  ~  (1, 1)  ~  northeast

So for every direction d_i, the pair two steps away (d_{i-2}, d_{i+2}) sums to the direction
pointing between them, d_i. If the embedding respects vector addition of the space the words
name, then

    cos( v_{i-2} + v_{i+2} ,  v_i )   >   cos(v_{i-2}, v_i)  and  cos(v_{i+2}, v_i)

Three outcomes, all informative:
  sum wins          -> embeddings preserve geometric vector addition (composition works)
  parents win       -> everything is near everything; the sum is just an average
  all similar       -> anisotropy dominates, nothing is measurable

Also tested: does subtraction isolate a shared component? For directions on a circle the
"opposite" relation is negation (north = -south), so v_north + v_south should have almost no
component along the north axis.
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

COMPASS = ["north", "northeast", "east", "southeast",
           "south", "southwest", "west", "northwest"]
PAIRS = {"north": "south", "east": "west", "northeast": "southwest", "southeast": "northwest"}


def unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-12)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(unit(a) @ unit(b))


def main() -> None:
    out: dict = {}
    print("Does v[i-2] + v[i+2] point at v[i]?   (the bisector test)")
    print(f"{'model':<24}{'sum':>8}{'parent a':>10}{'parent b':>10}{'avg':>8}"
          f"{'null':>8}")
    print("-" * 70)
    for prov in PROVIDERS:
        p = VEC / f"__{prov.replace('/', '__')}__compass_Z8.npy"
        if not p.exists():
            continue
        V = np.load(p)
        N = len(COMPASS)
        sums, pa, pb, nulls = [], [], [], []
        for i in range(N):
            a, b = (i - 2) % N, (i + 2) % N
            s = V[a] + V[b]
            sums.append(cos(s, V[i]))
            pa.append(cos(V[a], V[i]))
            pb.append(cos(V[b], V[i]))
        # null: same arithmetic but against a DIFFERENT direction than the bisector
        rng = np.random.default_rng(0)
        for _ in range(400):
            i = rng.integers(N)
            a, b = (i - 2) % N, (i + 2) % N
            j = rng.integers(N)
            if j in (i, a, b):
                continue
            nulls.append(cos(V[a] + V[b], V[j]))
        r = {"sum": float(np.mean(sums)), "parent_a": float(np.mean(pa)),
             "parent_b": float(np.mean(pb)), "avg_parent": float(np.mean(pa + pb) / 2),
             "null": float(np.mean(nulls))}
        out[prov] = r
        print(f"{prov.split('/')[1][:22]:<24}{r['sum']:>8.3f}{r['parent_a']:>10.3f}"
              f"{r['parent_b']:>10.3f}{r['avg_parent']:>8.3f}{r['null']:>8.3f}")

    print("\n" + "=" * 70)
    print("Negation: is v(dir) + v(opposite) ~ 0, i.e. no component along the axis?")
    print("=" * 70)
    print(f"{'model':<24}{'cos(sum, dir)':>16}{'cos(dir,opp)':>15}{'|sum|/|dir|':>14}")
    for prov in PROVIDERS:
        p = VEC / f"__{prov.replace('/', '__')}__compass_Z8.npy"
        if not p.exists():
            continue
        V = np.load(p)
        idx = {w: i for i, w in enumerate(COMPASS)}
        cs, co, ratio = [], [], []
        for a, b in PAIRS.items():
            va, vb = V[idx[a]], V[idx[b]]
            cs.append(cos(va + vb, va))
            co.append(cos(va, vb))
            ratio.append(float(np.linalg.norm(va + vb) / np.linalg.norm(va)))
        out[prov]["neg"] = {"cos_sum_dir": float(np.mean(cs)),
                            "cos_dir_opp": float(np.mean(co)),
                            "norm_ratio": float(np.mean(ratio))}
        print(f"{prov.split('/')[1][:22]:<24}{np.mean(cs):>16.3f}{np.mean(co):>15.3f}"
              f"{np.mean(ratio):>14.3f}")
    print("\n(if v(dir) ~ -v(opposite) the two are antipodal: cos->-1, |sum|/|dir|->0)")
    OUT.joinpath("q2c_compose.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote", OUT / "q2c_compose.json")


if __name__ == "__main__":
    main()
