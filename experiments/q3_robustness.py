"""Q3 — robustness across the embedding-model CATEGORY, not four models.

OpenRouter exposes 12 working embedding models from 7 organisations (the /models list
advertises none of them; they were found by probing). If the failures we found are
properties of *text-embedding models as a category*, they must show up in all of them --
including the oldest (ada-002), the retrieval specialists (cohere v3/v4, e5, gte), and the
newest (gemini-embedding-001).

Three tests, all on the same vectors:

  A. GEOMETRY   cos(v_north, v_south).  Opposites should be antipodal (very negative) if the
                space preserves the 2-D geometry of the words' referents. It will not be.

  B. COMPOSITION cos(v[i-2] + v[i+2], v[i]) vs cos(parent, v[i]).
                north + east must point at northeast. Does addition compose?

  C. CYCLICITY  closure_gain = sim(item_0, item_{N-1}) - mean sim(item_i, item_{i+1}).
                Positive means the family wraps around (a cycle); negative means a line.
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
VEC = OUT / "vectors"
VEC.mkdir(exist_ok=True)

KEY = os.environ["OPENROUTER_API_KEY"]
BASE = "https://openrouter.ai/api/v1"
HEAD = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

MODELS = [
    "openai/text-embedding-3-small",
    "openai/text-embedding-3-large",
    "openai/text-embedding-ada-002",
    "qwen/qwen3-embedding-8b",
    "baai/bge-m3",
    "cohere/embed-english-v3.0",
    "cohere/embed-multilingual-v3.0",
    "cohere/embed-v4.0",
    "google/gemini-embedding-001",
    "intfloat/multilingual-e5-large",
    "thenlper/gte-large",
    "perplexity/pplx-embed-v1-0.6b",
]

COMPASS = ["north", "northeast", "east", "southeast",
           "south", "southwest", "west", "northwest"]
OPPOSITES = [("north", "south"), ("east", "west"),
             ("northeast", "southwest"), ("southeast", "northwest")]
MONTHS = ["january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december"]


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def embed(model: str, texts: list[str], batch: int = 32, tries: int = 3) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        for t in range(tries):
            try:
                r = requests.post(f"{BASE}/embeddings", headers=HEAD,
                                  json={"model": model, "input": texts[i:i + batch]},
                                  timeout=120)
                if r.status_code == 200:
                    out.extend(x["embedding"] for x in
                               sorted(r.json()["data"], key=lambda x: x["index"]))
                    break
                time.sleep(1.5)
            except Exception:  # noqa: BLE001
                time.sleep(1.5)
        else:
            raise RuntimeError(f"{model} failed on batch {i}")
    return np.array(out, dtype=np.float64)


def cos(a, b) -> float:
    return float(unit(a) @ unit(b))


def closure_gain(V: np.ndarray) -> float:
    S = unit(V) @ unit(V).T
    N = len(S)
    adj = [S[i, i + 1] for i in range(N - 1)]
    return float(S[0, N - 1] - np.mean(adj))


def main() -> None:
    res: dict = {}
    print(f"{'model':<32}{'dim':>5}{'cos(N,S)':>10}{'|N+S|/|N|':>11}"
          f"{'sum-paren':>11}{'months':>9}{'compass':>9}")
    print("-" * 88)
    for m in MODELS:
        try:
            Vc = embed(m, COMPASS)
            Vm = embed(m, MONTHS)
        except Exception as e:  # noqa: BLE001
            print(f"{m:<32}  FAILED {str(e)[:35]}")
            continue
        idx = {w: i for i, w in enumerate(COMPASS)}
        np.save(VEC / f"__{m.replace('/', '__')}__compass_Z8.npy", Vc)
        np.save(VEC / f"__{m.replace('/', '__')}__months_Z12.npy", Vm)

        # A. geometry
        cs = [cos(Vc[idx[a]], Vc[idx[b]]) for a, b in OPPOSITES]
        nr = [float(np.linalg.norm(Vc[idx[a]] + Vc[idx[b]]) / np.linalg.norm(Vc[idx[a]]))
              for a, b in OPPOSITES]

        # B. composition: v[i-2]+v[i+2] must point at v[i]
        N = len(COMPASS)
        sums, pars = [], []
        for i in range(N):
            a, b = (i - 2) % N, (i + 2) % N
            sums.append(cos(Vc[a] + Vc[b], Vc[i]))
            pars.append((cos(Vc[a], Vc[i]) + cos(Vc[b], Vc[i])) / 2)

        # C. cyclicity
        gm, gc = closure_gain(Vm), closure_gain(Vc)

        res[m] = {"dim": Vc.shape[1], "cos_opposite": float(np.mean(cs)),
                  "norm_ratio": float(np.mean(nr)),
                  "sum_cos": float(np.mean(sums)), "parent_cos": float(np.mean(pars)),
                  "compose_gain": float(np.mean(sums) - np.mean(pars)),
                  "months_closure_gain": gm, "compass_closure_gain": gc}
        r = res[m]
        print(f"{m.split('/')[1][:30]:<32}{r['dim']:>5}{r['cos_opposite']:>10.3f}"
              f"{r['norm_ratio']:>11.3f}{r['compose_gain']:>11.3f}"
              f"{gm:>9.3f}{gc:>9.3f}")

    OUT.joinpath("q3_robustness.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    names = list(res)
    print(f"models tested: {len(names)}")
    opp = [res[m]["cos_opposite"] for m in names]
    print(f"A. cos(north, south): mean {np.mean(opp):+.3f}, range "
          f"[{min(opp):+.3f}, {max(opp):+.3f}]  -- antipodal would be ~ -1; "
          f"{sum(1 for x in opp if x < 0)}/{len(opp)} models even negative")
    cg = [res[m]["compose_gain"] for m in names]
    print(f"B. composition gain:  mean {np.mean(cg):+.3f}, "
          f"{sum(1 for x in cg if x > 0.05)}/{len(cg)} models above +0.05")
    gm = [res[m]["months_closure_gain"] for m in names]
    gc = [res[m]["compass_closure_gain"] for m in names]
    print(f"C. months  cycle:     {sum(1 for x in gm if x > 0)}/{len(gm)} positive, "
          f"mean {np.mean(gm):+.3f}")
    print(f"   compass cycle:     {sum(1 for x in gc if x > 0)}/{len(gc)} positive, "
          f"mean {np.mean(gc):+.3f}")


if __name__ == "__main__":
    main()
