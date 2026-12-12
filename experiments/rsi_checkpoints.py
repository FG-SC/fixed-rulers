"""RSI panel — does the audit ruler survive a change of model, and how far does the geometry drift?

Recursive self-improvement produces a SEQUENCE of model versions. An auditor who monitors that
sequence needs a measurement that keeps its meaning when the model changes underneath it.
Two things are measured here, on 12 embedding models from 7 organisations (a stand-in for the
checkpoint sequence an RSI loop would generate):

  GEOMETRY DRIFT   RSA between every model pair on the same 700 WordNet concepts:
                   Spearman correlation of the two models' full pairwise similarity matrices.
                   1.0 = identical representational geometry.

  RULER READING    the algebraic invariant: for the 12 months, the angular step recovered from
                   the top-2 plane, reported as omega / (2*pi/12).
                   A perfect Z_12 circle gives +/-1.

The audit question: while geometry drifts, does the ruler keep reading the same value?

If the ruler is stable while RSA is low, the invariant is genuinely external -- usable across
model change. If the ruler is unstable, then "the model changed" and "the ruler moved" are
indistinguishable, which is precisely the failure mode the project set out to avoid.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import requests
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
VEC = OUT / "vectors"
VEC.mkdir(exist_ok=True)

KEY = os.environ["OPENROUTER_API_KEY"]
BASE = "https://openrouter.ai/api/v1"
HEAD = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}

MODELS = [
    "openai/text-embedding-3-small", "openai/text-embedding-3-large",
    "openai/text-embedding-ada-002", "qwen/qwen3-embedding-8b", "baai/bge-m3",
    "cohere/embed-english-v3.0", "cohere/embed-multilingual-v3.0", "cohere/embed-v4.0",
    "google/gemini-embedding-001", "intfloat/multilingual-e5-large",
    "thenlper/gte-large", "perplexity/pplx-embed-v1-0.6b",
]
ORG = {m: m.split("/")[0] for m in MODELS}


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def embed(model: str, texts: list[str], batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        for t in range(4):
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
            raise RuntimeError(f"{model} batch {i}")
    return np.array(out, dtype=np.float64)


def pool(seed=0, n=700) -> list[str]:
    from nltk.corpus import wordnet as wn
    lemmas = set()
    for s in wn.all_synsets("n"):
        nm = s.name().split(".")[0]
        if "_" in nm or not nm.isalpha() or len(nm) < 4:
            continue
        if len(s.lemmas()) > 1 or any(c.isupper() for c in nm):
            continue
        lemmas.add(nm.lower())
    words = sorted(lemmas)
    rng = np.random.default_rng(seed)
    return [words[i] for i in rng.choice(len(words), n, replace=False)]


def ruler(V_months: np.ndarray) -> dict:
    X = V_months - V_months.mean(axis=0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Y = X @ Vt[:2].T
    th = np.arctan2(Y[:, 1], Y[:, 0])
    d = np.diff(th)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    N = len(V_months)
    return {"concentration": float(np.abs(np.mean(np.exp(1j * d)))),
            "ratio": float(np.angle(np.mean(np.exp(1j * d))) / (2 * np.pi / N))}


def main() -> None:
    words = pool()
    print(f"concept pool: {len(words)} nouns; models: {len(MODELS)}\n")

    grams = {}
    rulers = {}
    for m in MODELS:
        p = VEC / f"__pool__{m.replace('/', '__')}.npy"
        if p.exists():
            V = np.load(p)
            print(f"  cached  {m}")
        else:
            V = embed(m, words)
            np.save(p, V)
            print(f"  embedded {m}  dim={V.shape[1]}")
        U = unit(V)
        S = U @ U.T
        iu = np.triu_indices(len(S), 1)
        grams[m] = S[iu]

        mp = VEC / f"__{m.replace('/', '__')}__months_Z12.npy"
        if mp.exists():
            rulers[m] = ruler(np.load(mp))

    names = [m for m in MODELS if m in grams]
    print("\ncomputing RSA across all model pairs...")
    rsa = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = float(spearmanr(grams[a], grams[b]).statistic)
            rsa[(a, b)] = r
    OUT.joinpath("rsi_checkpoints.json").write_text(json.dumps({
        "rsa": {f"{a}||{b}": v for (a, b), v in rsa.items()},
        "rulers": rulers,
    }, indent=2), encoding="utf-8")

    vals = np.array(list(rsa.values()))
    print(f"\nGEOMETRY DRIFT — RSA over {len(rsa)} pairs on {len(words)} concepts")
    print(f"  mean {vals.mean():.3f}   min {vals.min():.3f}   max {vals.max():.3f}")

    same = [v for (a, b), v in rsa.items() if ORG[a] == ORG[b]]
    diff = [v for (a, b), v in rsa.items() if ORG[a] != ORG[b]]
    if same:
        print(f"  within-organisation : mean {np.mean(same):.3f} (n={len(same)})")
    if diff:
        print(f"  across-organisation : mean {np.mean(diff):.3f} (n={len(diff)})")

    print("\nRULER READING — omega/(2*pi/12) for the 12 months")
    print(f"  {'model':<32}{'ratio':>8}{'conc':>8}")
    for m in names:
        if m in rulers:
            print(f"  {m.split('/')[1][:30]:<32}{rulers[m]['ratio']:>8.2f}"
                  f"{rulers[m]['concentration']:>8.3f}")
    if rulers:
        rr = [abs(abs(r["ratio"]) - 1) for r in rulers.values()]
        print(f"\n  |ratio| within 0.5 of 1.0 : {sum(1 for x in rr if x < .5)}/{len(rr)} models")
        print(f"  median deviation from 1.0 : {np.median(rr):.2f}")

    # ---------------- the audit question
    print("\n" + "=" * 62)
    print("AUDIT QUESTION: does the ruler stay fixed while geometry drifts?")
    print("=" * 62)
    common = [m for m in names if m in rulers]
    pairs, drs = [], []
    for i, a in enumerate(common):
        for b in common[i + 1:]:
            pairs.append(rsa[(a, b)])
            drs.append(abs(abs(rulers[a]["ratio"]) - abs(rulers[b]["ratio"])))
    if len(pairs) > 3:
        rho = spearmanr(pairs, drs)
        print(f"  pairs: {len(pairs)}   Spearman(RSA, |ruler disagreement|) = "
              f"{rho.statistic:+.3f} (p={rho.pvalue:.3f})")
        print("  a NEGATIVE correlation means: the more the geometry differs, the more the "
              "ruler moves too")


if __name__ == "__main__":
    main()
