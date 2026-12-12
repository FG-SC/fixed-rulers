"""Confirmation round — implements docs/preregistration.md exactly.

Locked statistic:  fund_share = (s_1 + s_{N-1}) / sum(s)  after centring, DC removed.
Locked nulls:      400 permutations of the same words  +  400 random WordNet subsets.
Locked pass rule:  p_perm <= 0.05 AND closure_rank <= 3, in >= 3 of 4 providers.

The decisive control is alphabet_AtoL: perfectly ordered, no group structure.
If it passes, the test is measuring "familiar sequence", not "algebraic structure",
and T1 dies. That is prediction P2 and it is the reason this run exists.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q1_circle import embed, PROVIDERS, power, wordnet_pool  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
VEC = OUT / "vectors"
OUT.mkdir(exist_ok=True)
VEC.mkdir(exist_ok=True)

# ---------------------------------------------------------------- locked battery
CLOCK = ["one o'clock", "two o'clock", "three o'clock", "four o'clock", "five o'clock",
         "six o'clock", "seven o'clock", "eight o'clock", "nine o'clock", "ten o'clock",
         "eleven o'clock", "twelve o'clock"]
MONTHS = ["january", "february", "march", "april", "may", "june",
          "july", "august", "september", "october", "november", "december"]
ZODIAC = ["aries", "taurus", "gemini", "cancer", "leo", "virgo",
          "libra", "scorpio", "sagittarius", "capricorn", "aquarius", "pisces"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
COMPASS = ["north", "northeast", "east", "southeast",
           "south", "southwest", "west", "northwest"]
HUE = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]
SOLFEGE = ["do", "re", "mi", "fa", "sol", "la", "si"]
MOON = ["new moon", "waxing crescent", "first quarter", "waxing gibbous",
        "full moon", "waning gibbous", "last quarter", "waning crescent"]
POLYGONS = ["triangle", "square", "pentagon", "hexagon", "heptagon", "octagon", "nonagon"]
SIZES = ["tiny", "small", "medium", "large", "huge", "enormous"]
INTENSITY = ["none", "slight", "moderate", "strong", "extreme"]
PLANETS = ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus"]
ALPHABET = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"]

BATTERY: dict[str, tuple[list[str], str]] = {
    # cyclic -> predicted to PASS
    "clock_Z12":       (CLOCK,    "pass"),
    "months_Z12":      (MONTHS,   "pass"),
    "zodiac_Z12":      (ZODIAC,   "pass"),
    "weekdays_Z7":     (WEEKDAYS, "pass"),
    "compass_Z8":      (COMPASS,  "pass"),
    "moon_Z8":         (MOON,     "pass"),
    "solfege_Z7":      (SOLFEGE,  "pass"),
    "hue_Z8":          (HUE,      "fail"),      # P5: lexical != perceptual hue
    # chains -> predicted to FAIL
    "polygons_chain7": (POLYGONS, "fail"),
    "sizes_chain6":    (SIZES,    "fail"),
    "intensity_chain5":(INTENSITY,"fail"),
    # controls -> predicted to FAIL  (P2: alphabet is the killer)
    "planets_ord7":    (PLANETS,  "fail"),
    "alphabet_AtoL":   (ALPHABET, "fail"),
}


def fund_share(V: np.ndarray) -> float:
    s = power(V, "cyclic")
    N = len(V)
    a, b = s[0], s[-1]
    return float((a + b) / s.sum()) if s.sum() > 0 else 0.0


def closure_rank(V: np.ndarray) -> int:
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    S = Vn @ Vn.T
    N = len(S)
    S0 = S[0].copy()
    S0[0] = -np.inf
    return int(np.argsort(-S0).tolist().index(N - 1)) + 1


def main() -> None:
    pool = wordnet_pool()
    pool_vec: dict[str, np.ndarray] = {}
    print(f"pool: {len(pool)} nouns")
    for m in PROVIDERS:
        pool_vec[m] = embed(m, pool)
        np.save(VEC / f"__pool__{m.replace('/', '__')}.npy", pool_vec[m])

    results: dict = {"providers": {}, "battery": {k: v[0] for k, v in BATTERY.items()}}
    verdicts: dict[str, dict] = {}

    for model in PROVIDERS:
        print(f"\n=== {model}")
        rec = {}
        for name, (items, pred) in BATTERY.items():
            V = embed(model, items)
            np.save(VEC / f"__{model.replace('/', '__')}__{name}.npy", V)
            N = len(items)
            obs = fund_share(V)

            rng = np.random.default_rng(7)
            perm = np.array([fund_share(V[rng.permutation(N)]) for _ in range(400)])
            p_perm = float((1 + (perm >= obs).sum()) / (1 + len(perm)))

            rng2 = np.random.default_rng(12345)
            sub = np.array([fund_share(pool_vec[model][rng2.choice(len(pool), N, replace=False)])
                            for _ in range(400)])
            p_sub = float((1 + (sub >= obs).sum()) / (1 + len(sub)))

            cr = closure_rank(V)
            norm_rank = 1.0 - (cr - 1) / (N - 2) if N > 3 else float("nan")
            passes = (p_perm <= 0.05) and (cr <= 3)

            rec[name] = {"n": N, "pred": pred, "fund_share": round(obs, 4),
                         "perm_mean": round(float(perm.mean()), 4),
                         "p_perm": p_perm, "p_subset": p_sub,
                         "closure_rank": cr, "closure_norm": round(norm_rank, 4),
                         "passes": passes}
            verdicts.setdefault(name, {"pred": pred, "npass": 0})
            verdicts[name]["npass"] += int(passes)
            print(f"   {name:<18} N={N:<3} fund={obs:.3f} (perm {perm.mean():.3f}) "
                  f"p={p_perm:.3f} rank={cr}/{N-1} -> {'PASS' if passes else 'fail'}")
        results["providers"][model] = rec

    print("\n" + "=" * 74)
    print("PRE-REGISTERED VERDICT (>= 3/4 providers)")
    print("=" * 74)
    rows = []
    for name, v in verdicts.items():
        got = "PASS" if v["npass"] >= 3 else "fail"
        ok = (got == "PASS") if v["pred"] == "pass" else (got == "fail")
        rows.append({"domain": name, "predicted": v["pred"],
                     "observed": got, "npass": v["npass"], "ok": ok})
        print(f"  {name:<18} predicted={v['pred']:<5} observed={got:<5} "
              f"{v['npass']}/4  {'OK' if ok else '*** PREDICTION FAILED ***'}")

    # P4: Kendall tau of the domain ranking across providers
    try:
        from scipy.stats import kendalltau
        order = [n for n in BATTERY]
        taus = []
        for i, a in enumerate(PROVIDERS):
            for b in PROVIDERS[i + 1:]:
                x = [results["providers"][a][n]["fund_share"] for n in order]
                y = [results["providers"][b][n]["fund_share"] for n in order]
                t, _ = kendalltau(x, y)
                taus.append(t)
        print(f"\nP4 Kendall tau between providers: mean={np.mean(taus):.3f} "
              f"min={min(taus):.3f} (prediction >= 0.6)")
        results["p4_kendall"] = {"mean": float(np.mean(taus)), "min": float(min(taus))}
    except Exception as e:  # noqa: BLE001
        print("tau failed:", e)

    print(f"\nalphabet_AtoL passed {verdicts['alphabet_AtoL']['npass']}/4 "
          f"(prediction: <3, i.e. it must FAIL)")
    results["verdicts"] = rows
    (OUT / "q1_confirm.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", OUT / "q1_confirm.json")


if __name__ == "__main__":
    main()
