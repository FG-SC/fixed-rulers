"""Phrasing ablation — are the palatable failures real, or artefacts of the prompt wording?

'hue_Z8' and 'arrows_Z4' failed the spectral test. Both are candidate artefacts:
  * 'arrow pointing up/right/...' shares a template, so the encoder may key on the words
    'up/right/down/left' rather than on a rotation. Single tokens avoid the template.
  * lexical colour names are not evenly spaced on the perceptual wheel; 'green' sits in a
    different place in word-space than in CIE space.

This tests alternative phrasings of the SAME algebra (Z_4, Z_12) to see whether the
failure follows the phrasing or the domain.

Uses the robust statistic from q1_circle: fund_share with a permutation control.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from q1_circle import embed, PROVIDERS, signatures  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

VARIANTS: dict[str, list[str]] = {
    # Z_4 directions, as bare tokens
    "dir_updown4":      ["up", "right", "down", "left"],
    # Z_4 cardinal points, bare
    "cardinal_Z4":      ["north", "east", "south", "west"],
    # Z_12 clock, the most palatable cyclic domain there is
    "clock_Z12":        ["one o'clock", "two o'clock", "three o'clock", "four o'clock",
                         "five o'clock", "six o'clock", "seven o'clock", "eight o'clock",
                         "nine o'clock", "ten o'clock", "eleven o'clock", "twelve o'clock"],
    # Z_12 months, abbreviated (shorter, more symmetric tokens)
    "months_abbr_Z12":  ["january", "february", "march", "april", "may", "june", "july",
                         "august", "september", "october", "november", "december"],
    # Z_4 seasons as bare tokens (already had full words)
    "seasons_Z4":       ["spring", "summer", "autumn", "winter"],
    # Z_3 traffic-light cycle: genuinely cyclic AND genuinely ordered
    "traffic_Z3":       ["red light", "yellow light", "green light"],
    # Z_7 rainbow band: ordered, NOT cyclic (violet does not wrap to red)
    "rainbow_Z7":       ["red", "orange", "yellow", "green", "blue", "indigo", "violet"],
    # Z_8 compass already validated; keep as reference
    "compass_Z8":       ["north", "northeast", "east", "southeast",
                         "south", "southwest", "west", "northwest"],
}


def main() -> None:
    key = os.environ["OPENROUTER_API_KEY"]
    results: dict = {}
    for model in PROVIDERS:
        print(f"=== {model}")
        rec = {}
        for name, items in VARIANTS.items():
            V = embed(model, items)
            sg = signatures(V, "cyclic")
            N = len(items)
            rng = np.random.default_rng(7)
            pf = np.array([signatures(V[rng.permutation(N)], "cyclic")["fund_share"]
                           for _ in range(400)])
            p = float((1 + (pf >= sg["fund_share"]).sum()) / (1 + len(pf)))
            rec[name] = {"fund_share": round(sg["fund_share"], 4),
                         "perm_mean": round(float(pf.mean()), 4),
                         "p_perm": p,
                         "spectrum": [round(float(x), 4) for x in sg["spectrum"]]}
            print(f"   {name:<18} fund={sg['fund_share']:.3f} "
                  f"perm={pf.mean():.3f} p={p:.3f}")
        results[model] = rec
        print()
    (OUT / "q1_variants.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", OUT / "q1_variants.json")


if __name__ == "__main__":
    main()
