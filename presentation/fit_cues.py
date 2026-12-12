"""Fit the beat boundaries to the narration that was actually recorded.

`retime.py --cues` locates beats by matching the script's first three words. That assumes the
narrator read the script verbatim. In practice the take was partly improvised, so the openings do
not match. This script anchors each beat on a phrase that IS in the recording, then reuses
`retime.rewrite_html` to bake the measured boundaries into index.html.

Anchors are the words as the transcriber heard them, not as the script writes them.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from retime import parse_script, rewrite_html, SCRIPT, HTML  # noqa: E402

TRANSCRIPT = HERE / "_transcript.json"

# beat id -> phrase actually spoken at (or very near) the start of that beat
ANCHORS = {
    "problem":  "a system that improves itself",
    "trap":     "every tool we have",
    "proposal": "so we propose a different question",
    "picture":  "so lets take",
    "scale":    "that shape should not depend",
    "prereg":   "we fixed the answer",
    "control":  "then we tried to apply",
    "weekdays": "then while testing",
    "loop":     "now what is it",
    "dissoc":   "its accuracy never moved",
    "verdict":  "across a dozen models",
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def main() -> None:
    tr = json.loads(TRANSCRIPT.read_text(encoding="utf-8"))
    words = [(w["s"], w["e"], norm(w["w"])) for s in tr["segments"] for w in s["words"]]
    flat = [w[2] for w in words]
    total = words[-1][1]
    print(f"transcript: {len(words)} words, {total:.2f}s")

    starts: dict[str, float] = {}
    for beat, phrase in ANCHORS.items():
        target = [norm(t) for t in phrase.split() if norm(t)]
        hit = None
        for i in range(len(flat) - len(target) + 1):
            if flat[i:i + len(target)] == target:
                hit = words[i][0]
                break
        if hit is None:
            print(f"  ! {beat}: anchor not found  ({phrase!r})")
        else:
            starts[beat] = hit
            print(f"  {beat:<9} {hit:7.2f}s   <- {phrase!r}")

    beats = parse_script(SCRIPT)
    ids = [b[0] for b in beats]
    missing = [b for b in ids if b not in starts]
    if missing:
        raise SystemExit(f"missing anchors for: {missing}")

    # order must follow the script; clamp monotonic in case an anchor drifts
    starts[ids[0]] = 0.0
    prev = -1.0
    for b in ids:
        starts[b] = max(starts[b], prev + 0.5)
        prev = starts[b]

    durs = []
    for i, b in enumerate(ids):
        end = starts[ids[i + 1]] if i + 1 < len(ids) else total
        durs.append(end - starts[b])

    print(f"\n{'#':<3}{'beat':<10}{'start':>8}{'dur':>8}")
    for i, (b, d) in enumerate(zip(ids, durs), 1):
        print(f"{i:<3}{b:<10}{starts[b]:>7.1f}s{d:>7.1f}s")
    print(f"\ntotal {sum(durs):.1f}s ({int(sum(durs)//60)}:{int(sum(durs)%60):02d})")

    HTML.write_text(rewrite_html(durs, beats), encoding="utf-8")
    print(f"wrote {HTML.name}")


if __name__ == "__main__":
    main()
