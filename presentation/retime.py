"""Re-time the animation to the narrator's actual pace.

The visuals are cheap to regenerate; the voice is not. So the audio drives the timing, never the
reverse: this script reads `narration.md`, estimates each beat's duration from its word count at the
measured speaking rate, and rewrites the `BEATS` array inside `index.html`.

Two modes:

  # estimate from the script at a measured pace (use before recording)
  python retime.py --wpm 136

  # exact, from a faster-whisper transcript that has word timestamps (use after recording)
  python retime.py --cues transcript.json

`--cues` expects {"segments":[{"words":[{"w":..., "s":..., "e":...}]}]} — the shape faster-whisper
produces with word_timestamps=True. It finds where each beat's first words occur and uses the real
boundaries.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "narration.md"
HTML = HERE / "index.html"
PAUSE = 0.45          # silence inserted between beats, seconds


def parse_script(path: Path) -> list[tuple[str, int, str]]:
    """Return [(beat_id, word_count, text)] in order."""
    raw = path.read_text(encoding="utf-8")
    # tolerant of the separator: "## beat-01 - problem", "## beat-01 · problem", en/em dashes
    blocks = re.split(r"^## beat-(\d+)\s*[\-–—·]\s*(\w+)\s*$", raw, flags=re.M)
    beats = []
    # blocks = [preamble, "01", "problem", text, "02", "trap", text, ...]
    for i in range(1, len(blocks), 3):
        ident = blocks[i + 1].strip()
        text = blocks[i + 2]
        text = text.split("\n---")[0]
        text = re.sub(r"[*_`#]", "", text).strip()
        n = len(text.split())
        beats.append((ident, n, " ".join(text.split())))
    if not beats:
        raise SystemExit(f"could not parse any '## beat-NN · id' headers in {path}")
    return beats


def from_words(beats, wpm: float) -> list[float]:
    """duration_i = words_i / wpm * 60 + pause, with the last beat's pause folded in."""
    out = []
    for _, n, _ in beats:
        out.append(n / wpm * 60 + PAUSE)
    return out


def locate_cues(beats, transcript: dict) -> list[float]:
    """Find each beat's start time by matching its first 3 words in the transcript."""
    words = []
    for seg in transcript.get("segments", []):
        for w in seg.get("words", []):
            words.append((w["s"], w["e"], re.sub(r"[^a-z]", "", w["w"].lower())))
    if not words:
        raise SystemExit("transcript has no word timestamps")
    total = words[-1][1]
    norm = [w[2] for w in words]

    starts = []
    for ident, _, text in beats:
        head = [re.sub(r"[^a-z]", "", t.lower()) for t in text.split()[:3]]
        found = None
        for i in range(len(norm) - 2):
            if norm[i:i + 3] == head:
                found = words[i][0]
                break
        starts.append(found)
    # fill any miss with a proportional guess, and report it
    missing = [beats[i][0] for i, s in enumerate(starts) if s is None]
    for i, s in enumerate(starts):
        if s is not None:
            continue
        prev = next((starts[j] for j in range(i - 1, -1, -1) if starts[j] is not None), 0.0)
        nxt = next((starts[j] for j in range(i + 1, len(starts)) if starts[j] is not None), total)
        starts[i] = (prev + nxt) / 2
    if missing:
        print(f"  ! could not locate {len(missing)} beat(s), interpolated: {', '.join(missing)}")
    starts[0] = starts[0] if starts[0] is not None else 0.0
    durs = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)] + [total - starts[-1]]
    return durs


def rewrite_html(durs: list[float], beats) -> str:
    ids = [b[0] for b in beats]
    body = ",\n".join(f'  {{id:"{i}", dur:{d:.2f}}}' for i, d in zip(ids, durs))
    new = "const BEATS=[\n" + body + ",\n];"
    html = HTML.read_text(encoding="utf-8")
    pat = re.compile(r"const BEATS=\[.*?\];", re.S)
    if not pat.search(html):
        raise SystemExit("could not find the BEATS array in index.html")
    return pat.sub(lambda _: new, html, count=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wpm", type=float, default=136.0)
    ap.add_argument("--cues", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    beats = parse_script(SCRIPT)
    total_words = sum(b[1] for b in beats)
    print(f"script: {len(beats)} beats, {total_words} words")

    if a.cues:
        durs = locate_cues(beats, json.loads(a.cues.read_text(encoding="utf-8")))
        mode = f"measured from {a.cues.name}"
    else:
        durs = from_words(beats, a.wpm)
        mode = f"estimated at {a.wpm:.0f} wpm + {PAUSE}s pauses"

    total = sum(durs)
    print(f"timing: {mode}  ->  total {total:.1f}s ({int(total//60)}:{int(total%60):02d})\n")
    print(f"{'#':<3}{'beat':<12}{'words':>6}{'start':>9}{'dur':>8}")
    t = 0.0
    for i, ((ident, n, _), d) in enumerate(zip(beats, durs), 1):
        print(f"{i:<3}{ident:<12}{n:>6}{t:>8.1f}s{d:>7.1f}s")
        t += d

    if total > 182:
        print(f"\n  ! {total:.0f}s is over the 3-minute limit — trim ~{int((total-180)*a.wpm/60)} words")
    if a.dry_run:
        print("\n(dry run, index.html untouched)")
        return
    HTML.write_text(rewrite_html(durs, beats), encoding="utf-8")
    print(f"\nwrote {HTML.name} — beats re-timed")


if __name__ == "__main__":
    main()
