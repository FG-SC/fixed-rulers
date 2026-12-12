"""Remove the two flubs from the narration and re-derive every beat boundary.

Cuts (verified against word-level timestamps, both land in silence so the joins are clean):
  12.60 -> 13.80    removes "That happened."  (a repeat of "what happened")
 125.16 -> 128.50   removes "So that's the measuring. That's the measurement."  (self-correction)

Every timestamp after a cut shifts by the cumulative amount removed, so the beat boundaries are
recomputed from the mapping rather than re-transcribed.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "narration_raw.wav"
CLEAN = HERE / "narration_clean.wav"
MP3 = HERE / "narration.mp3"
HTML = HERE / "index.html"

CUTS = [(12.60, 13.80), (125.16, 128.50)]

# beat starts measured on the ORIGINAL audio
ORIG_STARTS = {
    "problem": 0.0, "trap": 14.68, "proposal": 27.24, "picture": 43.60, "scale": 64.48,
    "prereg": 72.54, "control": 83.58, "weekdays": 102.06, "loop": 129.14,
    "dissoc": 137.40, "verdict": 154.88,
}


def remap(t: float) -> float:
    """Map an original-audio time to the cut-audio time."""
    shift = 0.0
    for a, b in CUTS:
        if t >= b:
            shift += b - a
        elif t > a:                      # inside a cut: clamp to the cut point
            shift += t - a
            t = a
            break
    return t - shift


def main() -> None:
    # ---- cut: parts concatenated in order
    parts = []
    prev = 0.0
    for a, b in CUTS:
        parts.append((prev, a))
        prev = b
    parts.append((prev, None))

    flt = ";".join(
        f"[0:a]atrim=start={a}:{'end=' + str(b) if b else ''},asetpts=PTS-STARTPTS[p{i}]"
        for i, (a, b) in enumerate(parts)
    )
    flt += ";" + "".join(f"[p{i}]" for i in range(len(parts)))
    flt += f"concat=n={len(parts)}:v=0:a=1[out]"
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(RAW),
           "-filter_complex", flt, "-map", "[out]",
           "-c:a", "pcm_s16le", str(CLEAN)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("cut failed: " + r.stderr[:400])

    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(CLEAN)],
                               capture_output=True, text=True).stdout.strip())
    print(f"cut audio: {dur:.2f}s  (removed {sum(b-a for a,b in CUTS):.2f}s)")

    # ---- two-pass loudness normalisation to -16 LUFS, true peak -1.5
    L = "loudnorm=I=-16:TP=-1.5:LRA=11"
    p = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(CLEAN), "-af", L + ":print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p.stderr, re.S)
    d = json.loads(m.group(0))
    L2 = (f"{L}:measured_I={d['input_i']}:measured_TP={d['input_tp']}"
          f":measured_LRA={d['input_lra']}:measured_thresh={d['input_thresh']}"
          f":offset={d['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(CLEAN),
                    "-af", L2, "-ac", "1", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", "192k", str(MP3)],
                   capture_output=True, text=True)
    print(f"wrote {MP3.name}  ({MP3.stat().st_size/1024:.0f} KB)")

    # ---- re-derive the beat table and bake it into the animation
    ids = list(ORIG_STARTS)
    starts = [remap(ORIG_STARTS[b]) for b in ids]
    starts[0] = 0.0
    durs = [starts[i + 1] - starts[i] for i in range(len(ids) - 1)] + [dur - starts[-1]]

    print(f"\n{'#':<3}{'beat':<10}{'start':>8}{'dur':>8}")
    for i, (b, s, d_) in enumerate(zip(ids, starts, durs), 1):
        print(f"{i:<3}{b:<10}{s:>7.1f}s{d_:>7.1f}s")
    print(f"\ntotal {sum(durs):.2f}s ({int(sum(durs)//60)}:{int(sum(durs)%60):02d})")

    body = ",\n".join(f'  {{id:"{b}", dur:{d_:.2f}}}' for b, d_ in zip(ids, durs))
    html = HTML.read_text(encoding="utf-8")
    html = re.sub(r"const BEATS=\[.*?\];", lambda _: "const BEATS=[\n" + body + ",\n];",
                  html, count=1, flags=re.S)
    HTML.write_text(html, encoding="utf-8")
    print(f"wrote {HTML.name}")


if __name__ == "__main__":
    main()
