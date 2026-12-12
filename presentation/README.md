# Presentation — Fixed Rulers (3:00)

A single self-contained HTML file draws every frame of the talk as SVG from **one number: the
time**. No video file, no dependencies, no build step. It renders crisp at any size, it diffs
cleanly in git, and it plays offline.

```
presentation/
  index.html       the animation — open it in a browser
  narration.md     the script, with the exact cue times for your recording
  narration.mp3    ← you add this (not committed; see below)
```

## Watch it now

Open `index.html` in any browser. Click anywhere (or press **space**) to start.

| key | action |
|---|---|
| `space` | play / pause |
| `→` `←` | next / previous beat |
| `r` | restart |
| `h` | toggle the control bar |
| `?t=95` | jump to 1:35 (add `&still=1` for a chrome-free still) |

The presentation is **11 beats on a fixed 180 s timeline**. Arrow keys step beat to beat, which
is how you want to present it live: one press per idea.

## The recording is in

`narration.mp3` is the real take (`WhatsApp Ptt 2026-12-12 at 08.19.17.ogg`), processed:

```
in : Opus 48 kHz mono, 165.75 s, -20.2 LUFS, true peak +0.2 dBTP  (clipping)
out: MP3 44.1 kHz mono 192 kbps, 161.21 s, -17.1 LUFS, true peak -1.7 dBTP
```

Two flubs were cut (`clean_audio.py`), both landing in silence so the joins are clean:
`12.60-13.80` ("That happened." — a repeat) and `125.16-128.50` ("So that's the measuring. That's
the measurement." — a self-correction). That is 4.54 s removed.

The beat boundaries were then **measured from your voice**, not estimated: `fit_cues.py` anchors each
beat on a phrase you actually said, because the take was partly improvised and no longer matched the
script word for word. `sum(BEATS) = 161.21 s` and the MP3 is `161.21 s` — the sync is exact.

## Exporting a video

**Screen-record it.** The clip is 161 s; rendering 3225 frames with headless Chrome on this machine
runs at ~0.45 frames/s, i.e. about **two hours**, because each frame pays a full browser start-up.
A screen capture at 1920x1080 takes three minutes and looks the same. `make_video.py` is here if you
ever want to leave a faster machine running.

## Re-timing to your own voice

The visuals follow the voice, never the other way round. `retime.py` reads `narration.md`, and
writes the beat durations into `index.html`:

```bash
# before recording: estimate from the script at your measured pace
python retime.py --wpm 136

# after recording: exact, from a faster-whisper transcript with word timestamps
python retime.py --cues _transcript.json
```

Current state: **395 words at 136 wpm = 2:59**, inside the AIAF 3-minute limit. The first draft was
490 words = 3:36, which is why it was cut.

`--cues` expects the JSON shape faster-whisper produces with `word_timestamps=True`:

```python
from faster_whisper import WhisperModel
m = WhisperModel("small.en", device="cpu", compute_type="int8")
segs, info = m.transcribe("narration.mp3", language="en", vad_filter=False, word_timestamps=True)
json.dump({"segments": [{"words": [{"w": w.word, "s": w.start, "e": w.end}
                                   for w in s.words]} for s in segs]}, open("_transcript.json", "w"))
```

It locates each beat by matching its first three words, so you can record the whole thing in one
take and let the script find the boundaries.

## Adding the narration

Drop your recording at `presentation/narration.mp3`. The page detects it automatically — the control
bar changes from `audio: —` to `audio: narration.mp3` — and from then on the playhead follows the
audio clock instead of an internal timer. Without the file it plays silently, so you can check the
visual timing first.

Record against the table in [`narration.md`](narration.md): each line has an in/out time and the
beats are hard-coded, so a take that is close to the listed seconds will stay in sync. If a line
runs long, re-record it shorter rather than stretching the video.

The audio file is **not committed** — it is in `.gitignore` so a large MP3 does not bloat the repo.
On GitHub Pages the page simply plays silently until you commit it (or swap it for a hosted URL).

## Exporting a video

Two options, cheapest first.

**1. Screen-record the browser (recommended).** Open the file, press `h` to hide the control bar,
start your recorder, click, let it run 3:00. At 1920×1080 this is visually identical to the browser
and takes one pass. This is what the animation is designed for.

**2. Frame-by-frame (if you need exact, deterministic output).** Every frame is a pure function of
time, so it can be rendered without a running clock:

```bash
# still frames, any time you like
chrome --headless=new --no-sandbox --window-size=1920,1080 \
  --screenshot=frame.png "file:///.../index.html?t=95&still=1"
```

Render a sequence at a chosen fps and mux:

```bash
ffmpeg -framerate 30 -i frame_%05d.png -i narration.mp3 \
       -c:v libx264 -pix_fmt yuv420p -shortest out.mp4
```

## A note on Matinee

This was built to Matinee's model — *a clip is one page and a time value*, every frame drawn from
`t`, kept in git — because that is the right shape for a talk that lives in a repository. Matinee
itself is a Claude Code plugin (`/plugin marketplace add agencyenterprise/matinee`) and is not
installed in this environment; the format was reproduced directly instead. If you later add
Matinee, this clip's beat structure ports over unchanged.

## Style

Dark, high-contrast, one accent colour per idea: blue for the domain's algebra, green for a result
that holds, amber for a chain, red for the thing that broke. Numbers are monospace so they read at
a glance. The last line is the whole project: *the ruler measures. it does not save.*
