"""Render the animation to MP4 with the recorded narration.

Every frame is a pure function of one number (t), so headless Chrome is asked for an exact time
rather than a screen recording being captured. Deterministic, and it matches the studio exactly.

Blocks on .ps1 script execution on this machine, hence Python.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
FRAMES = HERE / "_frames"
MP3 = HERE / "narration.mp3"
OUT = HERE / "fixed-rulers-3min.mp4"


def total_seconds() -> float:
    html = (HERE / "index.html").read_text(encoding="utf-8")
    return sum(float(x) for x in re.findall(r"dur:([0-9.]+)", html))


def shoot(i: int, fps: float, url: str) -> bool:
    out = FRAMES / f"f{i:05d}.png"
    if out.exists() and out.stat().st_size > 5000:
        return True
    subprocess.run(
        [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
         "--mute-audio", "--no-first-run", "--disable-extensions",
         "--disable-background-networking", "--disable-sync", "--renderer-process-limit=1",
         "--disable-features=Translate,BackForwardCache,MediaRouter",
         "--window-size=1920,1080", "--virtual-time-budget=1200",
         f"--screenshot={out}", f"{url}?t={i / fps}&still=1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out.exists() and out.stat().st_size > 5000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()

    total = total_seconds()
    n = int(total * a.fps) + 1
    url = "file:///" + str(HERE / "index.html").replace("\\", "/")
    print(f"total={total:.2f}s  fps={a.fps}  frames={n}  parallel={a.parallel}", flush=True)

    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir(parents=True)

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        for ok in ex.map(lambda i: shoot(i, a.fps, url), range(n)):
            done += 1
            if not ok:
                print(f"  frame {done - 1} FAILED", flush=True)
            if done % 200 == 0:
                el = time.time() - t0
                eta = el / done * (n - done)
                print(f"  {done}/{n}  {el:.0f}s elapsed, ~{eta / 60:.0f} min left", flush=True)

    got = len(list(FRAMES.glob("*.png")))
    print(f"rendered {got}/{n} in {time.time() - t0:.0f}s", flush=True)
    if got < n * 0.99:
        print("WARNING: missing frames", flush=True)

    cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", str(a.fps),
           "-i", str(FRAMES / "f%05d.png"), "-i", str(MP3),
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(OUT)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("ffmpeg failed:", r.stderr[:600], flush=True)
        sys.exit(1)
    print(f"wrote {OUT.name}  ({OUT.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
