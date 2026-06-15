#!/usr/bin/env python3
"""
Re-encode video to stay under a max file size (H.264, yuv420p, no audio by default).

Use when uploads require a ceiling (e.g. 250 MB). Prefer CRF-only if you care about
visual quality rather than strict byte caps.

Examples:

  ffmpeg quick small file (silent video):
    ffmpeg -y -i in.mp4 -an -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p \\
      -movflags +faststart out.mp4

  This script (target ~≤ max):
    python3 scripts/reencode_mp4_max_bytes.py \\
      --max-mib 250 -i ../static/videos/gase_project_promo.mp4 -o /tmp/out.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path


def ffprobe_duration_s(path: Path) -> float:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    return float(json.loads(raw)["format"]["duration"])


def has_audio(path: Path) -> bool:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    streams = json.loads(raw).get("streams", [])
    return any(s.get("codec_type") == "audio" for s in streams)


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument(
        "--max-mib",
        type=float,
        default=250.0,
        help="Max total output size using MiB (1024×1024); default 250",
    )
    ap.add_argument(
        "--reserve",
        type=float,
        default=0.93,
        help="Fraction of budget given to elementary stream headroom vs container (0–1)",
    )
    ap.add_argument(
        "--audio-kbps",
        type=int,
        default=0,
        help="If >0 and input has audio, encode AAC at this bitrate; else drop audio (-an)",
    )
    ap.add_argument(
        "--preset",
        type=str,
        default="medium",
        help="x264 preset (fasterdecode: ultrafast..fast ; smaller file: slow..placebo)",
    )
    args = ap.parse_args()

    inp = args.input.expanduser().resolve()
    outp = args.output.expanduser().resolve()
    if not inp.is_file():
        raise FileNotFoundError(inp)

    max_bytes = args.max_mib * 1024 * 1024
    cur = inp.stat().st_size
    if cur <= max_bytes:
        print(f"Already {cur / max_bytes:.1%} of budget ({cur/1024/1024:.2f} MiB ≤ {args.max_mib} MiB).")
        if outp.resolve() != inp.resolve():
            shutil.copy2(inp, outp)
            print("Copied →", outp)
        return

    dur = ffprobe_duration_s(inp)
    if dur <= 0.1:
        raise ValueError("duration too short")

    audio_kb = args.audio_kbps if has_audio(inp) else 0
    usable_bits = max_bytes * args.reserve * 8
    audio_bps = audio_kb * 1000 if audio_kb else 0
    video_bps = max(int(usable_bits / dur - audio_bps), 200_000)
    video_kbps = math.ceil(video_bps / 1000)

    vid_core = [
        "ffmpeg",
        "-y",
        "-i",
        str(inp),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        args.preset,
        "-b:v",
        f"{video_kbps}k",
        "-maxrate",
        f"{max(int(video_kbps * 1.55), video_kbps + 300)}k",
        "-bufsize",
        f"{max(video_kbps * 2, 500)}k",
    ]
    outp.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpd:
        log = str(Path(tmpd) / "ff2p")
        pass1 = vid_core + [
            "-pass",
            "1",
            "-passlogfile",
            log,
            "-an",
            "-f",
            "mp4",
            "/dev/null",
        ]
        pass2 = vid_core + [
            "-pass",
            "2",
            "-passlogfile",
            log,
            "-movflags",
            "+faststart",
        ]
        if audio_kb:
            pass2.extend(["-c:a", "aac", "-b:a", f"{audio_kb}k"])
        else:
            pass2.append("-an")
        pass2.append(str(outp))

        run(pass1)
        run(pass2)

    sz = outp.stat().st_size
    print(f"Done. Output {sz/1024/1024:.2f} MiB (target ceiling {args.max_mib} MiB).")
    if sz > max_bytes * 1.02:
        print(
            "Note: slight overshoot possible; rerun with lower --reserve (e.g. 0.88) "
            "or shorten duration."
        )


if __name__ == "__main__":
    main()
