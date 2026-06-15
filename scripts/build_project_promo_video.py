#!/usr/bin/env python3
"""
Assemble a project promo video from gase-page static assets:
  1) Title card (expanded GASE name)
  2) Pipeline figure (image only — no overlays)
  3) Living Room & Sundries 3D Gaussian scene demos, with captions
  4) Generated objects: Trellis white‑BG clips (three GLBs per scene; vertical turntable + tri‑panel)
  5) Optional experimental results still (``images/experiment.png``) — only when dialogue has **8** lines
  6) Sim2Real demonstrations with task captions
  7) Final pass (default): mix ``static/dialogue/1.mp3``…``N.mp3`` (``N`` = 7 or 8) onto the timeline
     at the absolute times in ``static/dialogue/dialogue.md``, and burn matching ASS subtitles.

  **7 lines** (default): line 6 = ``experiment.png`` still (``6.mp3``), line 7 = all Sim2Real clips (``7.mp3``).
  **8 lines**: experiment still for line 6, then first Sim2Real clip (line 7), then remaining clips (line 8).

  Sim2Real clips: bottle + coke only (``sim2real/cup.mp4`` is excluded).

Requires: **ffmpeg**, **ffprobe**, and the **GASE** Conda environment (CUDA + Trellis
stack + trimesh) — object clips use the same orbit renderer style as
``GASE/generate_from_images.py`` (``MeshRenderer`` + white-background composite).

Run (**recommended**):

``conda activate GASE && python3 scripts/build_project_promo_video.py --out ../static/videos/gase_project_promo.mp4``

Silent video only (no narration): add ``--skip-dialogue``.
"""


from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

FONT_DEFAULT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, H, FPS = 1920, 1080, 30

SCRIPT_DIR = Path(__file__).resolve().parent
WHITE_ORBIT_SCRIPT = SCRIPT_DIR / "render_glb_white_orbit_trellis.py"


def get_white_orbit_render():
    """Load Trellis white-orbit renderer (reload script each build so edits & flags apply)."""
    import importlib.util

    if not WHITE_ORBIT_SCRIPT.is_file():
        raise FileNotFoundError(WHITE_ORBIT_SCRIPT)
    spec = importlib.util.spec_from_file_location("gase_white_orbit", WHITE_ORBIT_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load render_glb_white_orbit_trellis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render_glbs_white_orbit_mp4

GASE_TITLE_LINES = (
    "GASE: Gaussian Splatting–Based Automated System",
    "for Reconstructing Embodied-Simulation Environments",
)


def _subtitle_escape(s: str) -> str:
    """Escape FFmpeg drawtext text inside single quotes."""
    return s.replace("\\", "\\\\").replace("'", "\\'").replace("%", "\\%").replace(":", "\\:")


def _euler_deg_cache_tag(rx: float, ry: float, rz: float) -> str:
    def one(v: float) -> str:
        i = int(round(float(v) * 100))
        return ("n" if i < 0 else "p") + str(abs(i))

    return f"x{one(rx)}y{one(ry)}z{one(rz)}"


def turntable_cache_path(
    cache_root: Path,
    glb_paths: list[Path],
    frames: int,
    resolution: int,
    camera_r: float,
    mesh_rx_deg: float,
    mesh_ry_deg: float,
    mesh_rz_deg: float,
) -> Path:
    mtime = max(p.stat().st_mtime_ns for p in glb_paths)
    stem_key = "_".join(p.stem for p in glb_paths)
    rtag = int(round(float(camera_r) * 100))
    ekey = _euler_deg_cache_tag(mesh_rx_deg, mesh_ry_deg, mesh_rz_deg)
    return cache_root / (
        f"TTY4_{ekey}_r{rtag}_{mtime}_f{frames}_res{resolution}_{stem_key}.mp4"
    )


def segment_three_line_title(
    out_path: Path,
    duration: float,
    fontfile: str,
    line1: str,
    line2: str,
    line3: str = "",
    *,
    bg: str = "#ffffff",
    color1: str = "#111827",
    color2: str = "#1f2937",
    color3: str = "#374151",
) -> None:
    """
    One or more non-empty title lines, vertically centered as a block.
    Omit line3 by passing \"\" for a two-line card.
    """
    fesc = escape_filter_path(fontfile)
    c = _lavfi_color(bg)

    specs: list[tuple[str, str, int]] = []
    if line1.strip():
        specs.append((line1, color1, 60))
    if line2.strip():
        specs.append((line2, color2, 34))
    if line3.strip():
        specs.append((line3, color3, 34))
    if not specs:
        raise ValueError("at least one non-empty title line required")

    n = len(specs)
    parts: list[str] = []

    # y-offsets from vertical center — tuned for two or three lines on 1080p
    if n == 1:
        tpl = ["(h-text_h)/2"]
    elif n == 2:
        tpl = ["(h-text_h)/2-55", "(h-text_h)/2+48"]
    else:
        tpl = ["(h-text_h)/2-95", "(h-text_h)/2-5", "(h-text_h)/2+55"]

    for (text_raw, color, fz), ys in zip(specs, tpl):
        escaped = _subtitle_escape(text_raw)
        parts.append(
            f"drawtext=fontfile={fesc}:text='{escaped}':fontsize={fz}:fontcolor={color}:"
            f"x=(w-text_w)/2:y={ys}"
        )

    vf = ",".join(parts)
    run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={c}:s={W}x{H}:r={FPS}",
            "-vf",
            vf,
            "-t",
            str(duration),
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ]
    )


def segment_image_plain(
    out_path: Path,
    image: Path,
    duration: float,
    *,
    fontfile: str | None = None,
    top_title: str | None = None,
) -> None:
    """
    Still image scaled to 1080p letterbox. Optional ``top_title`` (centered near top)
    so the segment is visually distinct from neighbouring clips.
    """
    vf_base = (
        f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black"
    )
    if not top_title:
        vf = vf_base
        run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(image),
                "-vf",
                vf,
                "-t",
                str(duration),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(FPS),
                str(out_path),
            ]
        )
        return

    if fontfile is None:
        raise ValueError("fontfile is required when top_title is set")

    title_tmp = write_textfile(top_title)
    tf = escape_filter_path(title_tmp)
    ff = escape_filter_path(fontfile)
    vf = (
        f"{vf_base},"
        f"drawtext=fontfile={ff}:textfile={tf}:fontsize=52:fontcolor=white:"
        f"x=(w-text_w)/2:y=46:borderw=3:bordercolor=black@0.92:reload=1"
    )
    try:
        run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(image),
                "-vf",
                vf,
                "-t",
                str(duration),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(FPS),
                str(out_path),
            ]
        )
    finally:
        os.unlink(title_tmp)


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def which_or_raise(name: str) -> str:
    path = subprocess.check_output(["which", name], text=True).strip()
    if not path:
        raise FileNotFoundError(name)
    return path


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def write_textfile(content: str) -> str:
    fd, name = tempfile.mkstemp(suffix=".txt", text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    return name


def escape_filter_path(p: str) -> str:
    """Escape path for use inside ffmpeg filter strings (replace \\ and :)."""
    return p.replace("\\", "\\\\").replace(":", "\\:")


def _lavfi_color(bg: str) -> str:
    """Map CSS-like hex to ffmpeg lavfi color (e.g. #0f172a -> 0x0f172a)."""
    if bg.startswith("#") and len(bg) == 7:
        return f"0x{bg[1:]}"
    return bg


def segment_solid_text(
    out_path: Path,
    duration: float,
    fontfile: str,
    line1: str,
    line2: str | None,
    subtitle: str | None = None,
    bg: str = "black",
) -> None:
    f = escape_filter_path(fontfile)
    c = _lavfi_color(bg)
    parts = [
        f"drawtext=fontfile={f}:text='{line1}':fontsize=92:fontcolor=white:"
        f"x=(w-text_w)/2:y=(h-text_h)/2-80"
    ]
    if line2:
        parts.append(
            f"drawtext=fontfile={f}:text='{line2}':fontsize=44:fontcolor=#e2e8f0:"
            f"x=(w-text_w)/2:y=(h-text_h)/2+40"
        )
    if subtitle:
        parts.append(
            f"drawtext=fontfile={f}:text='{subtitle}':fontsize=34:fontcolor=#cbd5e1:"
            f"x=(w-text_w)/2:y=h-90"
        )
    vf = ",".join(parts)
    run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={c}:s={W}x{H}:r={FPS}",
            "-vf",
            vf,
            "-t",
            str(duration),
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ]
    )


def segment_image_hold(
    out_path: Path,
    image: Path,
    duration: float,
    fontfile: str,
    top_label: str,
    bottom_caption: str,
) -> None:
    f = escape_filter_path(fontfile)
    top_tf = write_textfile(top_label)
    bot_tf = write_textfile(bottom_caption)
    top_f = escape_filter_path(top_tf)
    bot_f = escape_filter_path(bot_tf)
    try:
        vf = (
            f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"drawtext=fontfile={f}:textfile={top_f}:fontsize=46:fontcolor=white:"
            f"x=40:y=40:reload=1,"
            f"drawtext=fontfile={f}:textfile={bot_f}:fontsize=32:fontcolor=#f1f5f9:"
            f"x=40:y=h-100:reload=1"
        )
        run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(image),
                "-vf",
                vf,
                "-t",
                str(duration),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(FPS),
                str(out_path),
            ]
        )
    finally:
        os.unlink(top_tf)
        os.unlink(bot_tf)


def segment_video_top_caption_only(
    out_path: Path,
    video: Path,
    fontfile: str,
    caption: str,
    max_duration: float,
    *,
    fontsize: int = 42,
    x_margin: int = 40,
    y_from_top: int = 48,
) -> None:
    """Single top-left caption (scene name · tag) — keeps bottom clear for dialogue mux."""
    f = escape_filter_path(fontfile)
    dur = min(max_duration, ffprobe_duration(video))
    cap_tf = write_textfile(caption)
    cap_f = escape_filter_path(cap_tf)
    try:
        vf = (
            f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"drawtext=fontfile={f}:textfile={cap_f}:fontsize={fontsize}:fontcolor=white:"
            f"x={x_margin}:y={y_from_top}:reload=1"
        )
        run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video),
                "-vf",
                vf,
                "-t",
                str(dur),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(FPS),
                str(out_path),
            ]
        )
    finally:
        os.unlink(cap_tf)


def segment_side_by_side_comparison(
    out_path: Path,
    left_video: Path,
    right_video: Path,
    fontfile: str,
    caption: str,
    max_scene_duration: float,
) -> float:
    """
    Horizontal split: LEFT | RIGHT scaled to (W/2)×H, padded, duration=min(L,R,cap).
    Single top-left caption. Returns encoded duration (seconds).
    """
    if not left_video.is_file():
        raise FileNotFoundError(left_video)
    if not right_video.is_file():
        raise FileNotFoundError(right_video)
    dl = ffprobe_duration(left_video)
    dr = ffprobe_duration(right_video)
    dur = min(dl, dr, float(max_scene_duration))
    half_w = W // 2
    f = escape_filter_path(fontfile)
    cap_tf = write_textfile(caption)
    cap_f = escape_filter_path(cap_tf)
    try:
        fc = (
            f"[0:v]trim=start=0:duration={dur},setpts=PTS-STARTPTS,"
            f"scale={half_w}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={half_w}:{H}:(ow-iw)/2:(oh-ih)/2:color=black[l];"
            f"[1:v]trim=start=0:duration={dur},setpts=PTS-STARTPTS,"
            f"scale={half_w}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={half_w}:{H}:(ow-iw)/2:(oh-ih)/2:color=black[r];"
            f"[l][r]hstack=inputs=2[hv];"
            f"[hv]drawtext=fontfile={f}:textfile={cap_f}:fontsize=42:fontcolor=white:"
            f"x=40:y=48:reload=1[outv]"
        )
        run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(left_video),
                "-i",
                str(right_video),
                "-filter_complex",
                fc,
                "-map",
                "[outv]",
                "-t",
                str(dur),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(FPS),
                str(out_path),
            ]
        )
    finally:
        os.unlink(cap_tf)
    return dur


def dialogue_text_lines(md_path: Path) -> list[str]:
    """Body text lines from dialogue.md in order (preserve wording)."""
    return [txt for (_, _, txt) in parse_dialogue_md(md_path)]


def write_dialogue_md_spans(
    md_path: Path,
    spans: list[tuple[float, float]],
    texts: list[str],
) -> None:
    """Rewrite dialogue.md with new time spans; same texts count as spans."""
    if len(spans) != len(texts):
        raise ValueError("spans and texts length mismatch")

    def fmt_t(x: float) -> str:
        s = f"{x:.4f}".rstrip("0").rstrip(".")
        return f"{s}s"

    lines = [f"{fmt_t(a)}~{fmt_t(b)}: {tx}" for (a, b), tx in zip(spans, texts)]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_dialogue_timeline_spans_from_segment_durations(
    durs: list[float],
    *,
    title_seconds: float,
    pipeline_seconds: float,
    include_experiment_still: bool,
    dialogue_line_count: int,
    num_sim2real_clips: int,
    first_voice_start_sec: float = 1.0,
) -> list[tuple[float, float]]:
    """
    Segment indices (``durs``):
      0 title, 1 pipeline, 2–5 scene dual×4, 6–7 objects,
      [8 experiment still if included],
      then ``num_sim2real_clips`` Sim2Real segments.
    """
    need = 8 + int(num_sim2real_clips)
    if include_experiment_still:
        need += 1
    if len(durs) < need:
        raise ValueError(
            f"need ≥{need} segments (experiment still = {include_experiment_still}); got {len(durs)}"
        )
    if include_experiment_still and dialogue_line_count not in (7, 8):
        raise ValueError(
            f"with experiment still, dialogue.md must have 7 or 8 lines; got {dialogue_line_count}"
        )
    if not include_experiment_still and dialogue_line_count != 7:
        raise ValueError(
            f"without experiment still, dialogue.md must have 7 lines; got {dialogue_line_count}"
        )
    t0_voice = float(first_voice_start_sec)
    tl = title_seconds
    if tl <= 0:
        raise ValueError("title_seconds must be positive")
    line1 = (min(t0_voice, tl), tl)

    tp = pipeline_seconds
    line2 = (tl, tl + tp)

    scene_start = tl + tp
    d_lr_pair = float(durs[2] + durs[3])
    line3 = (scene_start, scene_start + d_lr_pair)

    sund_start = scene_start + d_lr_pair
    d_sund_pair = float(durs[4] + durs[5])
    line4 = (sund_start, sund_start + d_sund_pair)

    obj_start = sund_start + d_sund_pair
    obj_block = float(durs[6] + durs[7])
    line5 = (obj_start, obj_start + obj_block)

    total = float(sum(durs))

    if include_experiment_still:
        exp_start = obj_start + obj_block
        exp_dur = float(durs[8])
        line6 = (exp_start, exp_start + exp_dur)

        rob_start = exp_start + exp_dur
        if dialogue_line_count == 7:
            line7 = (rob_start, total)
            return [line1, line2, line3, line4, line5, line6, line7]

        d_robot0 = float(durs[9])
        line7 = (rob_start, rob_start + d_robot0)
        line8 = (rob_start + d_robot0, total)
        return [line1, line2, line3, line4, line5, line6, line7, line8]

    rob_start = obj_start + obj_block
    d_robot0 = float(durs[8])
    line6 = (rob_start, rob_start + d_robot0)
    line7 = (rob_start + d_robot0, total)
    return [line1, line2, line3, line4, line5, line6, line7]


def segment_video_top_left_two_lines(
    out_path: Path,
    video: Path,
    fontfile: str,
    top_line: str,
    second_line: str,
    max_duration: float,
    *,
    top_fs: int = 40,
    second_fs: int = 30,
    x_margin: int = 40,
    y_top: int = 44,
    gap_after_top_px: int = 10,
) -> None:
    """
    Sim2Real block: first line top-left, second line directly below (also left-aligned).
    """
    f = escape_filter_path(fontfile)
    dur = min(max_duration, ffprobe_duration(video))
    t1 = write_textfile(top_line)
    t2 = write_textfile(second_line)
    f1 = escape_filter_path(t1)
    f2 = escape_filter_path(t2)
    try:
        y_second = y_top + top_fs + gap_after_top_px
        vf = (
            f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"drawtext=fontfile={f}:textfile={f1}:fontsize={top_fs}:fontcolor=white:"
            f"x={x_margin}:y={y_top}:reload=1,"
            f"drawtext=fontfile={f}:textfile={f2}:fontsize={second_fs}:fontcolor=#e2e8f0:"
            f"x={x_margin}:y={y_second}:reload=1"
        )
        run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video),
                "-vf",
                vf,
                "-t",
                str(dur),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(FPS),
                str(out_path),
            ]
        )
    finally:
        os.unlink(t1)
        os.unlink(t2)


def concat_segments(segment_paths: list[Path], out_path: Path) -> None:
    list_file = write_textfile(
        "\n".join(f"file '{p.resolve()}'" for p in segment_paths)
    )
    try:
        run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                list_file,
                "-c",
                "copy",
                str(out_path),
            ]
        )
    finally:
        os.unlink(list_file)


_DIALOGUE_LINE_RE = re.compile(
    r"^\s*([\d.]+)\s*s\s*~\s*([\d.]+)\s*s\s*:\s*(.*)\s*$", re.IGNORECASE
)
_DIALOGUE_LINE_FINAL_RE = re.compile(
    r"^\s*([\d.]+)\s*s\s*~\s*final\s*:\s*(.*)\s*$",
    re.IGNORECASE,
)


def parse_dialogue_md(md_path: Path) -> list[tuple[float, float, str]]:
    """Parse static/dialogue/dialogue.md into (start_s, end_s, text) rows."""
    raw = md_path.read_text(encoding="utf-8")
    rows: list[tuple[float, float, str]] = []
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _DIALOGUE_LINE_RE.match(line)
        if m:
            rows.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
            continue
        m2 = _DIALOGUE_LINE_FINAL_RE.match(line)
        if m2:
            rows.append((float(m2.group(1)), float("inf"), m2.group(2).strip()))
            continue
        raise ValueError(f"Unrecognized dialogue.md line (use T0s~T1s: or T0s~final:): {line!r}")
    if not rows:
        raise ValueError(f"No dialogue lines parsed from {md_path}")
    return rows


def seconds_to_ass_time(t: float) -> str:
    """ASS timestamp H:MM:SS.cc (centiseconds)."""
    if t < 0:
        t = 0.0
    cs = int(round(t * 100.0))
    h = cs // 360000
    cs %= 360000
    m = cs // 6000
    cs %= 6000
    s = cs // 100
    cs %= 100
    return f"{int(h)}:{int(m):02d}:{int(s):02d}.{int(cs):02d}"


def _wrap_ass_text(text: str, width: int = 76) -> str:
    words = text.split()
    if not words:
        return text
    lines: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        add = len(w) + (1 if cur else 0)
        if cur and cur_len + add > width:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += add
    if cur:
        lines.append(" ".join(cur))
    return r"\N".join(lines)


def _escape_ass_text(text: str) -> str:
    """Escape ASS override braces; keep ``\\N`` line breaks intact (do not double backslashes)."""
    return text.replace("{", r"\{").replace("}", r"\}")


def write_dialogue_ass(
    path: Path,
    entries: list[tuple[float, float, str]],
    video_duration: float,
    *,
    font_name: str = "DejaVu Sans",
) -> None:
    """
    Write ASS subtitle cues from dialogue.md: each line uses [t0, t1] from the file.

    These times are independent of narration track length (.mp3): if narration ends before t1, the
    subtitle still shows until t1 (or until the video file ends, whichever comes first).
    """
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},38,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,2,2,2,40,40,50,0

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for t0, t1, text in entries:
        te = min(t1, video_duration)
        ts = min(max(t0, 0.0), video_duration)
        if ts >= te - 0.05:
            continue
        wrapped = _wrap_ass_text(text)
        et = _escape_ass_text(wrapped)
        events.append(
            f"Dialogue: 0,{seconds_to_ass_time(ts)},{seconds_to_ass_time(te)},"
            f"Default,,0,0,0,,{et}"
        )
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def sorted_dialogue_audio_files(
    dialogue_dir: Path,
    extension: str = "mp3",
    *,
    max_index: int | None = None,
) -> list[Path]:
    pattern = f"*.{extension.lstrip('.')}"
    files = [p for p in dialogue_dir.glob(pattern) if p.is_file()]
    if not files:
        return []

    def sort_key(p: Path) -> tuple[int, str]:
        stem = p.stem
        return (int(stem), stem) if stem.isdigit() else (10**9, p.name)

    out = sorted(files, key=sort_key)
    if max_index is not None:
        out = [p for p in out if p.stem.isdigit() and int(p.stem) <= max_index]
    return out


# 对白混音：可选从每条 .mp3 内某秒起再截取（文件名 1…7 或 1…8 ↔ dialogue.md）。
# 默认为空：从每个文件开头直接使用，不跳过。
DIALOGUE_M4A_SRC_TRIM_START_SEC: dict[int, float] = {
}


def mux_dialogue_audio_and_subtitles(
    silent_video: Path,
    out_path: Path,
    dialogue_entries: list[tuple[float, float, str]],
    audio_paths: list[Path],
    fontname_hint: str,
) -> None:
    """
    Burn ASS subtitles and mix numbered dialogue narration clips (.mp3) at absolute timeline
    positions from dialogue.md. Expect len(audio_paths) == len(dialogue_entries).

    Audio is trimmed longer than ``[t0,t1]`` to avoid bleed; shorter narration
    leaves silence until ``t1``. Optional in-file trims: see
    ``DIALOGUE_M4A_SRC_TRIM_START_SEC`` (per track index = ``N.mp3``).
    Subtitles span full dialogue windows from the md file (clip to video end only).
    """
    if len(audio_paths) != len(dialogue_entries):
        raise ValueError(
            f"Need one narration file per dialogue line: got {len(audio_paths)} audio files, "
            f"{len(dialogue_entries)} dialogue lines"
        )
    video_d = ffprobe_duration(silent_video)
    ass_path = silent_video.parent / "_dialogue_mux.ass"
    write_dialogue_ass(
        ass_path,
        dialogue_entries,
        video_d,
        font_name=fontname_hint.replace(" Bold", "").replace("-Bold", "") or "DejaVu Sans",
    )
    esc_ass = escape_filter_path(str(ass_path.resolve()))
    sub_chain = f"[0:v]subtitles=filename={esc_ass}"
    n = len(audio_paths)
    fc_parts: list[str] = []
    labels: list[str] = []
    for i, ((t0, t1, _), apath) in enumerate(zip(dialogue_entries, audio_paths)):
        window = max(0.0, t1 - t0)
        track_no = i + 1
        src_start = float(DIALOGUE_M4A_SRC_TRIM_START_SEC.get(track_no, 0.0))
        total = ffprobe_duration(apath)
        available = max(0.0, total - src_start)
        clip = min(available, window)
        if clip < 0.001:
            raise ValueError(
                f"No audio left after in-file trim ({src_start}s) for dialogue track "
                f"{track_no} ({apath.name}); file duration≈{total:.3f}s, window≤{window:.3f}s"
            )
        d_ms = int(round(t0 * 1000.0))
        label = f"adx{i}"
        labels.append(f"[{label}]")
        fc_parts.append(
            f"[{i + 1}:a]atrim=start={src_start}:duration={clip},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"adelay={d_ms}|{d_ms}[{label}]"
        )
    mix_in = "".join(labels)
    fc_parts.append(
        f"{mix_in}amix=inputs={n}:normalize=0:dropout_transition=0:duration=longest[amix0]"
    )
    fc_parts.append(
        f"[amix0]apad=whole_dur={video_d}[apad0];"
        f"[apad0]atrim=end={video_d},asetpts=PTS-STARTPTS[aout]"
    )
    fc_parts.append(f"{sub_chain}[vout]")

    filter_complex = ";".join(fc_parts)
    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-i",
        str(silent_video),
    ]
    for p in audio_paths:
        cmd.extend(["-i", str(p)])
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            str(video_d),
            str(out_path),
        ]
    )
    run(cmd)
    try:
        ass_path.unlink()
    except OSError:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--static-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "static",
        help="gase-page/static directory",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "static"
        / "videos"
        / "gase_project_promo.mp4",
    )
    ap.add_argument("--title-seconds", type=float, default=5.0)
    ap.add_argument("--pipeline-seconds", type=float, default=12.0)
    ap.add_argument(
        "--dialogue-dir",
        type=Path,
        default=None,
        help="Directory with dialogue.md + 1.mp3 … 7.mp3 (or … 8.mp3 if using experiment slide)",
    )
    ap.add_argument(
        "--experiment-image",
        type=Path,
        default=None,
        help=(
            "Still for experimental-results segment "
            "(default: <static>/images/experiment.png)"
        ),
    )
    ap.add_argument(
        "--experiment-seconds",
        type=float,
        default=8.0,
        help="Duration of experiment still segment (dialogue line 6; e.g. 47s–55s)",
    )
    ap.add_argument(
        "--skip-dialogue",
        action="store_true",
        help="Do not mix narration or burn dialogue subtitles (silent H.264 concat only)",
    )
    ap.add_argument("--scene-clip-seconds", type=float, default=7.0)
    ap.add_argument("--robot-clip-seconds", type=float, default=12.0)
    ap.add_argument(
        "--object-clip-seconds",
        type=float,
        default=5.5,
        help="Trim each labeled object turntable clip to this duration",
    )
    ap.add_argument(
        "--turntable-cache",
        type=Path,
        default=None,
        help="Cache directory for white-orbit object MP4s (under static/videos/)",
    )
    ap.add_argument("--turntable-frames", type=int, default=90)
    ap.add_argument(
        "--turntable-resolution",
        type=int,
        default=640,
        help="Square render size for Trellis MeshRenderer (like generate_from_images preview)",
    )
    ap.add_argument(
        "--turntable-r",
        type=float,
        default=3.25,
        help="Camera distance; horizontal turntable (yaw about +Z), same convention as Trellis previews",
    )
    ap.add_argument(
        "--object-mesh-rx-deg",
        type=float,
        default=90.0,
        help="Mesh tilt about world +X after centering (degrees); uprights many assets; if upside-down, flip sign (e.g. -90)",
    )
    ap.add_argument(
        "--object-mesh-ry-deg",
        type=float,
        default=0.0,
        help="Mesh rotation about world +Y after centering (degrees)",
    )
    ap.add_argument(
        "--object-mesh-rz-deg",
        type=float,
        default=0.0,
        help="Mesh spin about world +Z after centering (degrees); only spins in XY — use RX/RY to tilt upright",
    )
    ap.add_argument(
        "--regenerate-turntables",
        action="store_true",
        help="Ignore cache and re-render object orbit clips",
    )
    ap.add_argument("--font", type=Path, default=Path(FONT_DEFAULT))
    args = ap.parse_args()

    static: Path = args.static_root
    fontfile = str(args.font)
    if not args.font.is_file():
        raise FileNotFoundError(f"Font not found: {fontfile}")

    which_or_raise("ffmpeg")
    which_or_raise("ffprobe")

    pipeline_png = static / "images" / "pipeline.png"
    if not pipeline_png.is_file():
        raise FileNotFoundError(pipeline_png)

    experiment_png = (
        args.experiment_image
        if args.experiment_image is not None
        else static / "images" / "experiment.png"
    )

    turntable_cache = (
        args.turntable_cache
        if args.turntable_cache is not None
        else static / "videos" / "turntable_cache"
    )
    dialogue_dir = (
        args.dialogue_dir if args.dialogue_dir is not None else static / "dialogue"
    )
    dialogue_md_path = dialogue_dir / "dialogue.md"
    preserved_dialogue_texts: list[str] | None = None
    if not args.skip_dialogue:
        if not dialogue_md_path.is_file():
            raise FileNotFoundError(
                f"{dialogue_md_path} required for narration (use --skip-dialogue to omit)"
            )
        preserved_dialogue_texts = dialogue_text_lines(dialogue_md_path)

    if args.skip_dialogue:
        include_experiment_slide = float(args.experiment_seconds) > 1e-9
    else:
        assert preserved_dialogue_texts is not None
        n_lines = len(preserved_dialogue_texts)
        if n_lines == 7:
            include_experiment_slide = True
        elif n_lines == 8:
            include_experiment_slide = True
        else:
            raise ValueError(
                "dialogue.md must have exactly 7 lines (experiment + all Sim2Real) or "
                f"8 lines (experiment + split Sim2Real); got {n_lines}"
            )

    if include_experiment_slide and not experiment_png.is_file():
        raise FileNotFoundError(experiment_png)

    tmpdir = Path(tempfile.mkdtemp(prefix="gase_promo_"))
    segments: list[Path] = []
    try:
        # 1) Title
        p = tmpdir / "seg_00_title.mp4"
        segment_three_line_title(
            p,
            args.title_seconds,
            fontfile,
            GASE_TITLE_LINES[0],
            GASE_TITLE_LINES[1],
        )
        segments.append(p)

        # 2) Pipeline figure — image only (no overlays)
        p = tmpdir / "seg_01_pipeline.mp4"
        segment_image_plain(p, pipeline_png, args.pipeline_seconds)
        segments.append(p)

        # 3) Scene demos: side-by-side (no standalone "all"; duration = min(left,right,cap)).
        lr_v = static / "videos" / "livingroom"
        su_v = static / "videos" / "sundries"
        scene_pairs: list[tuple[Path, Path, str]] = [
            (lr_v / "scene_livingroom_all_bin.mp4", lr_v / "scene_livingroom_bin.mp4", "Bin removed"),
            (
                lr_v / "scene_livingroom_all_microwave.mp4",
                lr_v / "scene_livingroom_microwave.mp4",
                "Microwave removed",
            ),
            (
                su_v / "scene_sundries_all_bottle.mp4",
                su_v / "scene_sundries_bottle.mp4",
                "Bottle removed",
            ),
            (
                su_v / "scene_sundries_all_coke.mp4",
                su_v / "scene_sundries_coke.mp4",
                "Coke removed",
            ),
        ]
        for i, (left_p, right_p, caption_remove_only) in enumerate(scene_pairs):
            if not left_p.is_file():
                raise FileNotFoundError(left_p)
            if not right_p.is_file():
                raise FileNotFoundError(right_p)
            p = tmpdir / f"seg_scene_{i:02d}_dual.mp4"
            segment_side_by_side_comparison(
                p,
                left_p,
                right_p,
                fontfile,
                caption_remove_only,
                args.scene_clip_seconds,
            )
            segments.append(p)

        # 4) Object generation — three GLBs per dataset, tri-panel strip, vertical turntable
        turntable_cache.mkdir(parents=True, exist_ok=True)
        render_white = get_white_orbit_render()
        object_groups = [
            {
                "dataset": "Coffee",
                "glbs": [
                    static / "models" / "coffee" / "kettle.glb",
                    static / "models" / "coffee" / "cup.glb",
                    static / "models" / "coffee" / "bag.glb",
                ],
                "labels": ["Kettle", "Cup", "Bag"],
            },
            {
                "dataset": "Sundries",
                "glbs": [
                    static / "models" / "sundries" / "bottle.glb",
                    static / "models" / "sundries" / "box.glb",
                    static / "models" / "sundries" / "coke.glb",
                ],
                "labels": ["Bottle", "Box", "Coke"],
            },
        ]

        cached_turntable_mps: list[Path] = []
        for group in object_groups:
            glb_paths = group["glbs"]
            for glb_path in glb_paths:
                if not glb_path.is_file():
                    raise FileNotFoundError(glb_path)
            cache_mp4 = turntable_cache_path(
                turntable_cache,
                glb_paths,
                args.turntable_frames,
                args.turntable_resolution,
                args.turntable_r,
                args.object_mesh_rx_deg,
                args.object_mesh_ry_deg,
                args.object_mesh_rz_deg,
            )
            cached_turntable_mps.append(cache_mp4)
            if cache_mp4.is_file() and not args.regenerate_turntables:
                print("(cache)", cache_mp4.name)
                continue
            print(
                "Rendering white-orbit (3-up):",
                group["dataset"],
                "→",
                cache_mp4.name,
            )
            render_white(
                glb_paths,
                cache_mp4,
                num_frames=args.turntable_frames,
                resolution=args.turntable_resolution,
                r=args.turntable_r,
                labels_under=group["labels"],
                label_font_path=args.font,
                mesh_rx_deg=args.object_mesh_rx_deg,
                mesh_ry_deg=args.object_mesh_ry_deg,
                mesh_rz_deg=args.object_mesh_rz_deg,
            )

        for i, group in enumerate(object_groups):
            p = tmpdir / f"seg_obj_{i:02d}.mp4"
            segment_video_top_caption_only(
                p,
                cached_turntable_mps[i],
                fontfile,
                f"Object generation — {group['dataset']}",
                args.object_clip_seconds,
            )
            segments.append(p)

        # 4b) Experimental results still — dialogue line 6, audio ``6.mp3``
        if include_experiment_slide:
            p = tmpdir / "seg_experiment_fig.mp4"
            segment_image_plain(
                p,
                experiment_png,
                float(args.experiment_seconds),
                fontfile=fontfile,
                top_title="Additional experimental results",
            )
            segments.append(p)

        robot = [
            (
                static / "videos" / "sim2real" / "bottle.mp4",
                "Task: Put the bottle into the box.",
            ),
            (
                static / "videos" / "sim2real" / "coke.mp4",
                "Task: Grasp cola can.",
            ),
        ]
        for i, (vpath, task_line) in enumerate(robot):
            if not vpath.is_file():
                raise FileNotFoundError(vpath)
            p = tmpdir / f"seg_robot_{i:02d}.mp4"
            segment_video_top_left_two_lines(
                p,
                vpath,
                fontfile,
                "Sim2Real",
                task_line,
                args.robot_clip_seconds,
            )
            segments.append(p)

        args.out.parent.mkdir(parents=True, exist_ok=True)
        silent_concat = tmpdir / "silent_concat.mp4"
        if preserved_dialogue_texts is not None:
            dur_each = [ffprobe_duration(seg) for seg in segments]
            spans = build_dialogue_timeline_spans_from_segment_durations(
                dur_each,
                title_seconds=float(args.title_seconds),
                pipeline_seconds=float(args.pipeline_seconds),
                include_experiment_still=include_experiment_slide,
                dialogue_line_count=len(preserved_dialogue_texts),
                num_sim2real_clips=len(robot),
            )
            if len(spans) != len(preserved_dialogue_texts):
                raise ValueError(
                    "Internal error: span count does not match dialogue lines "
                    f"({len(spans)} vs {len(preserved_dialogue_texts)})"
                )
            write_dialogue_md_spans(dialogue_md_path, spans, preserved_dialogue_texts)

        concat_segments(segments, silent_concat)

        if args.skip_dialogue:
            shutil.copy2(silent_concat, args.out)
            print(f"\nDone (no dialogue mux). Wrote: {args.out.resolve()}")
        else:
            if not dialogue_md_path.is_file():
                raise FileNotFoundError(
                    f"Missing {dialogue_md_path}; add dialogue.md + numbered .mp3 (1…7 or 1…8) or use "
                    "--skip-dialogue"
                )
            entries = parse_dialogue_md(dialogue_md_path)
            audio_list = sorted_dialogue_audio_files(
                dialogue_dir, max_index=len(entries)
            )
            if len(audio_list) != len(entries):
                raise ValueError(
                    f"{dialogue_dir}: expected {len(entries)} .mp3 files (sorted "
                    f"1…n matching dialogue.md lines), found {len(audio_list)}"
                )
            mux_dialogue_audio_and_subtitles(
                silent_concat,
                args.out,
                entries,
                audio_list,
                "DejaVu Sans",
            )
            print(f"\nDone. Wrote: {args.out.resolve()} (with dialogue audio + subtitles)")
    finally:
        for p in tmpdir.glob("*.mp4"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            tmpdir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
