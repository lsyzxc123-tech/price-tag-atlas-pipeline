"""FFmpeg wrappers: encode frames + audio, measure loudness, probe files."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Iterable

TARGET_LUFS, TARGET_TP, TARGET_LRA = -14.0, -1.5, 11.0


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def measure_loudness(path: str | Path) -> dict:
    """First loudnorm pass. Returns input_i / input_tp / input_lra / input_thresh / target_offset."""
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af",
         f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p.stderr, re.S)
    if not m:
        raise RuntimeError("loudnorm produced no measurement")
    return {k: float(v) for k, v in json.loads(m.group(0)).items() if k != "normalization_type"}


def encode(frames: Iterable[bytes], size: tuple[int, int], fps: int, wav: str | Path, out: str | Path) -> None:
    """Pipe raw RGB frames to x264 and mux with two-pass loudness-normalised AAC."""
    m = measure_loudness(wav)
    af = (f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA={TARGET_LRA}:measured_I={m['input_i']}:"
          f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}:linear=true,aresample=48000")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
           "-i", str(wav), "-af", af,
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "4",
           "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-movflags", "+faststart",
           "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
           "-shortest", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames:
            proc.stdin.write(f)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-800:]}")


def probe(path: str | Path) -> dict:
    p = _run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)], text=True)
    doc = json.loads(p.stdout)
    v = next(s for s in doc["streams"] if s["codec_type"] == "video")
    a = next((s for s in doc["streams"] if s["codec_type"] == "audio"), None)
    num, den = v["r_frame_rate"].split("/")
    return {"width": v["width"], "height": v["height"], "fps": float(num) / float(den), "vcodec": v["codec_name"],
            "pix_fmt": v["pix_fmt"], "duration": float(doc["format"]["duration"]),
            "acodec": a["codec_name"] if a else None, "size_bytes": int(doc["format"]["size"])}


def freeze_spans(path: str | Path, min_secs: float) -> list[tuple[float, float]]:
    """Spans where the picture does not change for at least min_secs."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-an", "-vf",
                        f"freezedetect=n=0.001:d={min_secs}", "-f", "null", "-"], capture_output=True, text=True, check=True)
    st = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", p.stderr)]
    du = [float(x) for x in re.findall(r"freeze_duration: ([\d.]+)", p.stderr)]
    return [(s, s + d) for s, d in zip(st, du)]


def contact_sheet(path: str | Path, out: str | Path, times: list[float], cols: int = 6) -> None:
    """Tile one frame per timestamp for human / vision review."""
    from PIL import Image
    tiles = []
    for t in times:
        raw = _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(path),
                    "-frames:v", "1", "-vf", "scale=360:-2", "-f", "image2pipe", "-vcodec", "png", "-"]).stdout
        import io
        tiles.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    w, h = tiles[0].size
    rows = -(-len(tiles) // cols)
    sheet = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for k, im in enumerate(tiles):
        sheet.paste(im, (k % cols * w, k // cols * h))
    sheet.save(out)
