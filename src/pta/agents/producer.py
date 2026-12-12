"""Producer: plan.json -> video.mp4 + subs.srt + render_manifest.json (SYSTEM_SPEC 6.3)."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from multiprocessing import Pool
from pathlib import Path

import soundfile as sf

from .. import lang
from .. import plan as planmod
from ..adapters import tts_kokoro
from ..adapters.datasets import store
from ..core import config
from ..core.hashing import idempotency_key, sha256_file, sha256_json
from ..core.log import get_logger
from ..render import audio, compose_ffmpeg, frames, style, subtitles
from . import graph_check

log = get_logger("producer")
_W: dict = {}


def _init(plan: dict, tl: dict, data: dict) -> None:
    _W.update(plan=plan, tl=tl, data=data)


def _frame(n: int) -> bytes:
    return frames.render_frame(_W["plan"], _W["tl"], n, _W["data"].__getitem__).tobytes()


def _code_version() -> str:
    try:
        return subprocess.run(["git", "-C", str(config.ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def used_datasets(plan: dict) -> list[str]:
    ids = {s["dataset"] for s in plan["sources"]}
    ids |= {line["scene"]["dataset"] for line in plan["script"] if "dataset" in line["scene"]}
    return sorted(ids)


def prepare(plan_path: str | Path, con: sqlite3.Connection, tts=None) -> dict:
    """Everything a render needs except the frames: voice, timeline, mix and captions, in memory. Minutes of
    work against the frames' half hour, so the picture-free review checks can run before the frames are drawn."""
    raw = planmod.load_raw(plan_path)
    plan = planmod.resolve(raw)
    vid = plan["video_id"]
    data, metas = {}, {}
    for ds in used_datasets(plan):
        data[ds], metas[ds] = store.load(ds)
    tts = tts or tts_kokoro.KokoroTTS()
    clips, words = tts_kokoro.synth_lines_timed(tts, plan["script"], con, vid)
    tl = frames.timeline(plan, [len(c) / tts_kokoro.SR for c in clips], [subtitles.pauses(c, tts_kokoro.SR) for c in clips], words)
    return {"plan_path": str(plan_path), "raw": raw, "plan": plan, "data": data, "metas": metas, "tts": tts,
            "clips": clips, "tl": tl, "tracks": audio.mix(plan, tl, clips),
            "srt": subtitles.srt(plan["script"], tl["starts"], tl["durs"], tl["pauses"], tl["words"])}


def produce(plan_path: str | Path, con: sqlite3.Connection, tts=None, workers: int = 4, prepared: dict | None = None) -> dict:
    """`prepared`: the result of prepare() for this same plan file, so the voice is not synthesised twice."""
    if prepared is not None and prepared["plan_path"] != str(plan_path):
        prepared = None
    raw = prepared["raw"] if prepared else planmod.load_raw(plan_path)
    plan = prepared["plan"] if prepared else planmod.resolve(raw)
    vid = plan["video_id"]
    data, metas = (prepared["data"], prepared["metas"]) if prepared else ({}, {})
    if not prepared:
        for ds in used_datasets(plan):
            data[ds], metas[ds] = store.load(ds)
    tts = (prepared["tts"] if prepared else None) or tts or tts_kokoro.KokoroTTS()
    key = idempotency_key("produce", planmod.plan_hash(raw), style.PRESET, style.PRESET_VERSION, tts.name, tts.voice,
                          *[metas[d]["sha256"] for d in sorted(metas)])
    base = config.ARTIFACT_DIR / vid / "produce"
    for old in sorted(base.glob("v*/render_manifest.json")):
        m = json.loads(old.read_text())
        if m["idempotency_key"] == key and (old.parent / "video.mp4").exists():
            log.info(f"same inputs already rendered: {old.parent}", extra={"video_id": vid})
            return m
    version = max([int(p.name[1:]) for p in base.glob("v*") if p.name[1:].isdigit()], default=0) + 1
    out = base / f"v{version}"
    out.mkdir(parents=True)

    prepared = prepared or prepare(plan_path, con, tts=tts)
    clips, tl, tracks = prepared["clips"], prepared["tl"], prepared["tracks"]
    on_words = subtitles.word_timed(plan["script"], tl["durs"], tl["pauses"], tl["words"])
    log.info(f"captions on measured word starts: {on_words} of {len(clips)} lines", extra={"video_id": vid})
    sf.write(out / "mix.wav", tracks["mix"], audio.SR, subtype="PCM_16")
    sf.write(out / "voice.wav", tracks["voice"], audio.SR, subtype="PCM_16")  # narration alone: the reviewer measures captions against it

    size = style.FORMATS[plan["format"]]
    log.info(f"rendering {tl['frames']} frames", extra={"video_id": vid})
    with Pool(workers, initializer=_init, initargs=(plan, tl, data)) as pool:
        compose_ffmpeg.encode(pool.imap(_frame, range(tl["frames"]), chunksize=8), size, style.FPS,
                              out / "mix.wav", out / "video.mp4")
    (out / "subs.srt").write_text(prepared["srt"])
    shutil.copy(plan_path, out / "plan.json")
    (out / "timeline.json").write_text(json.dumps(tl, indent=1))
    n = 12
    compose_ffmpeg.contact_sheet(out / "video.mp4", out / "contact_sheet.png",
                                 [tl["total"] * (k + 0.5) / n for k in range(n)])

    manifest = {
        "video_id": vid, "version": version, "idempotency_key": key,
        "plan_sha256": planmod.plan_hash(raw), "preset": f"{style.PRESET}@{style.PRESET_VERSION}",
        "code_version": _code_version(), "tts": {"engine": tts.name, "voice": tts.voice},
        "datasets": {d: {k: metas[d][k] for k in ("sha256", "retrieved", "fetched_from", "last")} for d in metas},
        "asset_ids": sorted(set(lang.get()["font_asset_ids"] + ["audio:synth-in-house"] + [f"dataset:{d}" for d in metas]
                                + (tts_kokoro.ASSET_IDS if isinstance(tts, tts_kokoro.KokoroTTS) else []))),
        "caption_timing": {"lines": len(clips), "on_word_starts": on_words},
        "graph_geometry": graph_check.manifest(plan, tl, data.__getitem__),  # intent of every chart (analysis a3 compares it with the plan; the file check looks at the video)
        "duration": tl["total"], "frames": tl["frames"], "timeline_sha256": sha256_json(tl),
        "files": {f: sha256_file(out / f) for f in ("video.mp4", "subs.srt", "plan.json", "mix.wav")},
        "cost_usd": 0.0,
    }
    (out / "render_manifest.json").write_text(json.dumps(manifest, indent=1))
    for name, sha in manifest["files"].items():
        con.execute("INSERT OR REPLACE INTO artifacts(video_id, stage, version, name, sha256, path) VALUES(?,?,?,?,?,?)",
                    (vid, "produce", version, name, sha, str(out / name)))
    con.commit()
    return manifest


def latest(video_id: str) -> Path:
    base = config.ARTIFACT_DIR / video_id / "produce"
    vs = sorted((int(p.name[1:]), p) for p in base.glob("v*") if (p / "render_manifest.json").exists())
    if not vs:
        raise FileNotFoundError(f"no produced version for {video_id}")
    return vs[-1][1]
