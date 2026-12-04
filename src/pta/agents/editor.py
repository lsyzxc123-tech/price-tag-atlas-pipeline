"""Editor pass of the review (Reviewer v6): one Claude API call that reads every word the viewer will see or hear
and looks at rendered frames. Owner rule (2026-12-01): no typo, no caption that differs from the narration, no
statement without a data point behind it, no broken frame may reach an upload.

The code checks stay the authority on arithmetic. This pass covers what code cannot read: spelling, meaning,
claims that have no number in them, and what the picture actually shows.
"""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

from ..adapters import claude_api
from ..core import config
from ..render import subtitles

KINDS = ("spelling", "caption_mismatch", "unsupported_claim", "wrong_number", "visual", "legal")
MAX_FRAMES = {"short": 12, "long": 20}
FRAME_WIDTH = {"short": 540, "long": 960}
MAX_TOKENS = {"short": 16000, "long": 24000}  # thinking counts toward this; a cut-off reply fails the video

SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "where": {"type": "string", "description": "title, description, line N, frame N, thumbnail"},
                    "quote": {"type": "string", "description": "the exact words or the on-screen text at fault"},
                    "problem": {"type": "string", "description": "one sentence: what is wrong and what it should be"},
                },
                "required": ["kind", "where", "quote", "problem"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["issues"],
    "additionalProperties": False,
}

def system() -> str:
    return config.prompt("editor")


def frame_times(tl: dict, fmt: str) -> list[tuple[int, float]]:
    """(line index, time) near the end of evenly chosen lines, where animated values have settled."""
    n = len(tl["starts"])
    k = min(n, MAX_FRAMES[fmt])
    picks = sorted({round(j * (n - 1) / max(1, k - 1)) for j in range(k)})
    return [(i, tl["starts"][i] + max(0.0, tl["durs"][i] - 0.2)) for i in picks]


def grab(video: Path, t: float, width: int) -> bytes:
    return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                           "-vf", f"scale={width}:-2", "-q:v", "4", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                          check=True, capture_output=True).stdout


def brief(raw: dict, plan: dict, metas: dict) -> str:
    """Everything a viewer reads or hears, plus the values it has to agree with. `plan` is the resolved plan."""
    dps = {name: {k: dp[k] for k in ("value", "literal", "expr", "unit", "why") if k in dp} for name, dp in plan["data_points"].items()}
    th = raw.get("thumbnail") or {}
    doc = {
        "titles": plan["titles"], "description_opening": plan.get("description", ""), "cta": plan.get("cta", ""),
        "source_line": plan.get("source_line", ""), "thumbnail_text": {k: th[k] for k in ("label", "kicker") if th.get(k)},
        "lines": [{"n": i, "say": line["say"], "cap": line["cap"], "facts": line.get("facts", []),
                   **({"chapter": line["chapter"]} if line.get("chapter") else {}), "scene": line["scene"]}
                  for i, line in enumerate(plan["script"])],
        "data_points": dps,
        "datasets": {d: {"title": m["title"], "publisher": m["publisher"], "data_through": m["last"], "notes": m.get("caveats", "")}
                     for d, m in metas.items()},
    }
    return json.dumps(doc, indent=1, ensure_ascii=False)


def review(con, raw: dict, plan: dict, tl: dict, metas: dict, video: Path, *, client=None, video_id: str | None = None,
           grab=grab) -> dict:
    """Run the editor pass. Returns {"issues": [...], "frames": n, "lines": n}. Raises when it could not run:
    the caller must then hold the video, never pass it."""
    fmt = plan["format"]
    content: list[dict] = [{"type": "text", "text": "Plan, data points and dataset notes:\n" + brief(raw, plan, metas)}]
    times = frame_times(tl, fmt)
    for k, (i, t) in enumerate(times):
        line = plan["script"][i]
        gaps = (tl.get("pauses") or [None] * len(tl["starts"]))[i]
        shown = next((c for a, b, c in subtitles.chunk_times(line["cap"], tl["durs"][i], gaps, line.get("say"),
                                                                 (tl.get("words") or [None] * len(tl["starts"]))[i]) if a <= t - tl["starts"][i] <= b),
                     line["cap"])
        content.append({"type": "text", "text": f"Frame {k}: line {i} at {t:.1f}s. Caption part expected on screen: {shown!r}"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.standard_b64encode(grab(video, t, FRAME_WIDTH[fmt])).decode()}})
    content.append({"type": "text", "text": "Check every title, the description, every line and every frame. Return the issues."})
    msg = claude_api.complete(con, system(), [{"role": "user", "content": content}], max_tokens=MAX_TOKENS[fmt], effort="high",
                              video_id=video_id, client=client, stage="review", schema=SCHEMA)
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("editor reply was cut off")
    data = json.loads(claude_api.text_of(msg))
    return {"issues": data["issues"], "frames": len(times), "lines": len(plan["script"])}


TEXT_KINDS = ("spelling", "caption_mismatch", "unsupported_claim", "wrong_number", "legal")


def read_text(con, raw: dict, plan: dict, metas: dict, *, client=None, video_id: str | None = None) -> list[dict]:
    """The same editor reading the plan before anything is rendered: text only, no frames. The planner sends what it
    finds back for a rewrite, so an unsupported sentence costs one revision and not a full render (l004, 2026-12-01:
    five unsupported lines were found only after a 35 minute render). The pass after rendering stays the gate."""
    fmt = plan["format"]
    content = [{"type": "text", "text": "Plan, data points and dataset notes:\n" + brief(raw, plan, metas)},
               {"type": "text", "text": "This is the plan before rendering, so there are no frames. Check every title, the description "
                                        "and every line. Do not report visual issues. Return the issues."}]
    msg = claude_api.complete(con, system(), [{"role": "user", "content": content}], max_tokens=MAX_TOKENS[fmt], effort="high",
                              video_id=video_id, client=client, stage="review", schema=SCHEMA)
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("editor reply was cut off")
    return [i for i in json.loads(claude_api.text_of(msg))["issues"] if i["kind"] in TEXT_KINDS]
