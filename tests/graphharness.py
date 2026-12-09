"""Helpers shared by tests/test_graph_check.py: build a plan with one chart scene, render real frames from it (the production
renderer, no video encode), and check them against a different plan: that is how a renderer bug is simulated."""
import copy
import json
from pathlib import Path

import numpy as np

from pta import plan as planmod
from pta.adapters.tts_kokoro import SR, FakeTTS
from pta.render import frames

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"


def base_plan(fmt: str = "short") -> dict:
    name = "s001-cpi-100-dollars" if fmt == "short" else "l001-cpi-100-dollars-by-decade"
    return planmod.resolve(json.loads((ROOT / "ops.sample" / "plans" / f"{name}.json").read_text()))


def with_scene(plan: dict, scene: dict, line: int | None = None, **top) -> dict:
    p = copy.deepcopy(plan)
    if line is None:
        line = next(i for i, l in enumerate(p["script"]) if i > 1 and l["scene"]["type"] in ("bar_compare", "stack_bar"))
    p["script"][line]["scene"] = scene
    p.update(top)
    return p


def timeline(plan: dict) -> dict:
    clips = [FakeTTS().synth(l["say"], l.get("speed", 1.0)) for l in plan["script"]]
    return frames.timeline(plan, [len(c) / SR for c in clips])


def loader(drawn_plan: dict, tl: dict):
    cpi = json.loads((FIX / "cpi_u.json").read_text())["series"]
    return lambda n: np.asarray(frames.render_frame(drawn_plan, tl, n, {"cpi_u": cpi}.__getitem__))


def bars(vals, fmt="${:.0f}", mx=None, colors=None, labels=None):
    cols = colors or ["ink", "accent", "green", "muted", "ink", "accent"]
    sp = {"type": "bar_compare", "title": "TEST CHART", "fmt": fmt,
          "bars": [{"label": (labels or [f"Row {i}" for i in range(len(vals))])[i], "value": v, "color": cols[i % len(cols)], "delay": 0.4 * i} for i, v in enumerate(vals)]}
    if mx:
        sp["max"] = mx
    return sp


def stack(vals, total, colors=None):
    cols = colors or [None, "green", "accent", "muted"]
    return {"type": "stack_bar", "title": "TEST STACK", "fmt": "${:,.0f}", "total": {"label": "Pay", "value": total},
            "parts": [{"label": f"Part {i}", "value": v, "color": cols[i], "share": i == 0} for i, v in enumerate(vals)]}
