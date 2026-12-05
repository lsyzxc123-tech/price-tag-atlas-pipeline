"""Opening-line frame tags: a record, never a check (owner-approved, 2026-12-06 KST).

To learn which kind of first sentence holds viewers, every review records which frames its first spoken line uses, next to whether the picture opened on the VS scoreboard. Nothing passes or fails on these
tags; they exist so metrics can later be read by frame. A line can carry several tags.

- vs: names two things side by side ("same job", "vs", "versus")
- result: states an outcome with a direction (more, less, ahead, keeps ...) and asks nothing
- flip: sets the result against what one would expect (yet, but, actually, not ...)
- question: ends with a question mark
- stat_open: starts with statistics wording ("The median ...", "Every $100 a median-pay ...")
- no_result: none of vs, result, flip or question: the line describes without saying what happened
"""
from __future__ import annotations

import re

from ..render import scenes

VERSION = "h1"
VS = re.compile(r"\b(same|vs\.?|versus)\b", re.I)
RESULT = re.compile(r"\b(more|less|fewer|ahead|behind|higher|lower|cheaper|pricier|bigger|smaller|keeps?|wins?|loses?|"
                    r"outearns?|out-earns?|beats?|costs? (?:more|less)|takes? (?:more|longer))\b", re.I)
FLIP = re.compile(r"\b(yet|but|actually|really|not|isn't|doesn't|don't|until|myth|wrong|despite|even though)\b", re.I)
STAT_OPEN = re.compile(r"^\W*(?:the|a|an|every|each)?\s*(?:\$?[\d,.]+\s*)?(?:a\s+)?"
                       r"(median|mean|average|typical|gross|net|per capita|cpi|index)", re.I)


def tags(line: str) -> list[str]:
    t = (line or "").strip()
    out = [name for name, rx in (("vs", VS), ("flip", FLIP)) if rx.search(t)]
    if RESULT.search(t) and not t.endswith("?"):
        out.append("result")
    if t.endswith("?"):
        out.append("question")
    if STAT_OPEN.search(t):
        out.append("stat_open")
    if not set(out) & {"vs", "result", "flip", "question"}:
        out.append("no_result")
    order = ["vs", "result", "flip", "question", "stat_open", "no_result"]
    return sorted(out, key=order.index)


def record(plan: dict) -> dict:
    """What review.json keeps about the opening. `plan` may be raw or resolved."""
    first = plan["script"][0]
    drawn = scenes.vs_opening(plan, first["scene"])
    return {"version": VERSION, "say": first["say"], "tags": tags(first["say"]),
            "picture": "vs_board" if drawn["type"] == "vs_board" else first["scene"]["type"]}
