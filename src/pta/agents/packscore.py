"""Title-first gate: score each packaging candidate in code before any script exists (no model call, no cost).

The packaging step already writes title/promise/key-number candidates and drops the ones that break a hard rule
(numbers, banned wording, another channel's title, repeated structure). This module adds a score of 0-100 to each
survivor, built only from signals the channel already uses in its planning rules and outlier study:

  who     30  a named group or target, early in the title (who's money is it)
  length  20  short enough for the format
  frame   15  one of the title frames the planning rules list (vs / can / why / how / last / your)
  concrete 15 a number in the title, or a short thumbnail label for long-form
  novelty 20  distance from our own earlier titles

The score is a hypothesis, not a measured truth. Every score is stored with the rubric version so that, once real
7-day numbers exist, `report` can show whether the score predicted anything (`pta packscore`).

Modes (OPS/config/packaging_gate.json):
  shadow   score and record only; the candidate the model picked is used as before (no change to running experiments)
  enforce  only candidates at or above `pass_score` may be made; the highest score wins (the model's pick breaks ties).
           Long-form also keeps up to three wordings of the chosen promise for a title test in YouTube Studio.
  off      nothing
`enforce_from` (YYYY-MM-DD, KST date of the run) switches shadow to enforce from that day on.
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import re
import sqlite3

from ..adapters.datasets import registry
from ..core import config
from . import reviewer

RUBRIC = "pk1"
GATE_PATH = config.OPS / "config" / "packaging_gate.json"
DEFAULT = {"mode": "shadow", "pass_score": 70, "candidates": 5, "studio_titles": 3, "enforce_from": None}
MAX_LEN = {"short": (40, 50), "long": (60, 70)}  # full points up to the first, half up to the second

_OCC = [w for name in registry.OEWS_OCCUPATIONS.values() for w in re.findall(r"[a-z]+", name.lower().split(",")[0])
        if w not in {"and", "except", "special", "education", "heavy", "tractor", "trailer", "school"}]
_PLACES = [m.lower() for m in registry.METROS.values()]
WHO = re.compile(
    r"\b(you|your|renters?|tenants?|owners?|homeowners?|buyers?|workers?|famil(y|ies)|parents?|retirees?|seniors?|"
    r"students?|graduates?|households?|earners?|americans?|gen z|millennials?|boomers?|singles?|couples?|drivers?|"
    r"minimum wage|middle class|after \d+|in (your|their) \d+s|"
    + "|".join(re.escape(w.rstrip("s")) + "s?" for w in sorted(set(_OCC) | set(_PLACES), key=len, reverse=True)) + r")\b", re.I)
FRAMES = {
    "short": re.compile(r"\bvs\.?\b|^(can|is|does|how|why|what)\b|\blast\b|\byour\b", re.I),
    "long": re.compile(r"^(why|how|can|is|does|what)\b|\bvs\.?\b", re.I),
}


def gate(today: dt.date | None = None, path=None) -> dict:
    """The gate settings, with `mode` already switched to enforce when `enforce_from` has come."""
    try:
        g = {**DEFAULT, **json.loads((path or GATE_PATH).read_text())}
    except FileNotFoundError:
        g = dict(DEFAULT)
    if g["mode"] == "shadow" and g.get("enforce_from"):
        today = today or dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date()
        if today >= dt.date.fromisoformat(g["enforce_from"]):
            g["mode"] = "enforce"
    if g["mode"] not in ("off", "shadow", "enforce"):
        g["mode"] = "shadow"
    return g


def score(title: str, fmt: str, past_titles: list[str], thumbnail: dict | None = None) -> dict:
    """{"score": 0-100, "parts": {...}, "notes": [why points were lost]}."""
    parts, notes = {}, []
    m = WHO.search(title)
    if m and m.start() < 30:
        parts["who"] = 30
    elif m:
        parts["who"] = 15
        notes.append("the group or target comes after the first 30 characters")
    else:
        parts["who"] = 0
        notes.append("no named group or target (whose money?)")
    full, half = MAX_LEN[fmt]
    n = len(title)
    parts["length"] = 20 if n <= full else 10 if n <= half else 0
    if n > full:
        notes.append(f"{n} characters, aim for {full} or fewer")
    parts["frame"] = 15 if FRAMES[fmt].search(title) else 5
    if parts["frame"] < 15:
        notes.append("none of the listed title frames")
    label = (thumbnail or {}).get("label", "")
    if reviewer.tokens(title):
        parts["concrete"] = 15
    elif fmt == "long" and label and len(label) <= 28:
        parts["concrete"] = 15
    else:
        parts["concrete"] = 5
        notes.append("no number in the title" + (" and a long thumbnail label" if fmt == "long" else ""))
    series = reviewer.series_of(title)
    shape = reviewer.hook_shape(title)
    sims = [difflib.SequenceMatcher(None, shape, reviewer.hook_shape(t)).ratio() for t in past_titles
            if t and not (series and reviewer.series_of(t) == series)]
    top = max(sims, default=0.0)
    lo, hi = 0.5, reviewer.TITLE_LIMIT
    parts["novelty"] = 20 if top <= lo else 0 if top >= hi else round(20 * (hi - top) / (hi - lo))
    if parts["novelty"] < 20:
        notes.append(f"title shape {top:.2f} similar to an earlier title")
    return {"score": sum(parts.values()), "parts": parts, "notes": notes}


def record(con: sqlite3.Connection, video_id: str, fmt: str, mode: str, rows: list[dict], chosen: int | None) -> None:
    """One row per candidate. A later attempt for the same video id replaces the earlier rows."""
    con.execute("DELETE FROM packaging_scores WHERE video_id=?", (video_id,))
    for r in rows:
        con.execute("INSERT INTO packaging_scores(video_id, idx, format, title, score, parts, notes, passed, chosen, mode, rubric) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (video_id, r["index"], fmt, r["title"], r.get("score"), json.dumps(r.get("parts") or {}),
                     "; ".join(r.get("notes") or [])[:400], int(bool(r.get("passed"))), int(r["index"] == chosen), mode, RUBRIC))
    con.commit()


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return None if va == 0 or vb == 0 else cov / (va * vb)


MIN_SAMPLE = 8


def report(con: sqlite3.Connection, age_hours: int = 168) -> dict:
    """Does the score of the chosen candidate go with the video's real numbers at 7 days? Per format: the pairs, and
    Spearman's rho for views and average view percentage. Under MIN_SAMPLE videos the verdict is INCONCLUSIVE."""
    out = {}
    for fmt in ("short", "long"):
        rows = con.execute(
            "SELECT s.video_id, s.score, v.value views, p.value pct FROM packaging_scores s "
            "JOIN metrics v ON v.video_id=s.video_id AND v.age_hours=? AND v.name='views' "
            "LEFT JOIN metrics p ON p.video_id=s.video_id AND p.age_hours=? AND p.name='averageViewPercentage' "
            "WHERE s.chosen=1 AND s.format=? AND s.rubric=? ORDER BY s.video_id", (age_hours, age_hours, fmt, RUBRIC)).fetchall()
        n = len(rows)
        res = {"n": n, "rubric": RUBRIC, "videos": [dict(r) for r in rows]}
        if n < MIN_SAMPLE:
            res["verdict"] = f"INCONCLUSIVE (n={n}, need {MIN_SAMPLE})"
        else:
            res["rho_views"] = spearman([r["score"] for r in rows], [r["views"] for r in rows])
            withp = [r for r in rows if r["pct"] is not None]
            res["rho_view_pct"] = spearman([r["score"] for r in withp], [r["pct"] for r in withp]) if len(withp) >= MIN_SAMPLE else None
            rho = res["rho_views"]
            res["verdict"] = ("score predicts views" if rho is not None and rho >= 0.4 else
                              "score does not predict views; revise the rubric (new RUBRIC id)" if rho is not None else "INCONCLUSIVE")
        out[fmt] = res
    return out
