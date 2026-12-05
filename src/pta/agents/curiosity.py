"""Curiosity rules (owner, 2026-12-05 KST): a surprising, data-checked finding, a question title, a plain first line.

Applied to every format at once from the moment set in OPS/config/curiosity.json, so the experiment assignments
(length, topic slot, title band) stay as they are and the change is a version boundary: code stamps the version on
each plan it makes under these rules (`plan["curiosity"]`), and the reviewer checks a plan by the rules it was made
under. Plans made before the switch are not checked here.

The story still opens on the result (the key number stays in the opening lines, `promise_kept`/`intro_delivers`):
HOOK shows the unexpected result, the rest of the video uncovers why and what it means. The owner asked for that as a
default flow, not a fixed template, so code checks only what makes a video worth wondering about and keeps it honest:

- surprise: the packaging candidate names the obvious measure (`naive`, e.g. the pay gap between two cities) and the
  result the video is built on (the key number, e.g. what is left after rent). It passes only when the two point in
  opposite directions (`flip`) or the result is at least `min_gap_ratio` times as large or as small (`gap`). Both come
  from the datasets, and the obvious measure has to be shown in the script so the viewer sees the contrast.
- title: a question to the viewer that ends with '?' and does not print the key number.
- first spoken line: no statistics wording (median, gross, index, years, agency names); those go on screen or later.
- pre-tax honesty: pay minus rent is not take-home or disposable income unless the plan computes a tax figure.
"""
from __future__ import annotations

import datetime as dt
import json
import re

from .. import plan as planmod
from ..core import config

PATH = config.OPS / "config" / "curiosity.json"
DEFAULT = {"mode": "off", "version": None, "from": None, **config.sample_config("curiosity")}
NAIVE = "surprise_naive"  # data point holding the obvious measure the result is set against
STAT_WORDS = re.compile(r"\b(median|mean|average|avg|gross|net|pre-tax|after-tax|percentile|index|indexed|adjusted|seasonally|"
                        r"per capita|nominal|cpi|oews|acs|bls|census|estimate[sd]?|est\.?|utilities)\b|-pay\b|"
                        r"\b(19|20)\d\d\b", re.I)
# Words that turn "pay minus rent" into money a person can spend. True only after taxes, which most plans do not compute.
TAKE_HOME = re.compile(r"\btake[- ]home\b|\bdisposable\b|\bafter[- ]tax(es)?\b|\bnet pay\b|\bspending money\b|"
                       r"\bin (your|her|his|their) pocket\b|\bleft to spend\b", re.I)


def settings(now: dt.datetime | None = None, path=None) -> dict:
    """The rules, with `active` true once mode is on and `from` has come."""
    try:
        s = {**DEFAULT, **json.loads((path or PATH).read_text())}
    except FileNotFoundError:
        s = dict(DEFAULT)
    now = now or dt.datetime.now(dt.timezone.utc)
    start = dt.datetime.fromisoformat(s["from"]) if s.get("from") else None
    s["active"] = bool(s["mode"] == "on" and s.get("version") and (start is None or now >= start))
    return s


def surprise_problem(naive: float, actual: float, kind: str, min_ratio: float) -> str | None:
    """None when the result really is surprising against the obvious measure, else why not."""
    if kind == "flip":
        if naive == 0 or actual == 0 or (naive > 0) == (actual > 0):
            return f"no flip: the obvious measure ({naive:.4g}) and the result ({actual:.4g}) point the same way"
        return None
    if kind == "gap":
        if naive == 0 or actual == 0:
            return "gap needs two non-zero numbers"
        r = abs(actual) / abs(naive)
        if 1 / min_ratio < r < min_ratio:
            return f"gap too small: the result is {r:.2f}x the obvious measure (needs {min_ratio:g}x or 1/{min_ratio:g})"
        return None
    return f"unknown surprise kind {kind!r} (flip or gap)"


def title_problem(title: str, key_value: float) -> str | None:
    """A question to the viewer that does not print the answer."""
    from . import reviewer
    if not title.rstrip().endswith("?"):
        return "title is not a question (it must end with '?')"
    for v, d, _ in reviewer.tokens(title):
        if planmod.round_half_up(abs(key_value), d) == v and not (d == 0 and 1900 <= v <= 2100):
            return f"title gives away the answer ({v:g} is the key number)"
    return None


def wording_problems(plan: dict) -> list[str]:
    """Pay minus rent called take-home or disposable money when no tax is computed."""
    if any("tax" in name.lower() for name in plan["data_points"]):
        return []
    where = [(f"line {line['id']}", f"{line['say']} {line.get('cap', '')}") for line in plan["script"]]
    where += [("title", t) for t in plan["titles"]] + [("description", plan.get("description", ""))]
    return [f"curiosity: {w} says {m.group(0)!r} but no tax is computed; say 'before taxes' or 'after rent' instead"
            for w, text in where if (m := TAKE_HOME.search(text))]


def check(plan: dict, tl: dict | None = None) -> list[str]:  # noqa: ARG001  same call shape as the other review checks
    """Problems with a plan made under the curiosity rules (`plan` filled, not resolved). Empty for other plans."""
    if not plan.get("curiosity"):
        return []
    s = settings()
    errs: list[str] = []
    pk, dps = plan.get("packaging") or {}, plan["data_points"]
    key = pk.get("key")
    if not key or key not in dps:
        return ["curiosity: no packaging key number"]
    if NAIVE not in dps:
        errs.append(f"curiosity: data point {NAIVE!r} (the obvious measure) is missing")
    else:
        try:
            bad = surprise_problem(planmod.dp_value(dps[NAIVE]), planmod.dp_value(dps[key]), (pk.get("surprise") or {}).get("kind", ""),
                                   float(s.get("min_gap_ratio", 1.5)))
        except (KeyError, TypeError, ValueError):
            bad = "values not filled"
        if bad:
            errs.append(f"curiosity: the finding is not surprising: {bad}")
        if not any(NAIVE in line.get("facts", []) for line in plan["script"]):
            errs.append(f"curiosity: the obvious measure ({NAIVE}) is never shown, so the viewer cannot see the contrast")
    for i, t in enumerate(plan["titles"][:2]):
        if bad := title_problem(t, planmod.dp_value(dps[key])):
            errs.append(f"curiosity: title {'AB'[i]}: {bad}")
    if hits := sorted({m.group(0).lower() for m in STAT_WORDS.finditer(plan["script"][0]["say"])}):
        errs.append(f"curiosity: first line carries statistics wording {hits}; say the finding plainly and put qualifiers on screen or later")
    return errs + wording_problems(plan)


def brief(pk: dict, fmt: str) -> str:
    """What the script writer is told when the packaging was decided under these rules."""
    from . import reviewer
    n = reviewer.OPENING_LINES[fmt]
    sp = pk.get("surprise") or {}
    return (
        "Packaging was decided before this script and is fixed:\n"
        f"- Title A (a question to the viewer): {pk['title']}\n- Promise: {pk['promise']}\n"
        f"- The surprising result: data point `{pk['name']}` = {pk['expr']} (computes to {pk['value']:.4f}, shown with {pk['decimals']} decimals)\n"
        f"- The obvious measure it is set against ({sp.get('kind')}): data point `{NAIVE}` = {sp.get('naive_expr')} "
        f"(computes to {sp.get('naive_value', 0):.4f}): {sp.get('naive_says', '')}\n"
        "Story (a default flow, not a template: shape it to this question): HOOK the unexpected result first, stating "
        f"`{pk['name']}` within the first {n} lines (facts + caption or scene); CONTEXT whose money and why it matters; CONFLICT "
        f"the obvious measure `{NAIVE}` against the result, shown side by side by the numbers (at least one script line must list "
        f"`{NAIVE}` in its \"facts\", or review rejects the plan); DISCOVERY the other data points "
        "one at a time, each answering the question the last one raised; REVEAL why the result happens, in arithmetic; INSIGHT "
        "what it means for a viewer in that spot, as a way to read their own numbers, not advice.\n"
        "- The first spoken line says no statistics words (median, gross, average, index, years, agency names): those go on "
        "screen notes or later lines.\n"
        "- Turn big numbers into units a viewer can feel, computed as data points (hours of work, 8-hour shifts, months of "
        "rent). When you use a shift length or similar unit, it is an example unit: say so (\"counting 8-hour shifts\").\n"
        "- Pay minus rent is money left before taxes, not take-home or disposable income. Say 'before taxes' or 'after rent'.\n"
        "- Never say what people believe or expect; the two numbers carry the surprise.\n"
        f"Include both data points with exactly those exprs. titles[1] is your own second question wording of the same promise "
        "without the key number. Do not write `packaging`, `thumbnail` or `curiosity`; code adds them.")
