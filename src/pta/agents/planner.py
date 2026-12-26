"""Planner (SYSTEM_SPEC 6.2): the Claude API writes plan.json, Python computes every number and checks the result.

The model never supplies a computed value: it writes expressions, `fill_values` evaluates them and the
same checks the Reviewer uses decide whether the plan is accepted. At most two revision rounds.
"""
from __future__ import annotations

import difflib
import json
import re
import sqlite3
from pathlib import Path

import jsonschema

from .. import calc
from .. import plan as planmod
from ..adapters import claude_api
from ..adapters.datasets import registry, store
from ..core import config
from ..core.log import get_logger
from ..render import frames, scenes
from . import analyst, benchmark, curiosity, learner, numberwords, packscore, reviewer, scorecard, stalled

log = get_logger("planner")
MAX_REVISIONS = 2
MAX_TOKENS = {"short": 16000, "long": 40000}
MAX_TOKENS_L = 72000  # the longer long-form cut of exp005 (about twice the script)
SECONDS_PER_WORD = 0.34  # Kokoro af_heart, measured on the first three videos
PLANS = config.OPS / "plans"
PACKAGING = True  # decide title, promise and key number before the script is written
PACKAGING_TOKENS = 3000
PACKAGING_TOKENS_GATE = 5000  # enforce mode: five candidates, long-form with two extra wordings each
PACKAGING_RETRIES = 1         # a reply that is cut off or not JSON is asked for once more, with PACKAGING_RETRY_X times the allowance
PACKAGING_RETRY_X = 1.7
# Dataset names are quoted strings. The first real run (2026-12-01) lost all three packaging candidates because
# this line showed them bare and the model wrote s(acs_metro_rent,'...').
EXPR_DOC = ("Functions: s('dataset','key'), yoy('dataset','YYYY-MM'), pct(new,old), avg('dataset','YYYY'), "
            "down_years('dataset'), last_down_year('dataset'), neg_months('dataset','YYYY-MM','YYYY-MM'), round, abs, min, max "
            "and + - * / **. The dataset name is always a quoted string, e.g. s('cpi_u','2026-10').")
EXAMPLES = {"short": "s001-cpi-100-dollars.json", "long": "l001-cpi-100-dollars-by-decade.json"}


class PlanRejected(RuntimeError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems[:5]))
        self.problems = problems


def available_datasets() -> dict:
    """Datasets cached on this machine: only these may be used in a plan."""
    out = {}
    for ds in registry.DATASETS:
        try:
            out[ds] = store.load(ds)
        except FileNotFoundError:
            continue
    return out


def next_id(con: sqlite3.Connection, fmt: str) -> str:
    used = {r["video_id"] for r in con.execute("SELECT video_id FROM scripts")} | {p.stem for p in PLANS.glob("*.json")}
    used |= stalled.closed_ids(stalled.load(con))  # a closed number is never drawn again (its cost and record stay)
    nums = [int(m.group(1)) for v in used if (m := re.match(rf"{fmt[0]}(\d{{3}})", v))]
    return f"{fmt[0]}{max(nums, default=0) + 1:03d}"


MONTH_KEY = re.compile(r"(\d{4})-(\d{2})")
# Wording that says a monthly series has no holes. A series with a missing month makes it untrue (12-04: "every month
# since 2017" against CPI without 2025-10 was caught only by the editor, after two revisions).
CONTINUITY = re.compile(r"\b(every|each)( single)? month\b|\bmonth after month\b|\bmonth by month\b|\bwithout (a|any) (gap|break)\b|"
                        r"\b(unbroken|uninterrupted|nonstop|non-stop)\b", re.I)


def missing_months(series: dict) -> list[str]:
    """Months absent between the first and last 'YYYY-MM' key of a monthly series. Other series: none."""
    months = sorted((int(m.group(1)), int(m.group(2))) for k in series if (m := MONTH_KEY.fullmatch(str(k))))
    if len(months) < 2:
        return []
    have, out = set(months), []
    y, mo = months[0]
    while (y, mo) < months[-1]:
        if (y, mo) not in have:
            out.append(f"{y}-{mo:02d}")
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    return out


def continuity_problems(plan: dict, data: dict) -> list[str]:
    """A line, title or description that claims an unbroken monthly record, when a dataset the plan uses has a hole."""
    from . import producer
    gaps = {ds: missing_months(data[ds][0]) for ds in producer.used_datasets(plan) if ds in data}
    gaps = {ds: g for ds, g in gaps.items() if g}
    if not gaps:
        return []
    where = [(f"line {line['id']}", f"{line['say']} {line.get('cap', '')}") for line in plan["script"]]
    where += [("title", t) for t in plan["titles"]] + [("description", plan.get("description", ""))]
    hole = "; ".join(f"{ds} has no data for {', '.join(g[:3])}" for ds, g in gaps.items())
    return [f"continuity wording at {w}: {m.group(0)!r} - {hole}, so the record is not unbroken. Say 'since <year>' "
            "or 'over <n> years' instead" for w, text in where if (m := CONTINUITY.search(text))]


def catalog(data: dict) -> str:
    cat = []
    for ds, (series, meta) in data.items():
        keys = sorted(series)
        shown = ", ".join(keys) if len(keys) <= 40 else f"{keys[0]} ... {keys[-1]} ({len(keys)} monthly keys 'YYYY-MM')"
        gap = missing_months(series)
        hole = (f" Missing months: {', '.join(gap)}. Never say 'every month', 'month after month' or 'without a gap' "
                "about this series." if gap else "")
        cat.append(f"- {ds}: {meta['title']} ({meta['publisher']}). Keys: {shown}. {meta.get('caveats') or ''}{hole}")
    if "oews_metro_median" in data:
        cat.append("  oews key = '<SOC>@<CBSA>'. SOC: " + json.dumps(registry.OEWS_OCCUPATIONS) + " CBSA: " + json.dumps(registry.METROS))
    return "\n".join(cat)


def system_prompt(fmt: str, data: dict) -> str:
    schema = (config.ROOT / "contracts" / "plan.schema.json").read_text()
    return "\n\n".join([
        "You plan one video for the YouTube channel Price Tag Atlas: English explainers on the cost of living, built only "
        "from public statistics. Your whole reply is one JSON object that follows the plan schema. No prose, no code fence.",
        "# Rules (written in Korean for the operators; the video itself is in English)\n" + config.prompt("planner"),
        "# Schema\n" + schema,
        "# Datasets you may use (no others exist)\n" + catalog(data),
        "# Expressions\n" + EXPR_DOC + " Never write a computed `value` yourself: leave it out and it is filled in by code. "
        "Every number in a caption or on screen must equal a data point rounded to the digits shown, and the line's "
        "`facts` must list the data points it uses.",
        "# Scene reference\nThe example below shows the parameters of each scene type. Use only parameters that appear "
        "in it. It is a format reference: your video needs its own question, numbers, hook and conclusion.\n"
        + (PLANS / EXAMPLES[fmt]).read_text(),
    ])


def packaging_system() -> str:
    return config.prompt("packaging")


def title_problem(title: str, value: float, con: sqlite3.Connection, past: list, video_id: str) -> str | None:
    """The hard rules a packaging title must meet, whatever it scores. None when it passes."""
    if not 8 <= len(title) <= 100 or title.isupper():
        return "title length or all caps"
    for v, d, _ in reviewer.tokens(title):  # a title may carry the key number, years and round example amounts only
        if not (planmod.round_half_up(abs(value), d) == v or (d == 0 and 1900 <= v <= 2100) or (d == 0 and v >= 100 and v % 50 == 0)):
            return f"title number {v:g} is not the key number"
    if any(re.search(p, title.lower()) for p in reviewer.BANNED + reviewer.ADVICE):
        return "banned or advice wording"
    if benchmark.too_close(title, con):
        return "title is too close to another channel's title"
    series = reviewer.series_of(title)
    if series and reviewer.series_closed(con, series, video_id):
        return "the series already has its episodes for this week"
    for r in past:
        if series and reviewer.series_of(r["title"]) == series:
            continue
        if r["title"] and difflib.SequenceMatcher(None, reviewer.hook_shape(title), reviewer.hook_shape(r["title"])).ratio() >= reviewer.TITLE_LIMIT:
            return "title structure repeats an earlier video"
    return None


def title_test_open(con: sqlite3.Connection) -> bool:
    """A Studio title test may run on a long-form video only while no title experiment is assigning titles (exp009)."""
    r = con.execute("SELECT result FROM experiments WHERE id='exp009-long-narrow-group'").fetchone()
    return r is None or bool(r["result"]) or "exp009-long-narrow-group" in analyst.queued(con)


METRO = re.compile(r"@(\d{5})\b|\b(\d{5}):")
EXPR_DATASET = re.compile(r"\b(?:s|yoy|avg)\(\s*'([a-z0-9_]+)'")


def script_stage_context(con: sqlite3.Connection, fmt: str, video_id: str) -> dict:
    """What the script step will turn back later, read now so the title step does not choose a promise the script cannot keep:
    the same region as the previous video (any format), a third short in a row on the same datasets (reviewer.check_originality,
    rotation_problems). In one run the title promised a city the script step then had to refuse, and the script dropped the
    promise to get past the repetition rules."""
    last = con.execute("SELECT occupation, region, key_expr FROM scripts WHERE video_id<>? ORDER BY created_at DESC, rowid DESC LIMIT 1", (video_id,)).fetchone()
    two = [r["datasets"] for r in con.execute("SELECT datasets FROM scripts WHERE format=? AND video_id<>? ORDER BY created_at DESC, rowid DESC LIMIT 2", (fmt, video_id))]
    metros = {a or b for a, b in METRO.findall(last["key_expr"] or "")} if last else set()
    rotated = set(json.loads(two[0])) if len(two) == 2 and two[0] and two[0] == two[1] else set()
    return {"occupation": last["occupation"] if last else None, "region": last["region"] if last else None, "metros": metros, "rotated": rotated}


def script_stage_problem(expr: str, ctx: dict, n_datasets: int) -> str | None:
    """A candidate whose key number the script step would have to refuse, or None."""
    if ctx["metros"] and {a or b for a, b in METRO.findall(expr)} & ctx["metros"]:
        return "same region as the previous video: the script step turns that back"
    used = set(EXPR_DATASET.findall(expr))
    if n_datasets >= 2 and ctx["rotated"] and used and used <= ctx["rotated"]:
        return "the last two videos used these datasets: the script step turns a third in a row back"
    return None


def decide_packaging(con: sqlite3.Connection, fmt: str, video_id: str, topic: str | None, data: dict, client=None) -> dict | None:
    """Step before the script: three title/promise/key-number candidates, one chosen. The key number is
    computed here from the dataset, so the promise is true before a line of script exists.
    Returns None when no candidate survives the checks; the plan is then written without this step."""
    system = "\n\n".join([packaging_system(), "# Datasets (no others exist)\n" + catalog(data), "# Expressions\n" + EXPR_DOC])
    past = con.execute("SELECT hook, title, insight FROM scripts ORDER BY created_at DESC, rowid DESC LIMIT 30").fetchall()
    user = [f'Video "{video_id}", format "{fmt}".', f"Topic: {topic}" if topic else
            "Choose the question yourself. Prefer the job-by-city calculation angle when that data is listed."]
    if past:
        user.append("Already made. Choose a different question, a different title structure and a different finding:\n"
                    + "\n".join(f"- {r['title'] or r['hook']}" + (f" ({r['insight']})" if r["insight"] else "") for r in past))
    closed = stalled.load(con)
    if gone := stalled.closed_questions(closed)[-20:]:
        user.append("Tried before and given up. Do not ask any of these questions again, in any wording:\n" + "\n".join(f"- {q}" for q in gone))
    sctx = script_stage_context(con, fmt, video_id)
    rules = []
    if sctx["region"] and sctx["region"] != "US":
        rules.append(f"the previous video was about {sctx['region']}: do not choose the same region")
    if sctx["occupation"]:
        rules.append(f"the previous video used the occupation(s) {sctx['occupation']}: choose a different occupation")
    if sctx["rotated"] and len(data) >= 2:
        rules.append("the last two videos used the datasets " + ", ".join(sorted(sctx["rotated"])) + ": the key number must rest on at least one other dataset")
    if rules:
        user.append("The script step turns these back later, so a candidate that breaks one is useless (it is dropped here):\n" + "\n".join(f"- {r}" for r in rules))
    if "oews_metro_median" in data and not reviewer.series_closed(con, "paycheck-vs-rent", video_id):
        user.append('Fixed series, allowed here: one candidate may be titled "Paycheck vs Rent: <occupation>, <city>". It is the only '
                    "title structure that may repeat. Its occupation, city, key number and finding must differ from every earlier episode.")
    ctx = benchmark.planner_context(con)
    if ctx:
        user.append(ctx)
    if learned := learner.planner_context(con):
        user.append(learned)
    if hit := analyst.breakout_context(con, fmt):
        user.append(hit)
    if fix := scorecard.planner_context(con, fmt, only={"title"}):
        user.append(fix)
    cur = curiosity.settings()
    if cur["active"]:
        user.append(
            "Curiosity rules (owner, every video): pick only a question whose answer surprises, shown by the data itself. For each "
            "candidate add \"surprise\": {\"kind\": \"flip\" or \"gap\", \"naive\": {\"expr\": an expression for the obvious measure a "
            "viewer would look at first, \"says\": a few words on what it seems to say}}. flip: the key number points the opposite way "
            f"to the obvious measure (the city that pays more leaves less). gap: the key number is at least {cur['min_gap_ratio']:g} times "
            "as large, or as small, as the obvious measure. Code computes both; a candidate that is not surprising is dropped. "
            "The title is a question to the viewer that ends with '?' and does not contain the key number. "
            "No hype or exaggeration: the two numbers carry the surprise.")
    gate = packscore.gate()
    studio = gate["mode"] == "enforce" and fmt == "long" and gate.get("studio_titles", 0) > 1 and title_test_open(con)
    if gate["mode"] == "enforce":
        user.append(f"Write {gate['candidates']} candidates this time, not three; each must use a different title frame. Code scores "
                    "them and only candidates that name whose money it is early, stay short and do not repeat earlier titles are made.")
    if studio:
        user.append(f"For each candidate also write \"alt_titles\": {gate['studio_titles'] - 1} other wordings of the same promise and "
                    "the same key number (a different frame or word order, same meaning). They go into a YouTube Studio title test.")
    tokens = PACKAGING_TOKENS_GATE if gate["mode"] == "enforce" else PACKAGING_TOKENS
    reply = None
    for attempt in range(PACKAGING_RETRIES + 1):
        msg = claude_api.complete(con, system, [{"role": "user", "content": "\n\n".join(user)}], max_tokens=tokens,
                                  effort="low", video_id=video_id, client=client, stage="packaging")
        try:
            if msg.stop_reason == "max_tokens":  # the thinking ate the allowance: the JSON is cut off, not wrong
                raise ValueError("packaging reply was cut off at the token allowance")
            reply = parse(claude_api.text_of(msg))
            break
        except ValueError as e:
            log.warning(f"packaging reply unusable ({e}); " + ("asking once more with a larger allowance" if attempt < PACKAGING_RETRIES else "giving up"),
                        extra={"video_id": video_id})
            tokens = int(tokens * PACKAGING_RETRY_X)  # one more try at most; the budget check inside complete() still applies to it
    if reply is None:
        if gate["mode"] == "enforce" or cur["active"]:
            raise PlanRejected(["packaging reply is not JSON; no title was scored, so nothing is made from it"])
        log.warning("packaging reply is not JSON; continuing without it", extra={"video_id": video_id})
        return None
    load = lambda ds: data[ds][0]  # noqa: E731
    schema = json.loads(planmod.SCHEMA_PATH.read_text())["properties"]["thumbnail"]["properties"]
    good, dropped, repeats = [], [], 0
    for i, c in enumerate(reply.get("candidates") or []):
        try:
            title, key, th = str(c["title"]).strip(), c["key"], c.get("thumbnail") or {}
            if not stalled.next_content_allowed(closed, title):  # same question as a closed number: not made again under a new one
                repeats += 1
                raise ValueError("same content as a closed video number")
            name, dec = str(key["name"]), int(key.get("decimals", 0))
            if not re.fullmatch(r"[a-z][a-z0-9_]{1,30}", name) or not 0 <= dec <= 3:
                raise ValueError(f"bad key name or decimals: {name[:40]!r} {dec}")
            value = calc.evaluate(str(key["expr"]), load)
            if bad := title_problem(title, value, con, past, video_id):
                raise ValueError(bad)
            if bad := script_stage_problem(str(key["expr"]), sctx, len(data)):
                raise ValueError(bad)
            if fmt == "short" and (bad := scenes.title_draw_problem(title)):  # the code writes this title into the plan; the script cannot shorten it
                raise ValueError(bad)
            sp = None
            if cur["active"]:
                if bad := curiosity.title_problem(title, value):
                    raise ValueError(bad)
                raw_sp = c.get("surprise") or {}
                naive_expr = str((raw_sp.get("naive") or {}).get("expr", ""))
                naive = calc.evaluate(naive_expr, load)
                if bad := curiosity.surprise_problem(naive, value, str(raw_sp.get("kind", "")), float(cur["min_gap_ratio"])):
                    raise ValueError(bad)
                sp = {"kind": raw_sp["kind"], "naive_expr": naive_expr, "naive_value": naive,
                      "naive_says": str((raw_sp.get("naive") or {}).get("says", ""))[:120]}
            text = f"{th.get('label', '')} {th.get('kicker', '')}".lower()
            if any(re.search(p, text) for p in reviewer.BANNED + reviewer.ADVICE):
                raise ValueError("banned or advice wording")
            if th.get("prefix", "") not in schema["prefix"]["enum"] or th.get("suffix", "") not in schema["suffix"]["enum"]:
                raise ValueError("thumbnail prefix or suffix not allowed")
            if not 3 <= len(str(th.get("label", ""))) <= 40 or len(str(th.get("kicker", ""))) > 32:
                raise ValueError("thumbnail label or kicker length")
        except Exception as e:  # noqa: BLE001  one bad candidate must not sink the others
            dropped.append(f"{i}: {type(e).__name__}: {e}"[:120])
            continue
        alts = []
        if studio:
            for a in c.get("alt_titles") or []:
                a = str(a).strip()
                if a and a != title and a not in alts and not title_problem(a, value, con, past, video_id) \
                        and not (cur["active"] and curiosity.title_problem(a, value)):
                    alts.append(a)
        good.append({"surprise": sp, "alts": alts[:gate.get("studio_titles", 3) - 1], "index": i, "title": title, "promise": str(c.get("promise", ""))[:240], "name": name, "expr": str(key["expr"]),
                     "decimals": dec, "value": value, "thumbnail": {"prefix": th.get("prefix", ""), "suffix": th.get("suffix", ""),
                                                                    "label": str(th["label"]), "kicker": str(th.get("kicker", ""))}})
    if dropped:
        log.warning(f"packaging candidates dropped: {dropped}", extra={"video_id": video_id})
    if not good:
        if repeats:  # never fall back to an unchecked plan: the topic itself may be the closed one
            raise PlanRejected([f"packaging: {repeats} candidate(s) repeat the question of a closed video number and no other survived "
                                f"({'; '.join(dropped)[:300]})"])
        if gate["mode"] == "enforce" or cur["active"]:
            raise PlanRejected([f"packaging: no candidate met the hard rules ({'; '.join(dropped)[:300]})"])
        return None
    # title-first gate: every survivor gets a score; in shadow mode the model's pick stands and the scores are only kept
    past_titles = [r["title"] for r in past]
    for g in good:
        g.update(packscore.score(g["title"], fmt, past_titles, g["thumbnail"] if fmt == "long" else None))
        g["passed"] = g["score"] >= gate["pass_score"]
    pick = next((g for g in good if g["index"] == reply.get("pick")), good[0])
    if gate["mode"] == "enforce":
        passing = [g for g in good if g["passed"]]
        if not passing:
            packscore.record(con, video_id, fmt, gate["mode"], good, None)
            best = max(good, key=lambda g: g["score"])
            raise PlanRejected([f"packaging: no title reached {gate['pass_score']} points (best {best['score']}: {best['title']!r}; "
                                f"{'; '.join(best['notes'])})"])
        chosen = max(passing, key=lambda g: (g["score"], g is pick))
    else:
        chosen = pick
    if gate["mode"] != "off":
        packscore.record(con, video_id, fmt, gate["mode"], good, chosen["index"])
        chosen["scores"] = [{"title": g["title"], "score": g["score"], "passed": g["passed"]} for g in good]
        chosen["gate"] = gate["mode"]
    chosen["rejected_titles"] = [g["title"] for g in good if g is not chosen]
    if cur["active"]:
        chosen["curiosity"] = cur["version"]
    return chosen


def apply_packaging(plan: dict, pk: dict) -> None:
    """Write the decision into the plan by code, so the model cannot drift from it."""
    plan["titles"][0] = pk["title"]
    plan["data_points"][pk["name"]] = {"expr": pk["expr"], "note": "key number promised by the title"}
    plan["packaging"] = {"title": pk["title"], "promise": pk["promise"], "key": pk["name"], "rejected_titles": pk["rejected_titles"]}
    if pk.get("curiosity"):  # version boundary: the reviewer checks this plan by the curiosity rules
        sp = pk["surprise"]
        plan["data_points"][curiosity.NAIVE] = {"expr": sp["naive_expr"], "note": f"obvious measure: {sp['naive_says']}"[:200]}
        plan["packaging"]["surprise"] = {"kind": sp["kind"], "naive": curiosity.NAIVE}
        plan["curiosity"] = pk["curiosity"]
    if pk.get("scores"):
        plan["packaging"].update(scores=pk["scores"], gate=pk["gate"], rubric=packscore.RUBRIC)
    if plan.get("format") == "long" and pk.get("alts"):  # Studio title test: same promise, same key number, up to three wordings
        plan["packaging"]["studio_titles"] = [pk["title"], *pk["alts"]]
        plan["titles"][1] = pk["alts"][0]
    if plan.get("format") == "long":
        plan["thumbnail"] = {"number": f"@{pk['name']}|{pk['decimals']}", **{k: v for k, v in pk["thumbnail"].items() if v or k == "label"}}
    else:
        plan.pop("thumbnail", None)


def brief(con: sqlite3.Connection, fmt: str, video_id: str, topic: str | None, pk: dict | None = None) -> str:
    past = con.execute("SELECT video_id, format, hook, occupation, region, title, datasets, insight, scenes, music FROM scripts "
                       "ORDER BY created_at DESC, rowid DESC LIMIT 30").fetchall()
    # what code turned back before; viewer-side lessons come separately from the learner so rejects cannot crowd them out
    lessons = con.execute("SELECT kind, text FROM lessons WHERE kind IN ('review_fail','planner_reject') ORDER BY id DESC LIMIT 6").fetchall()
    lines = [f'Write the plan for video_id "{video_id}", format "{fmt}".',
             f"Topic: {topic}" if topic else "Choose the question yourself. Prefer the job-by-city calculation angle when that data is listed."]
    if past:
        lines.append("Already published or planned, do not repeat their question, hook shape, or the latest occupation and city:\n"
                     + "\n".join(f"- {r['video_id']}: {r['hook']} [{r['occupation'] or '-'} / {r['region'] or '-'}]" for r in past))
        told = [f"- {r['video_id']}: {r['insight']}" for r in past if r["insight"]]
        if told:
            lines.append("What earlier videos already told the viewer. Your `insight` must be something else:\n" + "\n".join(told))
        same = [r for r in past if r["format"] == fmt and r["scenes"]][:5]
        if same:
            lines.append("Each video needs its own shape. Do not reuse these scene sequences or open the same way, use a different "
                         "bpm/progression from the latest one, and build on a different dataset when one is listed:\n"
                         + "\n".join(f"- {r['video_id']}: scenes {r['scenes']}; music {r['music']}; data {r['datasets']}" for r in same))
    if lessons:
        lines.append("Problems code found in earlier plans, do not repeat them:\n" + "\n".join(f"- ({r['kind']}) {r['text']}" for r in lessons))
    if learned := learner.planner_context(con):
        lines.append(learned)
    if fix := scorecard.planner_context(con, fmt, video_id):  # the one remedy under test; records this video as made under it
        lines.append(fix)
    if pk and pk.get("curiosity"):
        lines.append(curiosity.brief(pk, fmt))
    elif pk:
        n = reviewer.OPENING_LINES[fmt]
        lines.append(
            "Packaging was decided before this script and is fixed:\n"
            f"- Title A: {pk['title']}\n- Promise: {pk['promise']}\n"
            f"- Key number: data point `{pk['name']}` = {pk['expr']} (computes to {pk['value']:.4f}, shown with {pk['decimals']} decimals)\n"
            f"Write the script to keep that promise: include the data point `{pk['name']}` with exactly that expr, and state the "
            f"number within the first {n} lines (list `{pk['name']}` in that line's facts and show it in the caption or scene). "
            "titles[1] is your own second wording of the same promise. Do not write `packaging` or `thumbnail`; code adds them.")
    elif ctx := benchmark.planner_context(con):
        lines.append(ctx)
    lines.append("Write `insight`: one sentence with the single new thing this video tells the viewer, and `facts` naming the "
                 "data points it rests on (at least one computed from a dataset and used in the script).")
    return "\n\n".join(lines)


def _open_at_end(text: str, start: int) -> bool:
    """True when the object starting at `start` is still open where the text ends (braces and brackets, strings skipped)."""
    depth, in_str, esc = 0, False, False
    for ch in text[start:]:
        if in_str:
            in_str, esc = (not (ch == '"' and not esc)), (ch == "\\" and not esc)
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return depth > 0 or in_str


def parse(text: str) -> dict:
    """The first JSON object in a reply. Prose or a code fence around it is ignored, including prose after it that has braces of its own."""
    dec = json.JSONDecoder()
    first = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except json.JSONDecodeError as e:
            if _open_at_end(text, m.start()):  # the reply ends inside this object: cut off. An object inside it is only a piece, never the answer
                raise ValueError(f"the JSON object is cut off: {e}") from e
            first = first or e  # something else broke it (a brace in prose before the real object): look at the next brace
            continue
        if isinstance(obj, dict):
            return obj
    if first is None:
        raise ValueError("no JSON object in the reply")
    raise ValueError(f"no complete JSON object in the reply: {first}")



def description_problems(plan: dict) -> list[str]:
    """`description` is the two lines a viewer sees under the video: one hook, no method notes, and only
    numbers that are data points. Sources and caveats are added by the packager below it."""
    from . import packager
    text = plan.get("description", "")
    out = []
    if not text.strip() or len(text) > packager.LEAD_MAX:
        out.append(f"description is {len(text)} characters; write 1-2 viewer-facing sentences, at most {packager.LEAD_MAX} "
                   "(the question and the key number; no method, no source names)")
    allv = list(plan["data_points"].values())
    out += [f"description number {tok[0]:g} has no data point" for tok in reviewer.tokens(text) if not reviewer._matches(tok, allv)]
    return out


def axis_problems(plan: dict, tl: dict, load) -> list[str]:
    """A line chart whose data leaves its y range is turned back here, before the render (a 6-minute render plus a review
    call used to be spent to find it). The drawing is the one graph_check reads, so the two cannot disagree."""
    from . import graph_check
    out = []
    for f in graph_check.plan_findings(plan, tl, load=load)["scale"]:
        if f.get("scene") == "line_chart" and "outside the chart box" in f["problem"]:
            lo, hi = f["y"]
            out.append(f"scene {f['line']}: line chart axis y=[{lo}, {hi}] is too small for the data ({f['month']} = {f['value']}); "
                       "widen y (and keep every tick inside it) so the whole line is inside the chart")
    return out


def problems(plan: dict, con: sqlite3.Connection, data: dict) -> tuple[list[str], dict | None]:
    """Everything that can be checked before rendering. Returns (problems, filled plan)."""
    try:
        jsonschema.validate(plan, json.loads(planmod.SCHEMA_PATH.read_text()))
    except jsonschema.ValidationError as e:
        return [f"schema: {e.message[:300]} at {'/'.join(map(str, e.absolute_path))}"], None
    unknown = sorted({s["dataset"] for s in plan["sources"]} - set(data))
    if unknown:
        return [f"unknown or unavailable dataset: {unknown}"], None
    load = lambda ds: data[ds][0]  # noqa: E731
    for dp in plan["data_points"].values():
        dp.pop("value", None) if "expr" in dp else None
    try:
        filled = planmod.fill_values(plan, load)
        filled, _ = numberwords.apply(filled)  # off unless config/number_speech.json says on; touches `say` only
        resolved = planmod.resolve(filled)
    except Exception as e:  # noqa: BLE001
        return [f"data points: {e}"], None
    out = list(reviewer.check_numbers(resolved, load))
    for kind, hits in reviewer.check_language(filled).items():
        out += [f"{kind} wording: {h!r}" for h in hits]
    out += reviewer.check_originality(filled, con)
    out += reviewer.check_packaging_numbers(filled) + reviewer.check_promise(filled) + reviewer.check_insight(filled)
    out += rotation_problems(filled, con, data)
    out += [f"title is too close to another channel's title: {t!r}" for t in filled["titles"] if benchmark.too_close(t, con)]
    out += description_problems(filled)
    out += continuity_problems(filled, data)
    words = sum(len(line["say"].split()) for line in filled["script"])
    lo, hi = reviewer.length_limits(filled)[0]
    if not lo <= words <= hi:
        out.append(f"{words} spoken words, expected {lo}-{hi}")
    if not filled["source_line"].lower().startswith("source"):
        out.append("source_line must start with 'Source'")
    if not filled["disclosure"]["ai_voice"] or filled["disclosure"]["realistic_synthetic_footage"]:
        out.append("disclosure must be ai_voice=true, realistic_synthetic_footage=false")
    if not out:  # draw three moments of every line: catches bad scene parameters and text off the frame
        try:
            tl = frames.timeline(resolved, [len(line["say"].split()) * SECONDS_PER_WORD / float(line.get("speed", 1))
                                            for line in resolved["script"]])
            out += reviewer.check_layout(resolved, tl, load) + reviewer.check_intro(filled, tl) + curiosity.check(filled, tl)
            out += axis_problems(resolved, tl, load)
        except Exception as e:  # noqa: BLE001
            out.append(f"a scene cannot be drawn: {type(e).__name__}: {e}")
    return out, filled


def editor_problems(con: sqlite3.Connection, filled: dict, data: dict, client, vid: str) -> list[str]:
    """What the editor finds in the text of a plan that passed the code checks. A pass that cannot run is not a
    problem with the plan: the reviewer runs the editor again on the render, and holds the video if it cannot."""
    from . import editor, producer
    try:
        metas = {ds: data[ds][1] for ds in producer.used_datasets(filled) if ds in data}
        issues = editor.read_text(con, filled, planmod.resolve(filled), metas, client=client, video_id=vid)
    except Exception as e:  # noqa: BLE001
        log.warning(f"editor could not read the plan before rendering: {type(e).__name__}: {str(e)[:160]}", extra={"video_id": vid})
        return []
    return [f"{i['kind']} at {i['where']}: {i['quote']!r} - {i['problem']}" for i in issues]


def rotation_problems(plan: dict, con: sqlite3.Connection, data: dict) -> list[str]:
    """When more than one dataset is on hand, a third video in a row on the same data is turned back."""
    if len(data) < 2:
        return []
    mine = json.dumps(sorted({s["dataset"] for s in plan["sources"]}))
    last = [r["datasets"] for r in con.execute("SELECT datasets FROM scripts WHERE format=? AND video_id<>? ORDER BY created_at DESC, "
                                               "rowid DESC LIMIT 2", (plan["format"], plan["video_id"]))]
    if len(last) == 2 and last[0] == last[1] == mine:
        return [f"the last two {plan['format']} videos used the same datasets {mine}: build this one on a different dataset"]
    return []


def long_cut_brief() -> str:
    return "\n\n" + config.prompt("long_cut", words=f"{reviewer.WORDS_L[0]}-{reviewer.WORDS_L[1]}",
                                  minutes=f"{reviewer.SECONDS_L[0] / 60:.0f}-{reviewer.SECONDS_L[1] / 60:.0f}")


def _value_text(dps: dict, name: str) -> str | None:
    try:
        return f"{planmod.dp_value(dps[name]):g}"
    except (KeyError, TypeError, ValueError):
        return None


def repair_hints(found: list[str], plan: dict | None, data: dict | None = None) -> list[str]:
    """Concrete next steps for the problem kinds that send plans back most often, built only from the problem text and the plan
    itself. They ride along with the usual problem list in the same revision message: no extra call, no extra attempt, no
    change to what is checked. A kind that has no rule here is sent back as before."""
    hints: list[str] = []
    plan = plan if isinstance(plan, dict) else {}
    dps = plan.get("data_points") if isinstance(plan.get("data_points"), dict) else {}
    lines = plan.get("script") if isinstance(plan.get("script"), list) else []
    for p in found:
        m = re.search(r"(\d+) spoken words, expected (\d+)-(\d+)", p)
        if m:
            n, lo, hi = map(int, m.groups())
            mid = (lo + hi) // 2
            if n > hi:
                longest = sorted(((len(str(x.get("say", "")).split()), str(x.get("id", i))) for i, x in enumerate(lines)
                                  if isinstance(x, dict)), reverse=True)[:3]
                hints.append(f"Length: the script has {n} spoken words and the most allowed is {hi}. Cut at least {n - hi} words "
                             f"(aim for about {mid}) from the `say` text; only `say` counts. Longest lines: "
                             + ", ".join(f"{i} ({w} words)" for w, i in longest) + ". Do not cut a line that carries the promised number.")
            elif n < lo:
                hints.append(f"Length: the script has {n} spoken words and at least {lo} are needed. Add at least {lo - n} words "
                             f"(aim for about {mid}) to the `say` text by developing lines that already carry a data point; "
                             "do not repeat earlier sentences.")
        m = re.search(r"the promised number \((\w+)\) is not stated in the first (\d+) lines", p)
        if m:
            key, n = m.group(1), m.group(2)
            v = _value_text(dps, key)
            hints.append(f"Opening: within the first {n} lines one line must list `{key}` in its `facts` and show that number in its "
                         f"`cap`" + (f" (its value is {v})" if v else "") + f" or use \"@{key}\" in its scene. Later lines do not count.")
        bad = re.findall(r"insight number ([\d.]+) is not backed", p)
        if bad:
            facts = (plan.get("insight") or {}).get("facts") or []
            have = ", ".join(f"{f}={_value_text(dps, f)}" for f in facts if _value_text(dps, f)) or "none"
            hints.append("Insight: every number written in `insight.text` must equal (rounded the same way) a data point listed in "
                         f"`insight.facts`; years and round figures count as numbers. Remove {', '.join(sorted(set(bad)))} from the text, "
                         f"or add a data point with that value to `insight.facts`. Values in `insight.facts` now: {have}.")
        if re.search(r"(caption number|on-screen number) [\d.]+", p):
            hints.append("Numbers on screen: a number in a `cap` or in scene text must equal a data point named in that same line's "
                         "`facts`. Add the data point to the line's `facts` and write it through `@name`, or remove the number.")
        if "build this one on a different dataset" in p and data:
            m = re.search(r"used the same datasets (\[.*?\])", p)
            used = set(json.loads(m.group(1))) if m else set()
            other = sorted(set(data) - used)
            if other:
                hints.append("Datasets: choose from the ones not used by the last two videos: " + ", ".join(other) + ".")
    return list(dict.fromkeys(hints))[:5]


def hint_text(found: list[str], plan: dict | None, data: dict | None = None) -> str:
    hints = repair_hints(found, plan, data)
    return ("\nHow to fix the usual ones:\n" + "\n".join(f"- {h}" for h in hints)) if hints else ""


FAILED_DIR = "failed_plans"  # under config.DATA_DIR: the private saved state, never the public repository


def record_failed_attempt(vid: str, attempt: int, found: list[str], plan: dict | None) -> None:
    """Keep what a turned-back plan said and why: one JSON line per failed attempt in DATA_DIR/failed_plans/<video_id>.jsonl.
    A rejected plan used to leave nothing but the first problem in the run log, so no later study could replay it. Bookkeeping
    only: it changes no decision and never raises."""
    try:
        d = config.DATA_DIR / FAILED_DIR
        d.mkdir(parents=True, exist_ok=True)
        rec = {"video_id": vid, "attempt": attempt, "problems": [str(f)[:400] for f in found[:25]], "plan": plan}
        with open(d / f"{vid}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except (OSError, TypeError, ValueError) as e:  # noqa: BLE001
        log.warning(f"failed plan was not kept: {type(e).__name__}", extra={"video_id": vid})


def generate(con: sqlite3.Connection, *, fmt: str = "short", topic: str | None = None, client=None,
             data: dict | None = None, save: bool = True, variant: str | None = None,
             length: str | None = None, title_bar: bool = False, env: str | None = None) -> Path | dict:
    """Ask the model for a plan, check it, send the problems back up to twice. Raises PlanRejected if it never passes.
    In the environments where the reviewer runs the editor pass, the editor also reads the plan here, before rendering."""
    env = env or config.APP_ENV
    data = data if data is not None else available_datasets()
    if not data:
        raise RuntimeError("no dataset is cached; run `pta fetch <dataset>` first")
    vid = next_id(con, fmt)
    system = system_prompt(fmt, data)
    try:
        pk = decide_packaging(con, fmt, vid, topic, data, client) if PACKAGING else None
    except PlanRejected as e:  # the title-first gate turned every candidate back: no script is written for it
        con.execute("INSERT INTO lessons(video_id, kind, text) VALUES(?,?,?)", (vid, "planner_reject", "; ".join(e.problems)[:500]))
        con.commit()
        raise
    long_cut = fmt == "long" and length == "L"
    messages: list[dict] = [{"role": "user", "content": brief(con, fmt, vid, topic, pk) + (long_cut_brief() if long_cut else "")}]
    found: list[str] = []
    for attempt in range(MAX_REVISIONS + 1):
        msg = claude_api.complete(con, system, messages, max_tokens=MAX_TOKENS_L if long_cut else MAX_TOKENS[fmt], video_id=vid, client=client)
        plan = None
        try:
            if msg.stop_reason == "max_tokens":
                raise ValueError("reply was cut off; write a shorter plan")
            plan = parse(claude_api.text_of(msg))
            plan["video_id"] = vid
            plan.pop("style_variant", None)
            plan.pop("packaging", None)
            plan.pop("length_variant", None)
            plan.pop("title_bar", None)
            plan.pop("topic_slot", None)  # exp008: set by the daily run, never by the model
            plan.pop("trend_id", None)
            plan.pop("curiosity", None)  # stamped by code from the packaging step
            if long_cut:
                plan["length_variant"] = "L"
            if pk:
                apply_packaging(plan, pk)
            if variant and variant != "A":
                plan["style_variant"] = variant
            if title_bar and fmt == "short" and isinstance(plan.get("titles"), list) and plan["titles"] and isinstance(plan["titles"][0], str):
                if reviewer.check_title_bar({**plan, "title_bar": True}):  # the title is already decided: no band, counted as N
                    log.warning("title does not fit the title band; rendering without it", extra={"video_id": vid})
                else:
                    plan["title_bar"] = True
            found, filled = problems(plan, con, data)
            if not found and filled and not stalled.next_content_allowed(stalled.load(con), str((filled.get("titles") or [""])[0])):
                found = ["the main question repeats a closed video number's question; ask a different question"]
            if not found and filled and env in reviewer.EDITOR_ENVS:
                found = editor_problems(con, filled, data, client, vid)
        except ValueError as e:
            found, filled = [f"reply is not valid JSON: {e}"], None
        if not found and filled:
            if not save:
                return filled
            path = PLANS / f"{vid}-{re.sub(r'[^a-z0-9]+', '-', filled['topic'].lower()).strip('-')[:40]}.json"
            path.write_text(json.dumps(filled, indent=2, ensure_ascii=False) + "\n")
            log.info(f"plan accepted after {attempt} revision(s): {path.name}", extra={"video_id": vid})
            return path
        # the first problem, cut short: enough to count which rule sends plans back (run log is private, never the Actions log)
        log.warning(f"plan attempt {attempt + 1} has {len(found)} problem(s); first: {str(found[0])[:160]}", extra={"video_id": vid})
        record_failed_attempt(vid, attempt + 1, found, plan if isinstance(plan, dict) else None)
        messages += [{"role": "assistant", "content": msg.content},
                     {"role": "user", "content": "The plan was checked and these problems were found. Fix every one. A sentence that "
                      "states something the data points and dataset notes do not establish is removed or replaced by one that "
                      "a data point carries; do not reword it into a softer claim. Keep the word count in range "
                      "and reply with the complete corrected JSON object only.\n" + "\n".join(f"- {p}" for p in found[:25])
                      + hint_text(found, filled or plan, data)}]
    tried = ""
    if isinstance(locals().get("plan"), dict) and isinstance(plan.get("titles"), list) and plan["titles"]:
        tried = f" | title tried: '{str(plan['titles'][0])[:150]}'"  # kept so a closed number's question is known (stalled.py)
    con.execute("INSERT INTO lessons(video_id, kind, text) VALUES(?,?,?)",
                (vid, "planner_reject", "; ".join(found[:5])[:480] + tried))
    con.commit()
    raise PlanRejected(found)


LOCKED = ("packaging", "curiosity", "thumbnail", "style_variant", "length_variant", "title_bar", "topic_slot", "trend_id", "occupation", "region")


def revise(con: sqlite3.Connection, plan_path: str | Path, issues: list[str], *, client=None, data: dict | None = None,
           env: str | None = None) -> Path:
    """One rewrite of a plan whose render the review turned back (owner, 2026-12-02): the findings go to the writer,
    the corrected plan passes the same checks as a new plan, and it replaces the file under the same video id.
    Title, packaging and thumbnail stay as decided. Raises PlanRejected when the rewrite does not pass."""
    env = env or config.APP_ENV
    data = data if data is not None else available_datasets()
    path = Path(plan_path)
    prior = json.loads(path.read_text())
    vid, fmt = prior["video_id"], prior["format"]
    long_cut = prior.get("length_variant") == "L"
    key = (prior.get("packaging") or {}).get("key")
    messages: list[dict] = [{"role": "user", "content": (
        f'This is the plan for video_id "{vid}". It was rendered and the finished video was reviewed. The review found the '
        "problems listed below and the video was not uploaded. Fix every one. A sentence that states something the data points "
        "and dataset notes do not establish is removed or replaced by one that a data point carries. Change only what the "
        "problems require: keep the question, the titles, the data points and the chapter order, and keep the word count in "
        "range. Do not write `packaging` or `thumbnail`; code keeps them. Reply with the complete corrected JSON object only.\n\n"
        "Problems:\n" + "\n".join(f"- {p}" for p in issues[:25]) + "\n\nPlan:\n" + json.dumps(prior, ensure_ascii=False))}]
    system = system_prompt(fmt, data)
    found: list[str] = []
    for attempt in range(2):  # the rewrite, and one correction of the rewrite
        msg = claude_api.complete(con, system, messages, max_tokens=MAX_TOKENS_L if long_cut else MAX_TOKENS[fmt], video_id=vid, client=client)
        plan = None
        try:
            if msg.stop_reason == "max_tokens":
                raise ValueError("reply was cut off")
            plan = parse(claude_api.text_of(msg))
            plan["video_id"] = vid
            plan["titles"] = [prior["titles"][0], *plan.get("titles", prior["titles"])[1:]]
            for k in LOCKED:
                plan.pop(k, None)
                if k in prior:
                    plan[k] = prior[k]
            if key and key in prior["data_points"]:
                plan.setdefault("data_points", {})[key] = {k: v for k, v in prior["data_points"][key].items() if k != "value"}
            found, filled = problems(plan, con, data)
            if not found and filled and env in reviewer.EDITOR_ENVS:
                found = editor_problems(con, filled, data, client, vid)
        except ValueError as e:
            found, filled = [f"reply is not valid JSON: {e}"], None
        if not found and filled:
            path.write_text(json.dumps(filled, indent=2, ensure_ascii=False) + "\n")
            log.info(f"plan rewritten after review, {attempt} correction(s): {path.name}", extra={"video_id": vid})
            return path
        messages += [{"role": "assistant", "content": msg.content},
                     {"role": "user", "content": "The rewrite was checked and these problems were found. Fix every one and reply with "
                      "the complete corrected JSON object only.\n" + "\n".join(f"- {p}" for p in found[:25])
                      + hint_text(found, filled or plan, data)}]
    raise PlanRejected(found)
