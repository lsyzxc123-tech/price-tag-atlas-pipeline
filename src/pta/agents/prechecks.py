"""Code-only checks that need neither the picture nor an API call. `reviewer.preflight` runs them right after
`producer.prepare`, and `reviewer.review` runs them again on the finished file, so a video that would fail them is
never rendered and the paid editor pass never sees it.

Each function returns a list of findings (empty = pass). A finding says what is wrong and where.
  scene_values      a unit-grid counter must end on the number of squares the grid ends with (12-04, s006: the counter
                    showed a different number than the scene it sat in)
  data_period       a month named in the script must exist in the dataset it is read from; a claim of an unbroken
                    record against a dataset with a missing month (12-03: "every month since 2017" with 2025-10 absent)
  text_hygiene      stray markup, unfilled "@name", "nan"/"None", doubled words, doubled spaces, unbalanced quotes
"""
from __future__ import annotations

import re


MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
MONTH_YEAR = re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(\d{4})\b", re.I)
KEY = re.compile(r"(\d{4})-(\d{2})")
CONTINUITY = re.compile(r"\b(every|each)( single)? month\b|\bmonth after month\b|\bmonth by month\b|\bwithout (a|any) (gap|break)\b|"
                        r"\b(unbroken|uninterrupted|nonstop|non-stop)\b", re.I)
ALLOWED_DOUBLES = {"that", "had", "very", "no", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
SHOWN_KEYS = {"title", "label", "note", "sub", "kicker", "text", "caption", "bite_label", "lines", "prefix", "suffix"}  # as in reviewer.TEXT_KEYS


def _walk(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, node


def scene_values(plan: dict) -> list[str]:
    """Numbers drawn by a scene against what the same scene draws next to them. Only the unit grid has a counter:
    a counter that starts at the grid's base must stop on base - fade (squares that fade) or base + add (squares
    that arrive), and a grid with neither must not change it. Compared as shown, to the whole number."""
    errs = []
    for i, line in enumerate(plan["script"]):
        sp, name = line["scene"], line.get("id", i)
        if sp.get("type") != "unit_grid" or not sp.get("counter"):
            continue
        base, add, fade = int(sp.get("base", 100)), int(sp.get("add", 0)), int(sp.get("fade", 0))
        ctr = sp["counter"]
        a, b = float(ctr["from"]), float(ctr["to"])
        if int(a) != base:
            continue  # the counter counts something other than squares (dollars in another unit): not comparable
        want = base - fade + add
        shown = f"{ctr.get('prefix', '')}{b:.0f}{ctr.get('suffix', '')}"
        if int(round(b)) != want:
            errs.append(f"line {name}: counter ends on {shown} but the grid ends with {want} squares "
                        f"(base {base}, add {add}, fade {fade})")
        if add and fade:
            errs.append(f"line {name}: a grid cannot add and fade squares in one scene (the counter follows only one)")
    return errs


def _monthly(data: dict) -> dict[str, set[tuple[int, int]]]:
    out = {}
    for ds, series in data.items():
        ms = {(int(m.group(1)), int(m.group(2))) for k in series if (m := KEY.fullmatch(str(k)))}
        if len(ms) >= 2:
            out[ds] = ms
    return out


def _texts(plan: dict) -> list[tuple[str, str]]:
    """Every sentence a viewer reads or hears, with where it is."""
    out = []
    for i, line in enumerate(plan["script"]):
        name = line.get("id", i)
        out += [(f"line {name} say", line.get("say", "")), (f"line {name} caption", line.get("cap", ""))]
        out += [(f"line {name} scene {p}", v) for p, v in _walk(line["scene"])
                if isinstance(v, str) and re.sub(r"\[\d+\]", "", p).rsplit(".", 1)[-1] in SHOWN_KEYS]
    out += [("title", t) for t in plan.get("titles", [])]
    out.append(("description", plan.get("description", "")))
    return out


def data_period(plan: dict, data: dict) -> list[str]:
    """`data`: dataset id -> series ({'YYYY-MM': value}) for the datasets the plan uses."""
    from .planner import missing_months
    monthly = _monthly(data)
    if not monthly:
        return []
    errs, holes = [], {ds: missing_months({f"{y}-{m:02d}": 0 for y, m in ms}) for ds, ms in monthly.items()}
    holes = {ds: h for ds, h in holes.items() if h}
    lo, hi = min(min(m) for m in monthly.values()), max(max(m) for m in monthly.values())
    for where, text in _texts(plan):
        for m in MONTH_YEAR.finditer(text):
            ym = (int(m.group(2)), MONTHS.index(m.group(1).lower()) + 1)
            if lo <= ym <= hi and not any(ym in ms for ms in monthly.values()):
                errs.append(f"{where}: {m.group(0)!r} has no value in any dataset this video uses")
            elif ym > hi:
                errs.append(f"{where}: {m.group(0)!r} is after the newest data ({hi[0]}-{hi[1]:02d})")
        if holes and (c := CONTINUITY.search(text)):
            hole = "; ".join(f"{ds} has no data for {', '.join(h[:3])}" for ds, h in holes.items())
            errs.append(f"{where}: {c.group(0)!r} claims an unbroken record but {hole}")
    return errs


def text_hygiene(plan: dict) -> list[str]:
    errs = []
    for where, text in _texts(plan):
        if not text:
            continue
        low = text.lower()
        if re.search(r"@\w+|[{}|]|\*\*|\bTODO\b|\bTBD\b|\blorem\b", text):
            errs.append(f"{where}: leftover markup or placeholder in {text[:60]!r}")
        if re.search(r"\b(nan|none|null|undefined|inf)\b", low) and not re.search(r"\bnone of\b|\bno one\b|\bnone\b of", low):
            errs.append(f"{where}: looks like an unfilled value ({text[:60]!r})")
        for m in re.finditer(r"\b([a-z']+)\s+\1\b", low):
            if m.group(1) not in ALLOWED_DOUBLES:
                errs.append(f"{where}: doubled word {m.group(0)!r}")
        if re.search(r"\S {2,}\S", text):
            errs.append(f"{where}: double space in {text[:60]!r}")
        if re.search(r"\s[,.;:!?]", text) or re.search(r"[,;:]{2,}|[!?]{2,}|\.{4,}", text):
            errs.append(f"{where}: spacing or punctuation slip in {text[:60]!r}")
        if text.count('"') % 2 or text.count("(") != text.count(")") or text.count("“") != text.count("”"):
            errs.append(f"{where}: unbalanced quote or bracket in {text[:60]!r}")
    return errs
