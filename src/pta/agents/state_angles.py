"""Story angles found in code from the state table (staged dataset `acs_state`, not wired into the daily run).

The planner picks keys without seeing values, so on a 52-area table it would guess which states make a story. This
module reads the values and proposes angles that already pass the curiosity surprise rule (agents/curiosity.py): the
obvious measure and the result point in opposite directions (`flip`). Every number comes back as an expression on the
dataset, so the plan's numbers are still filled and checked by code, never typed by the model.

Angles:
- rent_flip: state A has the higher rent, yet B's renters give up a larger share of income (burden).
- income_flip: state A has the higher household income, yet its renters carry the heavier burden.
- extreme: the heaviest and lightest burden, with the rent of each, as a ranking opener.

Nothing here calls the network or the planner. Wiring it in (a planner hint, a topic slot) is a separate, approved step.
"""
from __future__ import annotations

from itertools import permutations

from ..adapters.datasets.registry import STATES, Series

DATASET = "acs_state"
NAMES = {postal: name for postal, name in STATES.values()}
RATIO_CAP = 1.6
BURDEN_CAP = 50.0  # B25071 is published as "50.0+" above this; a capped value cannot carry a comparison


def _expr(postal: str, measure: str) -> str:
    return f"s('{DATASET}','{postal}:{measure}')"


def table(series: Series, *, exclude: tuple[str, ...] = ()) -> dict[str, dict[str, float]]:
    """{postal: {rent, income, burden}} for areas that have all three measures and an uncapped burden."""
    out: dict[str, dict[str, float]] = {}
    for postal in NAMES:
        if postal in exclude:
            continue
        row = {m: series.get(f"{postal}:{m}") for m in ("rent", "income", "burden")}
        if all(isinstance(v, (int, float)) and v > 0 for v in row.values()) and row["burden"] < BURDEN_CAP:
            out[postal] = row  # type: ignore[assignment]
    return out


def _flip(t: dict, naive: str, min_naive_ratio: float, min_burden_gap: float) -> list[dict]:
    found = []
    for a, b in permutations(t, 2):
        ra, rb = t[a][naive], t[b][naive]
        ba, bb = t[a]["burden"], t[b]["burden"]
        if naive == "rent" and not (ra >= rb * min_naive_ratio and bb - ba >= min_burden_gap):
            continue  # a costs more, b's renters still give up more
        if naive == "income" and not (ra >= rb * min_naive_ratio and ba - bb >= min_burden_gap):
            continue  # a earns more, a's renters still give up more
        heavier = b if naive == "rent" else a
        found.append({
            "kind": f"{naive}_flip", "states": [a, b], "names": [NAMES[a], NAMES[b]], "heavier": heavier,
            "naive": {"measure": naive, "a": _expr(a, naive), "b": _expr(b, naive), "ratio": round(ra / rb, 3)},
            "result": {"measure": "burden", "a": _expr(a, "burden"), "b": _expr(b, "burden"),
                       "gap_points": round(abs(ba - bb), 1)},
            # burden gap counts fully, the obvious measure's ratio only up to RATIO_CAP: a 4x rent gap between a rich
            # district and a poor territory is real but says less than a close pair whose burdens cross
            "score": round(min(ra / rb, RATIO_CAP) * abs(ba - bb), 3),
        })
    return found


def angles(series: Series, *, exclude: tuple[str, ...] = ("PR",), min_naive_ratio: float = 1.15,
           min_burden_gap: float = 2.0, limit: int = 6, used: set[frozenset] | None = None) -> list[dict]:
    """Angles ranked by strength, at most `limit` in total (extreme included), each pair once. `used` holds state pairs already made into a video
    (frozenset of two postal codes) so a follow-up never repeats a pair. Thresholds keep the contrast visible on screen:
    the obvious measure differs by at least 15 percent and the burden by at least two percentage points. Puerto Rico is
    left out by default: the channel explains U.S. state living costs, and its incomes sit far below every state."""
    t = table(series, exclude=exclude)
    used = used or set()
    flips = _flip(t, "rent", min_naive_ratio, min_burden_gap) + _flip(t, "income", min_naive_ratio, min_burden_gap)
    flips.sort(key=lambda x: (-x["score"], x["states"]))
    out, seen = [], set(used)
    for f in flips:
        if len(out) >= limit:
            break
        pair = frozenset(f["states"])
        if pair in seen:
            continue
        seen.add(pair)
        out.append(f)
    # extreme counts toward `limit`, skips a pair already used or proposed, and needs a visible gap: equal burdens
    # (or a gap under min_burden_gap) are no ranking story
    if len(out) < limit and len(t) >= 2:
        hi = max(t, key=lambda p: (t[p]["burden"], p))
        lo = min(t, key=lambda p: (t[p]["burden"], p))
        gap = t[hi]["burden"] - t[lo]["burden"]
        if hi != lo and gap >= min_burden_gap and frozenset((hi, lo)) not in seen:
            out.append({"kind": "extreme", "states": [hi, lo], "names": [NAMES[hi], NAMES[lo]], "heavier": hi,
                        "result": {"measure": "burden", "a": _expr(hi, "burden"), "b": _expr(lo, "burden"),
                                   "gap_points": round(gap, 1)},
                        "rent": {"a": _expr(hi, "rent"), "b": _expr(lo, "rent")}, "score": 0.0})
    return out
