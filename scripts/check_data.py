"""Fetch every registered dataset from its sources and check the values are plausible.
Usage: python scripts/check_data.py     Exit code 1 if any dataset fails.
"""
from __future__ import annotations

import sys

from pta.adapters.datasets import registry, store
from pta.core import db
from pta.core.log import mask

# (min, max) for every value, and the fewest rows that count as a complete download
RANGES = {
    "cpi_u": (5, 500, 1000),
    "oews_metro_median": (20_000, 300_000, 25),
    "acs_metro_rent": (400, 6_000, 5),
    "hud_rent50": (400, 6_000, 5),
}


def main() -> int:
    con = db.connect()
    bad = 0
    print("| dataset | result | source | rows | min | max | period |\n|---|---|---|---|---|---|---|")
    for ds in registry.DATASETS:
        try:
            meta = store.fetch(ds, con)
            series, _ = store.load(ds)
            lo, hi, rows = RANGES.get(ds, (float("-inf"), float("inf"), 1))
            vals = list(series.values())
            problems = []
            if len(vals) < rows:
                problems.append(f"only {len(vals)} rows")
            out = [k for k, v in series.items() if not lo <= v <= hi]
            if out:
                problems.append(f"out of range: {out[:5]}")
            if not (meta["is_primary_source"] or meta.get("primary_check")):
                problems.append("came from a mirror, not the publisher")
            res = "FAIL: " + "; ".join(problems) if problems else "OK"
            bad += bool(problems)
            print(f"| {ds} | {res} | {'primary' if meta['is_primary_source'] else 'primary+history' if meta.get('primary_check') else 'mirror'} | {len(vals)} | {min(vals):,.1f} | {max(vals):,.1f} | {meta['first']} to {meta['last']} |")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(mask(f"| {ds} | FAIL: {type(e).__name__}: {str(e)[:160]} | | | | | |"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
