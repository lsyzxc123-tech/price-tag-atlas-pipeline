"""Staged state dataset (acs_state) and the angles found from it. No network: Census responses are built here."""
import json

import pytest

from pta import calc
from pta.adapters import http
from pta.adapters.datasets import registry, store
from pta.agents import state_angles

HEAD = ["NAME", "B25064_001E", "B19013_001E", "B25071_001E", "state"]
# made-up values shaped like the real response; only their order matters to the tests
ROWS = {
    "06": ("California", 2000, 95000, 33.0), "48": ("Texas", 1400, 76000, 30.0), "12": ("Florida", 1700, 72000, 36.0),
    "36": ("New York", 1650, 82000, 32.0), "28": ("Mississippi", 900, 54000, 29.0), "11": ("District of Columbia", 1900,
    105000, 27.0), "15": ("Hawaii", 2000, 98000, 50.0), "72": ("Puerto Rico", 500, 25000, 31.0),
}


def response(rows=ROWS, extra=()):
    body = [HEAD] + [[n, str(r), str(i), str(b), f] for f, (n, r, i, b) in rows.items()] + list(extra)
    return json.dumps(body).encode()


def full_response():
    """All 52 areas, so the min_rows check (100) passes."""
    rows = {f: (name, 1000 + int(f) * 10, 50000 + int(f) * 300, 25.0 + int(f) % 10) for f, (_, name) in registry.STATES.items()}
    return response(rows)


def test_parser_keys_values_and_missing_codes():
    raw = response(extra=[["Nowhere", "1", "1", "1", "99"], ["Alaska", "-666666666", None, "x", "02"]])
    s, period = registry.parse_acs_state(raw)
    assert period == f"ACS {registry.ACS_YEAR} 1-year"
    assert s["CA:rent"] == 2000 and s["CA:income"] == 95000 and s["CA:burden"] == 33.0
    assert not [k for k in s if k.startswith("AK:")]  # negative code, null and text are all "not available"
    assert len(s) == 3 * len(ROWS)  # unknown FIPS 99 skipped


@pytest.mark.parametrize("raw", [b"<html>invalid key</html>", b'{"error": 1}', json.dumps([["NAME", "state"]]).encode()])
def test_parser_refuses_wrong_shapes(raw):
    with pytest.raises(ValueError):
        registry.parse_acs_state(raw)


def test_staged_dataset_is_not_used_by_the_daily_run_or_the_planner():
    assert "acs_state" not in registry.DATASETS  # daily.py and planner.py iterate DATASETS only
    assert registry.lookup("acs_state").id == "acs_state" and registry.lookup("cpi_u").id == "cpi_u"
    with pytest.raises(KeyError):
        registry.lookup("nope")


def test_fetch_sends_key_without_storing_it_and_checks_rows(env, con, monkeypatch):
    monkeypatch.setenv("CENSUS_API_KEY", "secret123")
    seen = []

    def get(url):
        seen.append(url)
        return full_response()
    meta = store.fetch("acs_state", con, _get=get)
    series, _ = store.load("acs_state")
    assert seen[0].startswith("https://api.census.gov/") and "for=state:*" in seen[0] and seen[0].endswith("&key=secret123")
    assert "secret123" not in json.dumps(meta) and meta["rows"] == 156 and meta["is_primary_source"] is True
    assert series["DC:burden"] > 0
    with pytest.raises(http.FetchError, match="only 24 rows"):  # 8 areas is a partial answer
        store.fetch("acs_state", _get=lambda url: response())
    monkeypatch.delenv("CENSUS_API_KEY")
    with pytest.raises(http.FetchError, match="CENSUS_API_KEY is not set"):
        store.fetch("acs_state", _get=get)


def test_rights_ledger_has_the_staged_dataset():
    from pathlib import Path
    ids = {r["asset_id"] for r in json.loads((Path(__file__).parent.parent / "rights" / "ledger.json").read_text())}
    assert not [k for k in registry.STAGED_DATASETS if f"dataset:{k}" not in ids]


def test_notice_applies_once_it_is_registered():
    # notices() reads DATASETS; the staged entry points at the Census API, so the notice will follow it when wired
    assert all(s.url.startswith("https://api.census.gov/") for s in registry.STAGED_DATASETS["acs_state"].sources)


def series():
    s, _ = registry.parse_acs_state(response())
    return s


def test_table_drops_capped_burden_and_excluded_areas():
    t = state_angles.table(series(), exclude=("PR",))
    assert "HI" not in t  # 50.0 is the "50+" cap: cannot carry a comparison
    assert "PR" not in t and "CA" in t


def test_rent_flip_points_the_other_way_and_expressions_evaluate():
    s = series()
    found = state_angles.angles(s, limit=50)
    flips = [a for a in found if a["kind"] == "rent_flip"]
    assert flips, found
    for f in flips:
        a, b = f["states"]
        assert s[f"{a}:rent"] >= s[f"{b}:rent"] * 1.15 and s[f"{b}:burden"] - s[f"{a}:burden"] >= 2.0
        assert f["heavier"] == b
    # California costs more than Florida, yet Florida's renters give up the larger share
    assert any(f["states"] == ["CA", "FL"] for f in flips)
    loader = lambda ds: s  # noqa: E731
    f = next(f for f in flips if f["states"] == ["CA", "FL"])
    assert calc.evaluate(f["naive"]["a"], loader) == 2000 and calc.evaluate(f["result"]["b"], loader) == 36.0


def test_income_flip_richer_state_heavier_burden():
    s = series()
    for f in (a for a in state_angles.angles(s, limit=50) if a["kind"] == "income_flip"):
        a, b = f["states"]
        assert s[f"{a}:income"] >= s[f"{b}:income"] * 1.15 and s[f"{a}:burden"] - s[f"{b}:burden"] >= 2.0


def test_pairs_are_unique_ranked_and_used_pairs_skipped():
    s = series()
    found = [a for a in state_angles.angles(s, limit=50) if a["kind"] != "extreme"]
    pairs = [frozenset(a["states"]) for a in found]
    assert len(pairs) == len(set(pairs))
    assert [a["score"] for a in found] == sorted((a["score"] for a in found), reverse=True)
    again = state_angles.angles(s, limit=50, used={frozenset(("CA", "FL"))})
    assert frozenset(("CA", "FL")) not in {frozenset(a["states"]) for a in again if a["kind"] != "extreme"}


def test_extreme_and_empty_inputs():
    s = series()
    ext = [a for a in state_angles.angles(s, limit=50) if a["kind"] == "extreme"][0]
    assert ext["states"][0] == "FL" and ext["states"][1] == "DC"  # HI capped, so FL is the heaviest measurable
    assert state_angles.angles({}) == []
    assert state_angles.angles(s, limit=0) == []
    assert "PR" not in {p for a in state_angles.angles(s, limit=50) for p in a["states"]}  # left out by default
    assert "PR" in {p for a in state_angles.angles(s, limit=50, exclude=()) for p in a["states"]}


def test_limit_counts_every_angle_including_extreme():
    s = series()
    for n in range(0, 12):
        assert len(state_angles.angles(s, limit=n)) <= n


def test_used_pair_never_comes_back_as_extreme():
    s = series()
    ext = [a for a in state_angles.angles(s, limit=50) if a["kind"] == "extreme"][0]
    used = {frozenset(ext["states"])}
    again = state_angles.angles(s, limit=50, used=used)
    assert all(frozenset(a["states"]) not in used for a in again)


def test_no_extreme_when_burdens_are_equal_or_too_close():
    rows = {"06": ("California", 2000, 95000, 30.0), "48": ("Texas", 1400, 76000, 30.0)}
    s, _ = registry.parse_acs_state(response(rows))
    assert [a for a in state_angles.angles(s, limit=50) if a["kind"] == "extreme"] == []
    rows["48"] = ("Texas", 1400, 76000, 31.0)  # 1 point: under the 2-point floor
    s, _ = registry.parse_acs_state(response(rows))
    assert [a for a in state_angles.angles(s, limit=50) if a["kind"] == "extreme"] == []
