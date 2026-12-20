"""exp001 style is balanced inside each (topic, title) cell so eight baseline shorts fill eight cells once."""
from pta.agents import analyst

HISTORY = [("s018", "B", "T"), ("s019", "A", "N"), ("s020", "B", "N")]  # what the baseline had when the balance was added


def _add(con, vid, style, title, n=[0]):
    n[0] += 1
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, variant, title_variant, created_at) "
                "VALUES(?,?,'fake','PUBLIC','short',?,?,?)", (f"k{vid}{n[0]}", vid, style, title, f"2026-12-{10 + n[0]:02d} 00:00:00"))


def _next(con, vid, title):
    return analyst.next_variant(con, "short", vid, title)


def test_eight_baseline_shorts_fill_every_cell_once(con):
    analyst.register_experiments(con)
    for h in HISTORY:
        _add(con, *h)
    titles = {"s021": "T", "s022": "T", "s023": "N", "s024": "N", "s025": "T"}  # N,N,T,T over uploads: s017 N s018 T ...
    got = {}
    for vid, t in titles.items():
        got[vid] = _next(con, vid, t)
        _add(con, vid, got[vid], t)
    assert got == {"s021": "A", "s022": "A", "s023": "B", "s024": "A", "s025": "B"}
    cells = {(int(v[1:]) % 2, t, st) for v, st, t in HISTORY + [(v, got[v], titles[v]) for v in got]}
    assert len(cells) == 8


def test_a_skipped_number_is_read_from_the_number_not_the_count(con):
    analyst.register_experiments(con)
    for h in HISTORY:
        _add(con, *h)
    assert _next(con, "s022", "T") == "A"  # cell (even, T) holds s018=B; s021 never existed
    assert _next(con, "s024", "N") == "A"  # cell (even, N) holds s020=B


def test_old_shorts_before_the_baseline_do_not_count(con):
    analyst.register_experiments(con)
    _add(con, "s010", "B", "T")
    _add(con, "s012", "B", "T")
    assert _next(con, "s022", "T") == "A"  # empty cell, last upload was B


def test_without_a_number_it_still_alternates_and_a_result_ends_it(con):
    analyst.register_experiments(con)
    assert analyst.next_variant(con, "short") == "A"
    _add(con, "s001", "A", "N")
    assert analyst.next_variant(con, "short") == "B"
    con.execute("UPDATE experiments SET result='keep A' WHERE id='exp001-short-style'")
    assert _next(con, "s022", "T") == "A" and analyst.next_variant(con, "long", "l001", "N") == "A"
