"""Thumbnails, the packaging step that runs before the script, and the weekly niche benchmark."""
import copy
import datetime as dt
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from pta import plan as planmod
from pta import rights
from pta.adapters import youtube
from pta.adapters.tts_kokoro import FakeTTS
from pta.agents import analyst, benchmark, packager, planner, producer, publisher, reviewer
from pta.core import config, db
from pta.render import thumbnail
from test_planner import META, FakeClient, _ctx, new_plan, plans_dir  # noqa: F401  (fixtures)
from test_publish import CREDS, NOW, POLICY, FakeServer, yt

ROOT = Path(__file__).resolve().parents[1]
THUMB = {"number": "@lost|0", "prefix": "-$", "label": "What a $100 bill lost since 2020", "kicker": "Jan 2020 to Sep 2026"}
PACK = {"title": "Your $100 bill quietly lost $23", "promise": "How much buying power $100 lost since January 2020.", "key": "lost"}


def with_packaging(sample_plan):
    p = copy.deepcopy(sample_plan)
    p["thumbnail"], p["packaging"] = dict(THUMB), dict(PACK)
    return p


# ---------- thumbnail
def test_thumbnail_is_deterministic_sized_and_two_layouts(sample_plan, tmp_path):
    p = with_packaging(sample_plan)
    assert thumbnail.number_text(p) == "-$23"
    a = thumbnail.build(p, tmp_path)
    (tmp_path / "again").mkdir()
    assert thumbnail.build(p, tmp_path / "again") == a
    assert a["A"]["sha256"] != a["B"]["sha256"]
    for v in "ab":
        f = tmp_path / f"thumb_{v}.jpg"
        assert Image.open(f).size == (1280, 720) and f.stat().st_size < thumbnail.MAX_BYTES


def test_thumbnail_number_follows_the_data_point_and_long_text_shrinks(sample_plan):
    p = with_packaging(sample_plan)
    p["data_points"]["big"] = {"literal": 50000, "why": "round example"}
    p["thumbnail"] = {"number": "@big|0", "prefix": "$", "suffix": "/yr", "label": "x" * 40}
    assert thumbnail.number_text(p) == "$50,000/yr"
    assert thumbnail.render(p, "A").size == thumbnail.render(p, "B").size == (1280, 720)
    with pytest.raises(ValueError):
        thumbnail.render(p, "C")


def test_schema_rejects_a_literal_thumbnail_number(sample_plan, tmp_path):
    import jsonschema
    p = with_packaging(sample_plan)
    p["thumbnail"]["number"] = "23"
    f = tmp_path / "p.json"
    f.write_text(json.dumps(p))
    with pytest.raises(jsonschema.ValidationError):
        planmod.load_raw(f)


def test_title_and_thumbnail_numbers_must_be_data_points(sample_plan):
    p = with_packaging(sample_plan)
    assert reviewer.check_packaging_numbers(p) == []
    p["thumbnail"]["label"] = "What $100 lost in 6 years"
    p["titles"][1] = "Prices rose 31% and nobody noticed"  # 30.6 rounds to 31: allowed
    p["thumbnail"]["number"] = "@nope|0"
    errs = reviewer.check_packaging_numbers(p)
    assert any("label number 6" in e for e in errs) and any("unknown data point 'nope'" in e for e in errs)
    assert not any("31" in e for e in errs)
    p["titles"][0] = "Your $100 bill lost $40"
    assert any("title number 40" in e for e in reviewer.check_packaging_numbers(p))


def test_promise_must_be_kept_in_the_opening(sample_plan):
    p = with_packaging(sample_plan)
    assert reviewer.check_promise(p) == [] and reviewer.check_promise(sample_plan) == []
    late = copy.deepcopy(p)
    late["script"][1]["facts"] = ["bill"]  # the number is still on screen later, but no longer in the first two lines
    assert any("not stated in the first 2 lines" in e for e in reviewer.check_promise(late))
    other = copy.deepcopy(p)
    other["titles"][0] = "Something else entirely"
    assert any("not the title chosen" in e for e in reviewer.check_promise(other))
    other = copy.deepcopy(p)
    other["thumbnail"]["number"] = "@rise|0"
    assert any("thumbnail number is not the promised" in e for e in reviewer.check_promise(other))


# ---------- packaging step before the script
def candidates(pick=1):
    c = lambda title, expr, name="lost": {"title": title, "promise": "p", "key": {"name": name, "expr": expr, "decimals": 0},  # noqa: E731
                                           "thumbnail": {"prefix": "-$", "suffix": "", "label": "Lost from $100 since 2020", "kicker": "2020 to 2026"}}
    lost = "100 - 100 / (s('cpi_u','2026-09') / s('cpi_u','2020-01'))"
    return json.dumps({"candidates": [c("Broken expression", "s('nope','2020-01')"), c("Your $100 bill quietly lost $23", lost),
                                      c("Your $100 bill lost $40", lost), c("You won't believe what $100 buys", lost)],
                       "pick": pick, "why": "w"})


def test_packaging_computes_the_key_number_and_drops_dishonest_candidates(con, cpi):
    c = FakeClient([candidates()])
    pk = planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, c)
    assert pk["title"] == "Your $100 bill quietly lost $23" and pk["value"] == pytest.approx(23.43711, abs=1e-4)
    assert pk["rejected_titles"] == []  # bad expression, wrong number and banned wording were all dropped
    assert c.requests[0]["max_tokens"] == planner.PACKAGING_TOKENS and c.requests[0]["output_config"] == {"effort": "low"}
    assert planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, FakeClient([candidates(pick=0)]))["index"] == 1
    assert planner.decide_packaging(con, "short", "s009", None, {"cpi_u": (cpi, META)}, FakeClient(["no json"])) is None


@pytest.mark.slow
def test_generate_runs_packaging_first_and_binds_the_plan_to_it(con, cpi, sample_plan, plans_dir, monkeypatch):
    monkeypatch.setattr(planner, "PACKAGING", True)
    drifted = new_plan(sample_plan)
    drifted["titles"][0] = "A title the model made up later"
    drifted["packaging"] = {"title": "x", "promise": "x", "key": "bill"}
    c = FakeClient([candidates(), json.dumps(drifted)])
    plan = json.loads(planner.generate(con, client=c, data={"cpi_u": (cpi, META)}).read_text())
    assert plan["titles"][0] == "Your $100 bill quietly lost $23" and plan["packaging"]["key"] == "lost"
    assert "thumbnail" not in plan  # shorts get no custom thumbnail
    assert "Packaging was decided before this script" in c.requests[1]["messages"][0]["content"]
    cost = con.execute("SELECT COUNT(*), SUM(usd) FROM cost_ledger WHERE provider='anthropic'").fetchone()
    assert cost[0] == 2 and cost[1] < 0.25


@pytest.mark.slow
def test_plan_that_breaks_the_promise_is_sent_back(con, cpi, sample_plan, plans_dir, monkeypatch):
    monkeypatch.setattr(planner, "PACKAGING", True)
    bad = new_plan(sample_plan)
    bad["script"][1]["facts"] = ["bill"]
    c = FakeClient([candidates(), json.dumps(bad), json.dumps(new_plan(sample_plan))])
    planner.generate(con, client=c, data={"cpi_u": (cpi, META)})
    assert "not stated in the first 2 lines" in str(c.requests[2]["messages"][-1]["content"])


def test_long_form_gets_its_thumbnail_from_the_packaging():
    plan = {"format": "long", "titles": ["a", "b"], "data_points": {}}
    planner.apply_packaging(plan, {"title": "T", "promise": "P", "name": "k", "expr": "1+1", "decimals": 1, "rejected_titles": [],
                                   "thumbnail": {"prefix": "$", "suffix": "", "label": "L", "kicker": ""}})
    assert plan["thumbnail"] == {"number": "@k|1", "prefix": "$", "label": "L"} and plan["data_points"]["k"]["expr"] == "1+1"
    assert plan["titles"][0] == "T" and plan["packaging"]["key"] == "k"


# ---------- upload with a thumbnail
@pytest.fixture(scope="module")
def rendered_with_thumb(tmp_path_factory):
    base = tmp_path_factory.mktemp("thumb")
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "DATA_DIR", base / "data")
    mp.setattr(config, "ARTIFACT_DIR", base / "artifacts")
    mp.setattr(config, "DB_PATH", base / "data" / "app.sqlite")
    (base / "data" / "datasets").mkdir(parents=True)
    shutil.copy(ROOT / "tests" / "fixtures" / "cpi_u.json", base / "data" / "datasets" / "cpi_u.json")
    f = base / "plan.json"
    f.write_text(json.dumps(with_packaging(json.loads((ROOT / "ops.sample" / "plans" / "s001-cpi-100-dollars.json").read_text()))))
    c = db.connect()
    rights.sync(c)
    producer.produce(f, c, tts=FakeTTS(), workers=4)
    r = reviewer.review("s001-cpi-100-dollars", c)
    c.close()
    mp.undo()
    assert r["verdict"] == "PASS", r["revision_requests"]
    assert {x["name"]: x["result"] for x in r["checks"]}["promise_kept"] == "PASS"
    return base / "artifacts"


@pytest.fixture()
def reviewed(env, con, rendered_with_thumb):
    shutil.copytree(rendered_with_thumb, env / "artifacts")
    return "s001-cpi-100-dollars"


def pub(vid, con, server, **kw):
    return publisher.publish(vid, con, uploader=yt(server), now=kw.pop("now", NOW), env="prod", policy=POLICY, **kw)


@pytest.mark.slow
def test_thumbnail_is_packaged_uploaded_and_variants_alternate(reviewed, con):
    analyst.register_experiments(con)
    s = FakeServer()
    r = pub(reviewed, con, s)
    assert r["status"] == "SCHEDULED" and r["thumbnail"] == "A"
    q, mime, body = s.thumbs[0]
    assert q["videoId"] == ["vid123"] and mime == "image/jpeg" and body[:2] == b"\xff\xd8"
    pkg = config.ARTIFACT_DIR / reviewed / "package" / "v1"
    assert body == (pkg / "thumb_a.jpg").read_bytes()
    assert json.loads((pkg / "metadata.json").read_text())["thumbnails"]["B"]["file"] == "thumb_b.jpg"
    assert con.execute("SELECT thumb_variant FROM publications").fetchone()[0] == "A"
    assert con.execute("SELECT SUM(units) FROM cost_ledger WHERE note LIKE 'thumbnails.set%'").fetchone()[0] == 50
    assert analyst.next_thumb_variant(con) == "B"
    con.execute("UPDATE experiments SET result='keep A' WHERE id='exp002-long-thumbnail'")
    assert analyst.next_thumb_variant(con) == "A"


def test_thumbnail_failure_keeps_the_upload_and_is_retried_once_later(reviewed, con):
    s = FakeServer()
    s.thumb_status = 403  # e.g. the channel is not yet allowed custom thumbnails
    r = pub(reviewed, con, s)
    assert r["status"] == "SCHEDULED" and r["thumbnail"].startswith("FAILED") and "forbidden" in r["thumbnail"]
    assert publisher.paused(con) is None and con.execute("SELECT thumb_variant FROM publications").fetchone()[0] is None
    s.thumb_status = 200
    again = pub(reviewed, con, s, now=NOW + dt.timedelta(days=2))
    assert again["duplicate"] and again["thumbnail"] == "A" and s.inserts == 1


def test_plan_edited_after_review_cannot_be_packaged(reviewed, con):
    out = producer.latest(reviewed)
    p = json.loads((out / "plan.json").read_text())
    p["thumbnail"]["label"] = "Something the reviewer never saw"
    (out / "plan.json").write_text(json.dumps(p))
    with pytest.raises(RuntimeError, match="plan changed after review"):
        packager.package(reviewed, con)


def test_dev_fake_uploader_takes_a_thumbnail(reviewed, con):
    r = publisher.publish(reviewed, con, now=NOW, env="dev", policy=POLICY)
    assert r["thumbnail"] == "A"


# ---------- weekly benchmark
# ---------- description chapters
def test_long_form_description_gets_chapters_and_short_does_not(sample_plan):
    p = copy.deepcopy(sample_plan)
    for line in p["script"]:
        line.pop("chapter", None)
    n = len(p["script"])
    starts = [i * 20.0 + 0.4 for i in range(n)]
    assert packager.chapter_lines(p, starts, n * 20.0) == []  # no chapter titles: a short
    p["script"][0]["chapter"], p["script"][2]["chapter"], p["script"][4]["chapter"] = "One bill", "The 1970s", "The total"
    lines = packager.chapter_lines(p, starts, n * 20.0)
    assert lines == ["0:00 One bill", "0:40 The 1970s", "1:20 The total"]
    desc = packager.build_description(p, {"datasets": {}}, {}, lines)
    assert "Chapters\n0:00 One bill\n0:40 The 1970s" in desc and desc.index("Chapters") < desc.index("Sources")
    assert "Chapters" not in packager.build_description(p, {"datasets": {}}, {}, [])


def test_chapters_are_left_out_when_youtube_would_ignore_them(sample_plan):
    p = copy.deepcopy(sample_plan)
    for line in p["script"]:
        line.pop("chapter", None)
    n = len(p["script"])
    starts = [i * 20.0 for i in range(n)]
    p["script"][0]["chapter"], p["script"][2]["chapter"] = "A", "B"
    assert packager.chapter_lines(p, starts, n * 20.0) == []  # fewer than three
    p["script"][3]["chapter"] = "C"
    assert packager.chapter_lines(p, [i * 5.0 for i in range(n)], n * 5.0) == []  # a chapter under 10 seconds
    del p["script"][0]["chapter"]
    p["script"][1]["chapter"] = "A"  # first chapter does not start the video: an intro entry holds 0:00
    assert packager.chapter_lines(p, starts, n * 20.0)[:2] == ["0:00 Intro", "0:20 A"]
    assert packager.chapter_lines(p, [i * 700.0 for i in range(n)], n * 700.0)[1] == "0:11:40 A"


CFG = {"queries": ["cost of living explained", "rent vs income by city"], "per_query": 10, "lookback_days": 90,
       "interval_days": 7, "keep_days": 30, "max_queries": 8}


def item(vid, title, views, dur="PT8M5S", channel="Some Channel", cid="UC_x"):
    return {"id": vid, "snippet": {"title": title, "channelTitle": channel, "channelId": cid, "publishedAt": "2026-11-01T00:00:00Z"},
            "statistics": {"viewCount": str(views)}, "contentDetails": {"duration": dur}}


def server():
    s = FakeServer()
    s.search_ids = ["a1", "a2", "own"]
    s.stats_items = [item("a1", "Why $100 buys less every single year", 900000),
                     item("a2", "Can a teacher afford rent in Austin?", 120000, "PT45S"),
                     item("own", "Our own upload", 5, cid="UC_main")]
    return s


def test_iso_duration():
    assert [youtube.iso_duration(x) for x in ("PT8M5S", "PT45S", "PT1H2M3S", "P1DT1S", "", "junk")] == [485, 45, 3723, 86401, 0, 0]


def test_benchmark_collects_patterns_weekly_within_quota(con):
    s = server()
    summary = json.dumps({"title_patterns": ["a round dollar amount set against time", "Why $100 buys less every single year",
                                              "the style Some Channel uses"],
                          "opening_promises": ["a job tested against one city's rent"], "length_notes": [], "gaps": ["by state"]})
    r = benchmark.run(con, yt(s), NOW, client=FakeClient([summary]), cfg=CFG)
    assert r == {"queries": 2, "videos": 2, "quota_units": 202, "summarized": True}  # 2 searches, videos.list, channels.list
    assert s.searches[0]["order"] == "viewCount" and s.searches[0]["type"] == "video" and s.searches[0]["publishedAfter"] == "2026-09-02T03:00:00Z"
    assert {x["video_id"] for x in con.execute("SELECT video_id FROM benchmarks")} == {"a1", "a2"}  # our own channel is left out
    assert con.execute("SELECT SUM(units) FROM cost_ledger WHERE note LIKE '%benchmark%'").fetchone()[0] == 202
    ctx = benchmark.planner_context(con, NOW)
    assert "a round dollar amount set against time" in ctx and "by state" in ctx and "pct_titles_with_a_number=50" in ctx
    assert "buys less every single year" not in ctx and "Some Channel" not in ctx  # quoted title and channel name were dropped
    assert benchmark.run(con, yt(s), NOW + dt.timedelta(days=3), cfg=CFG) == {"skipped": "not due yet"}
    assert len(s.searches) == 2
    assert benchmark.planner_context(con, NOW + dt.timedelta(days=40)) is None  # an old benchmark is not used


def test_benchmark_without_api_key_keeps_counts_and_purges_old_rows(con, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    con.execute("INSERT INTO benchmarks(video_id, query, title, collected_at) VALUES('old','q','An old title','2026-10-01 00:00:00')")
    r = benchmark.run(con, yt(server()), NOW, cfg=CFG)
    assert r["summarized"] is False and "Counts:" in benchmark.planner_context(con, NOW)
    assert con.execute("SELECT COUNT(*) FROM benchmarks WHERE video_id='old'").fetchone()[0] == 0
    assert benchmark.run(con, youtube.FakeUploader(), NOW, cfg=CFG, force=True) == {"skipped": "no YouTube API in this environment"}


def test_title_close_to_a_collected_title_is_rejected(con, cpi, sample_plan):
    con.execute("INSERT INTO benchmarks(video_id, query, title) VALUES('a1','q','What $100 from 2020 actually buys now!')")
    assert benchmark.too_close("what $100 from 2020 actually buys now", con) and not benchmark.too_close("Rent in Austin on a teacher's pay", con)
    found, _ = planner.problems(new_plan(sample_plan), con, {"cpi_u": (cpi, META)})
    assert any("too close to another channel's title" in f for f in found)


def test_search_failure_does_not_raise(con):
    def broken(method, url, headers, body, timeout):
        if url == youtube.TOKEN_URL:
            return 200, {}, b'{"access_token": "ya29.fake-access", "expires_in": 3600}'
        return 403, {}, b'{"error": {"errors": [{"reason": "quotaExceeded"}]}}'
    r = benchmark.run(con, youtube.YouTube(CREDS, broken, _sleep=lambda s: None), NOW, cfg=CFG)
    assert r["videos"] == 0 and "quotaExceeded" in r["errors"][0] and benchmark.planner_context(con, NOW) is None


# ---------- a topic that names its datasets fixes the title's data (cost: a title on other data cannot be kept by the script)
def test_topic_datasets_and_expression_datasets():
    t = "Furnishings against all prices. Build it on these datasets: cpi_furnishings, cpi_u."
    assert planner.topic_datasets(t) == {"cpi_furnishings", "cpi_u"}
    assert planner.topic_datasets("Choose a different question.") is None and planner.topic_datasets(None) is None
    assert planner.expr_datasets("(s('oews_metro_median','29@1')-12*s(\"acs_metro_rent\",'1:br1'))/s('cpi_u','2026-09')") == \
        {"oews_metro_median", "acs_metro_rent", "cpi_u"}


def test_packaging_drops_a_title_built_on_data_outside_the_topic(con, cpi, caplog):
    topic = "Prices since 2020. Build it on these datasets: cpi_u."
    off = "100 - 100 / (s('cpi_u','2026-09') / s('cpi_u','2020-01')) + 0 * s('cpi_apparel','2026-09')"
    c = json.loads(candidates())
    c["candidates"][1]["key"]["expr"] = off  # 'Your $100 bill quietly lost $23', now also reading another dataset
    cl = FakeClient([json.dumps(c)])
    meta = {"cpi_u": (cpi, META), "cpi_apparel": (cpi, META)}
    pk = planner.decide_packaging(con, "short", "s009", topic, meta, cl)
    assert pk is None  # the one honest title read another dataset, the rest were dishonest: no packaging, and no script is bound to it
    assert "key number uses cpi_apparel, outside the topic's datasets" in caplog.text
    assert "only from these datasets: cpi_u" in cl.requests[0]["messages"][0]["content"]
    free = planner.decide_packaging(con, "short", "s009", None, meta, FakeClient([json.dumps(c)]))
    assert free["title"] == "Your $100 bill quietly lost $23"  # no topic datasets: nothing changes
