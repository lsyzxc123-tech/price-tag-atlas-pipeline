"""Reviewer v6: caption timing measured on the voice track, the editor pass, and the description refresh."""
import datetime as dt
import json

import numpy as np
import pytest

from pta.adapters import claude_api, youtube
from pta.core import config
from pta.agents import daily, editor, planner, publisher, reviewer
from test_planner import FakeClient, _ctx, plans_dir  # noqa: F401  (autouse fixture: makes the fake stream a context manager)
from test_publish import NOW, POLICY, reviewed  # noqa: F401  (fixture)

SR = 24000


def voice(spans, total=6.0):
    v = np.zeros(int(total * SR))
    for a, b in spans:
        t = np.arange(int((b - a) * SR)) / SR
        v[int(a * SR):int(a * SR) + len(t)] = 0.2 * np.sin(2 * np.pi * 180 * t)
    return v


def test_srt_is_read_back():
    cues = reviewer.parse_srt("1\n00:00:00,500 --> 00:00:01,250\nOne city takes\n\n2\n00:01:02,000 --> 00:01:03,000\n71 hours.\n")
    assert cues == [(0.5, 1.25, "One city takes"), (62.0, 63.0, "71 hours.")]


def test_caption_timing_is_measured_against_the_voice():
    v = voice([(0.5, 2.0), (2.6, 4.0)])
    good = [(0.45, 2.3, "first"), (2.6, 4.0, "second")]
    errs, note = reviewer.check_sync(good, v, SR)
    assert errs == [] and "2 captions measured" in note
    early = reviewer.check_sync([(0.0, 2.0, "first"), (2.6, 4.0, "second")], v, SR)[0]
    assert len(early) == 1 and "before its words" in early[0]  # the first short's fault: caption 0.5 s ahead of the voice
    assert "nobody speaks" in reviewer.check_sync(good + [(4.5, 5.5, "ghost")], v, SR)[0][0]
    assert "no caption" in reviewer.check_sync(good[:1], v, SR)[0][-1]
    assert reviewer.check_sync([(0.45, 2.3, "first"), (2.6, 3.9, "sec"), (3.9, 4.9, "ond.")], v, SR)[0] == []  # last word held through a pause
    assert "after its last word" in reviewer.check_sync([(0.45, 2.3, "first"), (2.6, 5.6, "second")], v, SR)[0][0]


def test_captions_must_sit_on_the_measured_word_starts():
    from pta.render import frames, subtitles
    say = "On its own, seventeen percent sounds light. It starts to look different once you stop counting."
    cap = "On its own, 17% sounds light. It starts to look different once you stop counting."
    words = [0.03, 0.17, 0.35, 0.93, 1.48, 2.00, 2.35, 3.17, 3.30, 3.62, 3.73, 3.95, 4.25, 4.45, 4.58, 4.97]
    gaps = [[0.668, 0.823], [2.573, 3.131]]
    plan = {"format": "short", "script": [{"id": "a", "say": say, "cap": cap, "scene": {"type": "rehook"}}]}
    tl = frames.timeline(plan, [5.6], [gaps], [words])
    cues = reviewer.parse_srt(subtitles.srt(plan["script"], tl["starts"], tl["durs"], tl["pauses"], tl["words"]))
    errs, note = reviewer.check_words(plan, tl, cues)
    assert errs == [] and "1 of 1 lines" in note
    # the same line timed by estimate: the subtitle file no longer agrees with the word starts
    est = reviewer.parse_srt(subtitles.srt(plan["script"], tl["starts"], tl["durs"], tl["pauses"]))
    assert any("away from the start of its first word" in e for e in reviewer.check_words(plan, tl, est)[0])
    # a caption with words the voice never says cannot be put on the words
    other = {**plan, "script": [{**plan["script"][0], "cap": cap + " Source: BLS. Data for 2024."}]}
    assert any("cannot be put on the spoken words" in e for e in reviewer.check_words(other, tl, cues)[0])
    # a render made where the voice model gives no word times
    bare = frames.timeline(plan, [5.6], [gaps])
    assert "gave no word times" in reviewer.check_words(plan, bare, est)[0][0]
    # one line too long for a single pass
    two = {"format": "short", "script": plan["script"] * 2}
    tl2 = frames.timeline(two, [5.6, 5.6], [gaps, gaps], [words, None])
    cues2 = reviewer.parse_srt(subtitles.srt(two["script"], tl2["starts"], tl2["durs"], tl2["pauses"], tl2["words"]))
    assert [e for e in reviewer.check_words(two, tl2, cues2)[0] if "no word times" in e]


def test_a_caption_may_lead_its_words_by_a_fifth_of_a_second():
    v = voice([(0.5, 2.0), (2.6, 4.0)])
    assert reviewer.check_sync([(0.32, 2.3, "first"), (2.6, 4.0, "second")], v, SR)[0] == []
    assert "before its words" in reviewer.check_sync([(0.24, 2.3, "first"), (2.6, 4.0, "second")], v, SR)[0][0]


def test_description_numbers_need_data_points(sample_plan):
    assert reviewer.check_packaging_numbers(sample_plan) == []
    bad = {**sample_plan, "description": sample_plan["description"] + " Rents rose 987% too."}
    assert any("description number 987" in e for e in reviewer.check_packaging_numbers(bad))


def test_image_blocks_are_priced_by_count_not_by_base64_length():
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "A" * 3_000_000}}
    est = claude_api.estimate("claude-opus-5-5", "s", [{"role": "user", "content": [{"type": "text", "text": "x" * 300}, img]}], 1000)
    assert est < 0.05


def run_review(vid, con, client):
    return reviewer.review(vid, con, write=False, env="test", client=client)


def by_name(r):
    return {c["name"]: c for c in r["checks"]}


@pytest.mark.slow
def test_editor_pass_reads_text_and_frames_and_gates_the_verdict(reviewed, con):
    clean = FakeClient([json.dumps({"issues": []})])
    r = run_review(reviewed, con, clean)
    c = by_name(r)
    assert r["verdict"] == "PASS", r["revision_requests"]
    assert r["reviewer_version"] == "10" and c["caption_sync"]["result"] == "PASS" and c["caption_words"]["result"] == "PASS"
    assert all(c[n]["result"] == "PASS" for n, _ in reviewer.EDITOR_CHECKS.values())
    req = clean.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["output_config"]["format"]["schema"] == editor.SCHEMA
    blocks = req["messages"][0]["content"]
    images = [b for b in blocks if b["type"] == "image"]
    assert 2 <= len(images) <= editor.MAX_FRAMES["short"] and images[0]["source"]["media_type"] == "image/jpeg"
    assert '"say"' in blocks[0]["text"] and '"data_points"' in blocks[0]["text"]
    assert con.execute("SELECT COUNT(*) FROM cost_ledger WHERE note LIKE '% review'").fetchone()[0] == 1

    found = FakeClient([json.dumps({"issues": [
        {"kind": "spelling", "where": "line 2", "quote": "recieve", "problem": "misspelled; should be receive"},
        {"kind": "unsupported_claim", "where": "line 4", "quote": "because rents rose", "problem": "no data point gives a cause"}]})])
    r = run_review(reviewed, con, found)
    c = by_name(r)
    assert r["verdict"] == "REVISE" and c["spelling"]["result"] == "FAIL" and "recieve" in c["spelling"]["evidence"]
    assert c["claims_sourced"]["result"] == "FAIL" and c["visual_qa"]["result"] == "PASS"
    legal_hit = FakeClient([json.dumps({"issues": [
        {"kind": "legal", "where": "line 3", "quote": "you should move", "problem": "tells the viewer what to do"}]})])
    r = run_review(reviewed, con, legal_hit)
    assert r["verdict"] == "REJECT" and by_name(r)["legal_risk"]["result"] == "FAIL"
    with pytest.raises(RuntimeError, match="REVISE"):
        from pta.agents import packager
        reviewer.review(reviewed, con, env="test", client=FakeClient([json.dumps({"issues": [
            {"kind": "visual", "where": "frame 1", "quote": "$2,4", "problem": "number cut off at the right edge"}]})]))
        packager.package(reviewed, con)


@pytest.mark.slow
def test_editor_pass_that_cannot_run_holds_the_video(reviewed, con):
    r = run_review(reviewed, con, FakeClient(["not json"]))
    assert r["verdict"] == "REVISE" and "did not run" in by_name(r)["spelling"]["evidence"]
    r = run_review(reviewed, con, FakeClient([json.dumps({"issues": []})], stop="refusal"))
    assert r["verdict"] != "PASS"
    dev = reviewer.review(reviewed, con, write=False, env="dev")
    assert dev["verdict"] == "PASS" and by_name(dev)["visual_qa"]["result"] == "NA"  # dev has no key: code checks only


def test_stop_message_is_one_korean_line_and_a_later_pass_is_reported_resolved(con):
    held = {"result": "HOLD", "env": "test", "video_id": "s009", "reason": "review verdict REVISE", "steps": [
        {"step": "review", "verdict": "REVISE", "issues": ["claims_sourced: line 2: 'most renters' - no data point",
                                                           "visual_qa: frame 5: 'Sources' - covered by the bar"]}]}
    msg = daily.message([held])
    assert "정지: s009. 검수에서 걸림(출처 없는 문장, 화면 깨짐·가림)" in msg and "자동 수정 없음" in msg
    assert "most renters" not in msg and len(msg.splitlines()) == 2  # the English evidence stays in the run log
    assert "자동 공개가 꺼져 있음" in daily.message([{"result": "HOLD", "env": "prod", "video_id": None, "steps": [],
                                              "reason": "auto-publish policy not approved (config/autopublish.json enabled=false)"}])
    sent = []
    daily.notify(con, [held], send=lambda t, c: sent.append(t) or True)
    ok = {"result": "OK", "env": "test", "video_id": "s009", "steps": [{"step": "publish", "status": "PRIVATE"}]}
    daily.notify(con, [ok], send=lambda t, c: sent.append(t) or True)
    assert "해결됨: s009. 앞서 걸린 문제(출처 없는 문장, 화면 깨짐·가림)" in sent[1]
    daily.notify(con, [ok], send=lambda t, c: sent.append(t) or True)
    assert "해결됨" not in sent[2]  # said once


def test_description_of_an_uploaded_video_is_rewritten_in_place(reviewed, con):
    from pta.agents import producer
    fake = youtube.FakeUploader()
    out = publisher.publish(reviewed, con, uploader=fake, now=NOW, env="dev", policy=POLICY)
    pid = out["platform_video_id"]
    fake.videos[pid]["description"] = ("old text\n\nChapters\n0:00 Intro\n0:40 Next\n1:20 End\n\nSources\n"
                                       "- U.S. Bureau of Labor Statistics: CPI-U, data through 2026-08, retrieved 2026-09-20\n\n"
                                       "Script and edit are human-reviewed.\n")
    plan = producer.latest(reviewed) / "plan.json"
    r = publisher.refresh_description(reviewed, plan, con, uploader=fake)
    new = fake.videos[pid]["description"]
    assert r["description"] == "updated" and "human-reviewed" not in new and "AI-generated narration" in new
    assert "Chapters\n0:00 Intro\n0:40 Next\n1:20 End" in new and fake.videos[pid]["title"]
    # the uploaded video's own source line stays, and the API terms notice is added under it
    assert "Sources\n- U.S. Bureau of Labor Statistics: CPI-U, data through 2026-08, retrieved 2026-09-20\nBLS.gov cannot vouch" in new
    assert new.count("- U.S. Bureau") == 1
    assert publisher.refresh_description(reviewed, plan, con, uploader=fake)["description"] == "unchanged"
    with pytest.raises(publisher.Hold):
        publisher.refresh_description("s999", plan, con, uploader=fake)


@pytest.mark.slow
def test_release_schedules_only_the_file_the_editor_passed(reviewed, con):
    from pta.agents import packager
    policy = {**POLICY, "publish_slots": {"timezone": "America/New_York", "times": ["07:00", "12:00", "18:00"]}}
    fake = youtube.FakeUploader()
    out = publisher.publish(reviewed, con, uploader=fake, now=NOW, env="test", policy=policy)
    assert out["status"] == "PRIVATE"
    with pytest.raises(publisher.Hold, match="reviewer v6|did not run"):  # the dev review never ran the editor pass
        publisher.release(reviewed, con, uploader=fake, now=NOW, env="test", policy=policy)
    assert reviewer.review(reviewed, con, env="test", client=FakeClient([json.dumps({"issues": []})]))["verdict"] == "PASS"
    morning = dt.datetime(2026, 12, 1, 13, 40, tzinfo=dt.timezone.utc)  # 08:40 in New York
    r = publisher.release(reviewed, con, uploader=fake, now=morning, env="test", policy=policy)
    assert r == {"status": "SCHEDULED", "platform_video_id": out["platform_video_id"], "publish_at": "2026-12-01T17:00:00Z",
                 "publish_slot": "12:00"}
    assert fake.videos[out["platform_video_id"]]["publish_at"] == "2026-12-01T17:00:00Z"
    assert con.execute("SELECT status, publish_slot FROM publications").fetchone()[:] == ("SCHEDULED", "12:00")
    with pytest.raises(publisher.Hold, match="not PRIVATE"):
        publisher.release(reviewed, con, uploader=fake, now=morning, env="test", policy=policy)
    assert publisher.next_slot(dt.datetime(2026, 12, 1, 16, 45, tzinfo=dt.timezone.utc), policy)[1] == "18:00"  # 11:45: noon is too close
    assert publisher.next_slot(dt.datetime(2026, 12, 2, 0, 0, tzinfo=dt.timezone.utc), policy)[1] == "07:00"   # 19:00: next morning


def test_only_superseded_private_uploads_of_ours_are_deleted(reviewed, con):
    fake = youtube.FakeUploader()
    first = publisher.publish(reviewed, con, uploader=fake, now=NOW, env="test", policy=POLICY)["platform_video_id"]
    assert publisher.retire_superseded(reviewed, con, uploader=fake) == {"deleted": [], "kept": []}  # nothing replaced it yet
    old = dict(fake.videos[first], id="old_private")
    orphan = dict(fake.videos[first], id="orphan_schedule", publish_at="2026-12-05T12:00:00Z")  # YouTube took a schedule we never recorded
    sched = dict(fake.videos[first], id="old_scheduled", publish_at="2026-12-05T12:00:00Z")     # a schedule on our record
    fake.videos.update(old_private=old, orphan_schedule=orphan, old_scheduled=sched)
    for k, pid, status in (("k1", "old_private", "PRIVATE"), ("k2", "orphan_schedule", "PRIVATE"), ("k3", "already_gone", "PRIVATE"),
                           ("k4", "old_scheduled", "SCHEDULED")):
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, platform_video_id, created_at) "
                    "VALUES(?,?,?,?,?,?,?)", (k, reviewed, "youtube", status, "short", pid, "2026-11-30 00:00:00"))
    r = publisher.retire_superseded(reviewed, con, uploader=fake)
    assert sorted(r["deleted"]) == ["old_private", "orphan_schedule"] and r["kept"] == ["old_scheduled"]
    assert r["orphan_schedule"] == ["orphan_schedule"]
    assert first in fake.videos and "old_private" not in fake.videos and "orphan_schedule" not in fake.videos
    assert "old_scheduled" in fake.videos  # a schedule on our record is never deleted
    st = dict(con.execute("SELECT platform_video_id, status FROM publications").fetchall())
    assert st == {first: "PRIVATE", "old_private": "REMOVED", "orphan_schedule": "REMOVED", "old_scheduled": "SCHEDULED",
                  "already_gone": "REMOVED"}
    # the owner pulls that schedule back in Studio (private, no publish time): now it is a replaced private upload
    fake.videos["old_scheduled"]["publish_at"] = None
    assert publisher.retire_superseded(reviewed, con, uploader=fake)["deleted"] == ["old_scheduled"]
    assert "old_scheduled" not in fake.videos
    assert con.execute("SELECT status FROM publications WHERE platform_video_id='old_scheduled'").fetchone()[0] == "REMOVED"


def test_release_holds_while_an_earlier_upload_of_the_video_is_live(reviewed, con):
    fake = youtube.FakeUploader()
    first = publisher.publish(reviewed, con, uploader=fake, now=NOW, env="test", policy=POLICY)["platform_video_id"]
    fake.videos["old_live"] = dict(fake.videos[first], id="old_live", publish_at="2026-12-05T12:00:00Z")
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, platform_video_id, created_at) "
                "VALUES('k9',?,'youtube','SCHEDULED','short','old_live','2026-11-30 00:00:00')", (reviewed,))
    assert reviewer.review(reviewed, con, env="test", client=FakeClient([json.dumps({"issues": []})]))["verdict"] == "PASS"
    with pytest.raises(publisher.Hold, match="publish the same video twice"):
        publisher.release(reviewed, con, uploader=fake, now=NOW, env="test", policy=POLICY)
    assert fake.videos[first]["publish_at"] is None


def test_corrected_plans_follow_the_schema_and_say_what_the_caption_shows():
    import jsonschema
    from pathlib import Path
    from pta import plan as planmod
    schema = json.loads(planmod.SCHEMA_PATH.read_text())
    for p in sorted((config.OPS / "plans" / "corrections").glob("*.json")):
        plan = json.loads(p.read_text())
        jsonschema.validate(plan, schema)
        assert not any(reviewer.check_language(plan).values()), p.name
        assert reviewer.check_packaging_numbers(plan) == [], p.name


@pytest.mark.slow
def test_editor_reads_the_plan_before_rendering_and_sends_it_back(con, cpi, sample_plan, plans_dir):
    from test_planner import META, new_plan
    good = json.dumps(new_plan(sample_plan))
    issue = {"kind": "unsupported_claim", "where": "line 2", "quote": "most renters", "problem": "no data point covers renters"}
    c = FakeClient([good, json.dumps({"issues": [issue]}), good, json.dumps({"issues": []})])
    plan = planner.generate(con, client=c, data={"cpi_u": (cpi, META)}, env="test", save=False)
    assert plan["script"] and len(c.requests) == 4
    assert "most renters" in str(c.requests[2]["messages"][-1]["content"])          # the finding went back to the writer
    assert not any(b.get("type") == "image" for b in c.requests[1]["messages"][0]["content"])  # text only
    # dev does not pay for the pass; an editor that cannot run does not reject the plan (the reviewer still gates the render)
    c = FakeClient([good])
    assert planner.generate(con, client=c, data={"cpi_u": (cpi, META)}, env="dev", save=False)["script"] and len(c.requests) == 1
    c = FakeClient([good, "not json"])
    assert planner.generate(con, client=c, data={"cpi_u": (cpi, META)}, env="test", save=False)["script"]


def test_chapters_are_checked_on_the_description_youtube_holds(con):
    from pta.agents import packager
    good = "Hook line.\n\nChapters\n0:00 The question\n0:48 Pay\n2:05 Rent\n1:02:10 Method\n\nSources\n- BLS: OEWS, data through May 2025"
    assert packager.chapter_problems(good) == ([], 4)
    assert packager.chapter_problems("Hook only.")[0] == ["no timestamps in the stored description"]
    bad, n = packager.chapter_problems("0:05 A\n0:09 B")
    assert n == 2 and any("0:00" in b for b in bad) and any("3 needed" in b for b in bad) and any("shorter" in b for b in bad)
    assert any("ascending" in b for b in packager.chapter_problems("0:00 A\n2:00 B\n1:00 C")[0])

    class Up:
        def __init__(self, desc): self.desc = desc
        def get_snippet(self, vid): return None if self.desc is None else {"description": self.desc}

    g = {"format": "long", "meta": {"description": good}}
    assert publisher._chapters(Up(good), "x", g, "l001") == {"chapters": "OK (4)"}
    assert publisher._chapters(Up(good.replace("0:48 Pay\n", "")), "x", g, "l001")["chapters"].startswith("FAILED: 3 timestamps on YouTube")
    assert publisher._chapters(Up(None), "x", g, "l001")["chapters"] == "FAILED: video not found"
    assert publisher._chapters(Up("x"), "x", {"format": "short", "meta": {"description": "Hook."}}, "s001") == {}  # shorts have none
    assert publisher._chapters(Up("x"), "x", {"format": "long", "meta": {"description": "Hook."}}, "l001")["chapters"].startswith("FAILED")
    with pytest.raises(publisher.Hold, match="no live upload"):
        publisher.check_chapters("l001", con, uploader=Up(good))
    con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, platform_video_id, created_at) "
                "VALUES('kc','l001','youtube','SCHEDULED','long','yt1','2026-12-02 00:00:00')")
    r = publisher.check_chapters("l001", con, uploader=Up(good))
    assert r["chapters"] == "OK" and r["count"] == 4 and r["timestamps"][0] == "0:00 The question"
    msg = daily.message([{"result": "OK", "env": "test", "video_id": "l001", "steps": [
        {"step": "publish", "status": "PRIVATE", "chapters": "FAILED: first timestamp is not 0:00"}]}])
    assert "챕터 확인 실패: l001" in msg and "timestamp" not in msg


@pytest.mark.slow
def test_a_failed_review_gets_one_rewrite_under_the_same_video_id(con, cpi, sample_plan, plans_dir):
    from test_planner import META, new_plan
    plan = new_plan(sample_plan)
    path = planner.generate(con, client=FakeClient([json.dumps(plan)]), data={"cpi_u": (cpi, META)}, env="dev")
    saved = json.loads(path.read_text())
    fixed = json.loads(json.dumps(saved))
    fixed["titles"][0] = "A title the writer must not change"
    c = FakeClient([json.dumps(fixed)])
    out = planner.revise(con, path, ["claims_sourced: line 2: 'most renters' - no data point"], client=c, data={"cpi_u": (cpi, META)}, env="dev")
    again = json.loads(out.read_text())
    assert out == path and again["video_id"] == saved["video_id"] and again["titles"][0] == saved["titles"][0]
    assert "most renters" in c.requests[0]["messages"][0]["content"]
    with pytest.raises(planner.PlanRejected):
        planner.revise(con, path, ["x: y"], client=FakeClient(["not json", "not json"]), data={"cpi_u": (cpi, META)}, env="dev")
    held = {"result": "HOLD", "env": "test", "video_id": "l009", "reason": "review verdict REVISE", "steps": [
        {"step": "review", "verdict": "REVISE", "issues": ["claims_sourced: a"]}, {"step": "revise", "findings": 1},
        {"step": "review", "verdict": "REVISE", "issues": ["visual_qa: b"]}]}
    assert "검수에서 걸림(화면 깨짐·가림). 자동 수정 1회 후에도 걸림" in daily.message([held])
    ok = {"result": "OK", "env": "test", "video_id": "l009", "steps": [{"step": "revise", "findings": 1}, {"step": "publish", "status": "PRIVATE"}]}
    assert "자동 수정: l009" in daily.message([ok])


def test_a_passed_publish_time_is_confirmed_on_youtube_and_told_in_one_line(con):
    from pta.agents import analyst
    fake = youtube.FakeUploader()
    fake.videos.update(pub1={"privacy": "public", "publish_at": None, "channel_id": fake.channel_id, "title": "t"},
                       late1={"privacy": "private", "publish_at": "2026-12-02T12:00:00Z", "channel_id": fake.channel_id, "title": "t"})
    for k, vid, pid in (("k1", "s003", "pub1"), ("k2", "l005", "late1")):
        con.execute("INSERT INTO publications(upload_key, video_id, platform, status, format, platform_video_id, publish_at, created_at) "
                    "VALUES(?,?,?,?,?,?,?,?)", (k, vid, "youtube", "SCHEDULED", "short", pid, "2026-12-02T12:00:00Z", "2026-12-02 00:00:00"))
    sent = []
    early = dt.datetime(2026, 12, 2, 12, 5, tzinfo=dt.timezone.utc)
    out = daily.confirm_public(con, uploader=fake, env="test", now=early, send=lambda t, c: sent.append(t) or True)
    assert out["public"] == [["s003", "pub1"]] and "late" not in out  # five minutes after the slot is not late yet
    assert "공개 확인: s003" in sent[0] and "https://youtu.be/pub1" in sent[0]
    out = daily.confirm_public(con, uploader=fake, env="test", now=early + dt.timedelta(minutes=30), send=lambda t, c: sent.append(t) or True)
    assert out["late"] == [["l005", "late1", "private"]] and "공개 지연: l005" in sent[1]
    assert dict(con.execute("SELECT video_id, status FROM publications").fetchall()) == {"s003": "PUBLIC", "l005": "SCHEDULED"}
    quiet = daily.confirm_public(con, uploader=youtube.FakeUploader(), env="test", now=dt.datetime(2026, 12, 2, 11, 0, tzinfo=dt.timezone.utc),
                                 send=lambda t, c: sent.append(t) or True)
    assert "telegram" not in quiet and len(sent) == 2
