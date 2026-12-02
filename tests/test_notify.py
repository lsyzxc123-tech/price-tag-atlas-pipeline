import json

import pytest

from pta.adapters import http, telegram
from pta.agents import daily
from pta.core import log

TOKEN = "123456789:AAExampleExampleExampleExampleExample"


def _set(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_OWNER_CHAT_ID", "42")


def test_send_is_off_without_both_values(con, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_OWNER_CHAT_ID", raising=False)
    assert telegram.send("x", con, fetch=lambda *a, **k: pytest.fail("must not call")) is False
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    assert not telegram.configured()


def test_send_posts_to_the_owner_and_records_usage(con, monkeypatch):
    _set(monkeypatch)
    seen = {}

    def fetch(url, data=None):
        seen["url"], seen["body"] = url, json.loads(data)
        return b'{"ok": true}'

    assert telegram.send("hello sk-abcdefghijklmnopqrstuv", con, fetch=fetch) is True
    assert seen["url"].endswith("/sendMessage") and seen["body"]["chat_id"] == "42"
    assert "sk-abc" not in seen["body"]["text"]  # secrets never leave in a message
    assert con.execute("SELECT units, usd FROM cost_ledger WHERE provider='telegram'").fetchone()[:] == (1, 0)


def test_errors_never_carry_the_token(con, monkeypatch):
    _set(monkeypatch)

    def boom(url, data=None):
        raise RuntimeError(f"{url}: HTTP Error 401")

    with pytest.raises(telegram.SendError) as e:
        telegram.send("x", con, fetch=boom)
    assert TOKEN not in str(e.value) and "401" in str(e.value)
    def refused(url, data=None):
        err = http.FetchError("HTTP Error 403: Forbidden")
        err.body = '{"ok":false,"error_code":403,"description":"Forbidden: bots can\'t send messages to bots"}'
        raise err

    with pytest.raises(telegram.SendError, match="bots can't send messages to bots"):
        telegram.send("x", con, fetch=refused)
    with pytest.raises(telegram.SendError, match="chat not found"):
        telegram.send("x", con, fetch=lambda u, data=None: b'{"ok": false, "description": "chat not found"}')
    assert TOKEN not in log.mask(f"fetch failed: https://api.telegram.org/bot{TOKEN}/sendMessage")


OUTS = [
    {"env": "prod", "result": "OK", "video_id": "v1", "steps": [
        {"step": "publish", "status": "SCHEDULED", "publish_at": "2026-12-02T09:17:00Z", "thumbnail": "FAILED: 403"}]},
    {"env": "prod", "result": "HOLD", "reason": "review verdict FAIL", "video_id": "v2", "steps": [],
     "budget_warning": "이번 달 비용 $41.00"},
]


def test_message_says_what_happened_in_kst():
    m = daily.message(OUTS)
    assert "v1 (SCHEDULED), 공개 예정 12-02 18:17 KST" in m and "썸네일 FAILED: 403" in m
    assert "정지: v2. 사유는 실행 기록 참조" in m and m.endswith("이번 달 비용 $41.00")


def test_notify_never_raises(con):
    def bad(text, con):
        raise telegram.SendError("down")

    assert daily.notify(con, OUTS, send=bad) == "failed"
    assert daily.notify(con, OUTS, send=lambda t, c: False) == "off"
    assert daily.notify(con, OUTS, send=lambda t, c: True) == "sent"


def test_each_stop_cause_has_its_own_line():
    from pta.agents import daily
    line = lambda reason: daily.stop_line({"video_id": "s009", "reason": reason})  # noqa: E731
    assert "로그인이 만료" in line("kill switch: YouTube login expired; owner must run `pta auth youtube` again")
    assert "로그인이 만료" in line("publish: token refresh failed: HTTP 400: invalid_grant")
    assert "(3 upload failures in a row)" in line("kill switch: 3 upload failures in a row")
    assert "이번 달 예산을 다 씀" in line("planner: monthly cap: 49.80+0.90 > 50.0")
    assert "하루·영상당 예산" in line("planner: daily cap: 5.80+0.90 > 6.0")
    assert "쿼터를 다 씀" in line("publish: upload rejected: HTTP 403: quotaExceeded")


def test_dated_reminders_show_only_near_their_date(tmp_path, monkeypatch):
    import datetime as dt
    from pta.agents import daily
    from pta.core import config
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "reminders.json").write_text(json.dumps([{"date": "2027-03-02", "text": "토큰 갱신"}]))
    monkeypatch.setattr(config, "OPS", tmp_path)
    assert daily.reminder_lines(dt.date(2027, 2, 22)) == []
    assert daily.reminder_lines(dt.date(2027, 2, 23)) == ["기한 알림(2027-03-02, 7일 남음): 토큰 갱신"]
    assert "1일 지남" in daily.reminder_lines(dt.date(2027, 3, 3))[0] and daily.reminder_lines(dt.date(2027, 3, 6)) == []
    out = [{"result": "HOLD", "env": "prod", "reason": "publish limits reached", "steps": []}]
    assert "기한 알림" in daily.message(out, today=dt.date(2027, 3, 1))
    (tmp_path / "config" / "reminders.json").write_text("not json")
    assert daily.reminder_lines(dt.date(2027, 3, 1)) == []
