"""Owner notifications through a Telegram bot (send only; the bot reads nothing).

Off unless both TELEGRAM_BOT_TOKEN and TELEGRAM_OWNER_CHAT_ID are set. The token is part of the request
URL, so every error text is masked before it leaves this module.
"""
from __future__ import annotations

import json
import sqlite3

from ..core import budget, secrets
from ..core.log import get_logger, mask
from . import http

log = get_logger("telegram")
API = "https://api.telegram.org/bot{token}/sendMessage"
MAX_CHARS = 4000  # Telegram's limit is 4096
PROVIDER = "telegram"


class SendError(RuntimeError):
    pass


def configured() -> bool:
    return bool(secrets.get("TELEGRAM_BOT_TOKEN") and secrets.get("TELEGRAM_OWNER_CHAT_ID"))


def send(text: str, con: sqlite3.Connection | None = None, *, fetch=http.get) -> bool:
    """Send one plain-text message to the owner. False when the bot is not set up; SendError when Telegram refuses."""
    if not configured():
        return False
    token, chat = secrets.get("TELEGRAM_BOT_TOKEN"), secrets.get("TELEGRAM_OWNER_CHAT_ID")
    body = json.dumps({"chat_id": chat, "text": mask(text)[:MAX_CHARS], "disable_web_page_preview": True}).encode()
    try:
        reply = json.loads(fetch(API.format(token=token), data=body))
    except Exception as e:  # noqa: BLE001
        why = ""
        try:  # Telegram explains a refusal in the reply body, e.g. "bots can't send messages to bots"
            why = str(json.loads(getattr(e, "body", "") or "{}").get("description", ""))
        except ValueError:
            pass
        text = mask(f"{e} ({why})" if why else str(e)).replace(token, "***")
        raise SendError(text.replace(str(chat), "<chat id>")) from None
    if not reply.get("ok"):
        raise SendError(mask(str(reply.get("description", "not ok"))))
    if con is not None:
        budget.record(con, PROVIDER, 0.0, units=1, note="sendMessage")
    return True


def workflow_failed_line(env: dict) -> str:
    rc = env.get("RUN_RC") or "실행 단계 전"
    return (f"정지: 워크플로 실패(종료 코드 {rc}, 실행 {env.get('RUN_ID', '?')}). 영상 제작·공개 확인이 끝까지 돌지 않았다. "
            "자동 재시도 없음, 다음 정기 실행은 그대로 돈다. 원인은 실행 기록 확인 필요")


if __name__ == "__main__":  # the daily workflow's last step, when the job failed outside an ordinary stop
    import os
    try:
        print("sent" if send(workflow_failed_line(dict(os.environ))) else "telegram is not set up")
    except SendError as e:
        print(f"send failed: {e}")
