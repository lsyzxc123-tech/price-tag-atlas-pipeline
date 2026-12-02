"""Single outbound HTTP helper: bounded retries with exponential backoff (CLAUDE.md 5)."""
from __future__ import annotations

import re
import time
import urllib.error
import urllib.request

from ..core.log import get_logger

log = get_logger("http")
MAX_ATTEMPTS = 3


def _safe(text: str) -> str:
    return re.sub(r"([?&]key=)[^&\s]+", r"\1***", text)


class FetchError(RuntimeError):
    """`body` holds the start of the server's error reply, when it sent one."""

    body: str = ""


def get(url: str, *, data: bytes | None = None, timeout: float = 30, backoff: float = 2.0, _sleep=time.sleep) -> bytes:
    """GET, or POST a JSON body when `data` is given."""
    last: Exception | None = None
    body = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            headers = {"User-Agent": "data-pipeline/0.1"}
            if data is not None:
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            try:
                body = e.read(500).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                body = ""
            if e.code in (401, 403, 404):  # not retryable: blocked or missing
                break
        except Exception as e:  # noqa: BLE001
            last = e
            # a proxy policy denial surfaces as a tunnel error; retrying cannot help
            if "403" in str(e):
                break
        if attempt < MAX_ATTEMPTS:
            log.warning(f"fetch failed ({attempt}/{MAX_ATTEMPTS}): {_safe(url)}: {_safe(str(last))}")
            _sleep(backoff ** attempt)
    err = FetchError(_safe(f"{url}: {last}"))
    err.body = body
    raise err
