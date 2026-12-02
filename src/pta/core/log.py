"""JSON-line logging with secret masking (CLAUDE.md 4)."""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time

_SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)", re.I)
_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"ya29\.[A-Za-z0-9_\-\.]+"),
    re.compile(r"1//[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\b\d{8,10}:[A-Za-z0-9_\-]{30,}\b"),  # telegram bot token
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9_\-\.=]{12,}"),
    re.compile(r"GOCSPX-[A-Za-z0-9_\-]{10,}"),  # Google OAuth client secret
    re.compile(r"(upload_id=)[A-Za-z0-9_\-]{10,}"),  # resumable upload session: authorizes that one upload
    re.compile(r"(api\.telegram\.org/bot)[^/\s\"']{10,}"),
    re.compile(r"(?i)([?&](?:key|registrationkey|access_token|client_secret|refresh_token)=)[^&\s\"']{6,}"),
]


def mask(text: str) -> str:
    for name, val in os.environ.items():
        if _SECRET_ENV.search(name) and val and len(val) >= 6:
            text = text.replace(val, "***")
    for p in _PATTERNS:
        text = p.sub(lambda m: (m.group(1) if m.lastindex else "") + "***", text)
    return text


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k in ("job_id", "video_id", "stage"):
            if hasattr(record, k):
                row[k] = getattr(record, k)
        if record.exc_info:
            row["exc"] = self.formatException(record.exc_info)
        return mask(json.dumps(row, ensure_ascii=False))


def get_logger(name: str) -> logging.Logger:
    root = logging.getLogger("pta")
    if not root.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(_JsonFormatter())
        root.addHandler(h)
        root.setLevel(os.environ.get("PTA_LOG_LEVEL", "INFO"))
        root.propagate = False
    return root.getChild(name)
