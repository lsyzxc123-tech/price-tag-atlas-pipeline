"""`.env` reader and writer (CLAUDE.md 4). Values never go to logs or stdout."""
from __future__ import annotations

import os
from pathlib import Path

from . import config


def env_path() -> Path:
    return Path(os.environ.get("PTA_ENV_FILE", config.ROOT / ".env"))


def load_env(path: Path | None = None) -> None:
    """Put KEY=VALUE lines into os.environ. Real environment variables win."""
    path = path or env_path()
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


def write_env(updates: dict[str, str], path: Path | None = None) -> None:
    """Set keys in the .env file in place, keep everything else, and make it owner-readable only."""
    path = path or env_path()
    lines = path.read_text().splitlines() if path.exists() else []
    left = dict(updates)
    for i, line in enumerate(lines):
        k = line.split("=", 1)[0].strip()
        if k in left:
            lines[i] = f"{k}={left.pop(k)}"
    lines += [f"{k}={v}" for k, v in left.items()]
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)
    path.write_text("\n".join(lines) + "\n")
    os.environ.update(updates)


def get(name: str) -> str | None:
    return os.environ.get(name) or None
