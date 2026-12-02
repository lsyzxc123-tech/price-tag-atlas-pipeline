#!/usr/bin/env python3
"""Guard for Claude's Bash calls (CLAUDE.md 3, 4, 5).

- git push to main: blocked (main takes pull requests only).
- git commit: blocked when .env or a secret-looking string is staged, or when the quick
  tests fail. The full suite, render tests included, runs in CI on the pull request.
Exit 2 blocks the call and shows stderr to Claude. Any other problem lets the call through.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2])

# Same shapes the logger masks (src/pta/core/log.py), plus Google API keys and private keys.
SECRETS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"ya29\.[A-Za-z0-9_\-\.]{20,}"),
    re.compile(r"1//[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\b\d{8,10}:[A-Za-z0-9_\-]{30,}\b"),
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]

# A commit that touches any of these runs the quick tests (everything not marked "slow",
# about 120 tests in a few seconds). Render tests are slow and run in CI on the pull request.
CODE = ("src/", "tests/", "ops.sample/", "contracts/", "rights/", "scripts/",
        ".claude/", "pyproject.toml")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def block(msg: str) -> None:
    print(msg, file=sys.stderr)
    sys.exit(2)


def needs_tests(staged: list[str]) -> bool:
    return any(path.startswith(CODE) for path in staged)


def check_commit(command: str) -> None:
    if re.search(r"\s(--all\b|-[a-zA-Z]*a[a-zA-Z]*\b)", command):  # commit -a: tracked changes too
        staged = git("diff", "HEAD", "--name-only").split()
        diff = git("diff", "HEAD", "-U0")
    else:
        staged = git("diff", "--cached", "--name-only").split()
        diff = git("diff", "--cached", "-U0")
    if any(Path(p).name == ".env" for p in staged):
        block("Blocked: .env is staged. Secrets stay out of git (CLAUDE.md 4). Unstage it.")
    path = ""
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:]
        elif (line.startswith("+") and not path.startswith("tests/")  # tests hold fake tokens for the masker
              and any(p.search(line) for p in SECRETS)):
            block(f"Blocked: a staged line in {path} looks like a token or key (CLAUDE.md 4). Remove it.")
    if not needs_tests(staged) or os.environ.get("PTA_SKIP_QUICK_TESTS") == "1":
        return
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-m", "not slow"],
                         cwd=ROOT, capture_output=True, text=True)
    if run.returncode not in (0, 5):
        block("Blocked: quick tests failed before commit.\n" + (run.stdout + run.stderr)[-3000:])


def main() -> None:
    try:
        command = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    except Exception:
        return
    if re.search(r"\bgit\s+push\b[^\n;&|]*\s(origin\s+)?(HEAD:)?(refs/heads/)?main\b", command):
        block("Blocked: no direct push to main (CLAUDE.md 3). Push the branch and open a pull request.")
    if re.search(r"\bgit\s+(-C\s+\S+\s+)?commit\b", command):
        check_commit(command)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        sys.exit(0)
