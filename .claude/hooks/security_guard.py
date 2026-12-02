#!/usr/bin/env python3
"""PreToolUse guard for Edit/Write in this repository (SECURITY.md).

Reads the tool call as JSON on stdin and looks only at the text about to be written.
- A secret-shaped literal is always refused (exit 2).
- A risky pattern is refused once per session and file with a reminder; the same edit sent again goes through,
  so a deliberate, reviewed use is still possible.
Any failure of the guard itself lets the edit through: it is a reminder, not the last line of defence
(tests/test_security.py checks the committed files).
"""
import hashlib
import json
import os
import re
import sys
import tempfile

SECRETS = [
    ("Anthropic API key", r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    ("Google access token", r"ya29\.[A-Za-z0-9_\-.]{20,}"),
    ("Google refresh token", r"1//[A-Za-z0-9_\-]{30,}"),
    ("Google OAuth client secret", r"GOCSPX-[A-Za-z0-9_\-]{20,}"),
    ("Telegram bot token", r"\b\d{8,10}:AA[A-Za-z0-9_\-]{30,}"),
    ("GitHub token", r"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"),
    ("private key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
WORKFLOW = [
    ("pull_request_target / workflow_run / issue_comment run with the repository's secrets on outside input; "
     "this repository does not use them", r"\b(pull_request_target|workflow_run|issue_comment)\s*:"),
    ("an action must be pinned to a full commit SHA (a tag can be moved)", r"uses:\s*[\w.\-]+/[\w.\-/]+@(?![0-9a-f]{40}\b)\S+"),
    ("${{ github.event.* }} or ${{ inputs.* }} inside a script is shell injection; pass it through env: and quote it",
     r"^\s*(?:-\s*)?run:.*\$\{\{\s*(?:github\.event|inputs|github\.head_ref)|^\s{6,}[^#\n]*\b(?:echo|pta|python|bash|sh)\b[^\n]*\$\{\{\s*(?:github\.event|inputs|github\.head_ref)"),
    ("write-all permissions; give each workflow the least it needs", r"permissions:\s*write-all"),
    ("dependencies are installed from requirements.lock with --require-hashes", r"pip install(?![^\n]*(--require-hashes|--no-deps))[^\n]*"),
]
CODE = [
    ("eval/exec on data; numbers go through pta.calc", r"(?<![\w.])(eval|exec)\("),
    ("shell=True / os.system: pass an argument list to subprocess instead", r"shell\s*=\s*True|os\.system\(|os\.popen\("),
    ("pickle / unsafe YAML load can run code from a file", r"\bpickle\.loads?\(|yaml\.load\((?![^)]*SafeLoader)|allow_pickle\s*=\s*True"),
    ("TLS verification must stay on", r"verify\s*=\s*False|_create_unverified_context|CERT_NONE"),
    ("printing or logging a credential; log names, never values",
     r"(?i)(print|log\.\w+)\([^)\n]*(refresh_token|client_secret|access_token\(\)|api_key|bot_token|session_uri)\b(?![\"'])"),
    ("outbound calls go through src/pta/adapters (CLAUDE.md 5)", r"\b(urllib\.request\.urlopen|requests\.(get|post)|httpx\.)"),
]
SENSITIVE = ("src/pta/adapters/youtube.py", "src/pta/adapters/telegram.py", "src/pta/core/secrets.py", "src/pta/core/log.py",
             "src/pta/agents/publisher.py", "scripts/state.sh", ".github/workflows/")


def main() -> int:
    call = json.load(sys.stdin)
    ti = call.get("tool_input") or {}
    path = str(ti.get("file_path") or "")
    text = "\n".join(str(ti.get(k) or "") for k in ("content", "new_string"))
    root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    rel = os.path.relpath(path, root).replace(os.sep, "/") if path else ""
    if not text.strip() or rel.startswith(".claude/hooks/"):
        return 0
    if not rel.startswith("tests/"):  # tests carry made-up tokens; tests/test_security.py keeps an explicit list of them
        for name, pat in SECRETS:
            if re.search(pat, text):
                print(f"security guard: this edit writes what looks like a real {name} into {rel}. Secrets live only in "
                      ".env or GitHub Actions secrets (CLAUDE.md 4). Remove it; if it was real, tell the owner to rotate it.",
                      file=sys.stderr)
                return 2
    found = []
    if rel.startswith(".github/workflows/"):
        found += [m for m, pat in WORKFLOW if re.search(pat, text, re.M)]
    elif rel.endswith((".py", ".sh")):
        rules = CODE if not rel.startswith("src/pta/adapters/") else CODE[:-1]
        found += [m for m, pat in rules if re.search(pat, text)]
    if any(rel.startswith(s) for s in SENSITIVE):
        found.append("this file handles credentials, publishing or CI: run /security-review on the branch before merging "
                     "(SECURITY.md 3)")
    if not found:
        return 0
    key = hashlib.sha256(f"{call.get('session_id')}|{rel}|{'|'.join(found)}".encode()).hexdigest()[:24]
    seen = os.path.join(tempfile.gettempdir(), f"pta-security-guard-{key}")
    if os.path.exists(seen):
        return 0
    open(seen, "w").close()
    print(f"security guard ({rel}), shown once per session:\n- " + "\n- ".join(found) +
          "\nIf the edit is still right, send it again unchanged.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001  a broken guard must not block work
        sys.exit(0)
