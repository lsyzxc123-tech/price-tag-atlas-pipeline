"""The Claude Code guard hook (.claude/hooks/pre_bash.py): what it blocks and which tests it picks."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / ".claude" / "hooks" / "pre_bash.py"

spec = importlib.util.spec_from_file_location("pre_bash", HOOK)
pre_bash = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pre_bash)


def run(command: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HOOK)], input=json.dumps({"tool_input": {"command": command}}),
                          capture_output=True, text=True)


def test_push_to_main_is_blocked_and_branch_push_is_not():
    assert run("git push origin main").returncode == 2
    assert run("git push origin HEAD:main").returncode == 2
    assert run("git push -u origin claude/some-branch").returncode == 0
    assert run("ls -la").returncode == 0


def test_bad_input_never_blocks():
    out = subprocess.run([sys.executable, str(HOOK)], input="not json", capture_output=True, text=True)
    assert out.returncode == 0


def test_quick_tests_run_for_code_and_not_for_docs():
    assert pre_bash.needs_tests(["src/pta/agents/reviewer.py"])
    assert pre_bash.needs_tests(["docs/ROADMAP.md", "ops.sample/plans/s001-cpi-100-dollars.json"])
    assert not pre_bash.needs_tests(["docs/ROADMAP.md", "README.md"])


def test_settings_point_at_real_hook_files():
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text())
    text = json.dumps(settings)
    for name in ("session-start.sh", "pre_bash.py"):
        assert name in text and (ROOT / ".claude" / "hooks" / name).exists()


def test_secret_shapes_match_tokens_but_not_placeholders():
    hit = lambda s: any(p.search(s) for p in pre_bash.SECRETS)
    assert hit("ANTHROPIC_API_KEY=sk-ant-" + "A" * 24)
    assert hit("123456789:" + "B" * 35)
    assert not hit("ANTHROPIC_API_KEY=your-key-here")
    assert not hit((ROOT / ".env.example").read_text())
