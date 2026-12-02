#!/bin/bash
# Cloud sessions start from a fresh clone with no dependencies, so the first pytest run
# fails on imports. Install once; skip when already there or on the owner's own machine.
set -euo pipefail
[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0
cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/../..}"
python3 -c "import pta, soundfile, jsonschema, pytest" 2>/dev/null \
  || pip install -q -e ".[dev]" >/dev/null 2>&1 \
  || echo "pip install -e .[dev] failed; run it by hand before pytest" >&2
# The pyright-lsp plugin (enabled in settings.json) needs this binary to report type errors.
command -v pyright-langserver >/dev/null || pip install -q pyright >/dev/null 2>&1 || true
command -v ffmpeg >/dev/null || echo "ffmpeg is missing: render tests will fail" >&2
