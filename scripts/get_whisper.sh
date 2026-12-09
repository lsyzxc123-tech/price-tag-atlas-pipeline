#!/usr/bin/env bash
# Whisper base.en (CTranslate2 int8) 모델을 models/whisper-base.en 에 받고 SHA-256을 검증한다. 이미 있으면 받지 않고 검증만 한다.
# 실패하면 0이 아닌 값으로 끝난다. 호출하는 쪽은 이 실패를 발음 검수 NA로만 처리하고 제작 흐름은 멈추지 않는다.
set -euo pipefail
dir="${PTA_MODEL_DIR:-models}/whisper-base.en"
rev="$(cut -d' ' -f1 scripts/whisper_model.rev)"
if [ ! -s "$dir/model.bin" ]; then
  REV="$rev" DIR="$dir" python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Systran/faster-whisper-base.en", revision=os.environ["REV"], local_dir=os.environ["DIR"],
                  allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"])
PY
fi
( cd "$dir" && sha256sum -c "$OLDPWD/scripts/whisper_model.sha256" )
