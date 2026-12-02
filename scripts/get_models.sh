#!/usr/bin/env bash
# Kokoro 모델 2개를 models/에 받는다. 이미 있으면 건너뛴다. 해시는 렌더 때 코드가 검증한다.
set -euo pipefail
base=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
mkdir -p "${PTA_MODEL_DIR:-models}"
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -s "${PTA_MODEL_DIR:-models}/$f" ] || curl -fL --retry 3 -o "${PTA_MODEL_DIR:-models}/$f" "$base/$f"
done
