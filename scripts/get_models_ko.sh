#!/usr/bin/env bash
# Supertonic 3 (int8 ONNX, sherpa-onnx export) for the Korean prototype voice, into $PTA_MODEL_DIR/supertonic-3-int8.
# The archive's hash is checked here; every file's hash is checked again when the model loads (adapters/tts_supertonic.py).
# Also needs: pip install sherpa-onnx==2.0.4 (Apache-2.0; not in requirements.lock while this is a prototype).
set -euo pipefail
name=sherpa-onnx-supertonic-3-tts-int8-2026-05-11
sha=82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427
dir="${PTA_MODEL_DIR:-models}"
mkdir -p "$dir/supertonic-3-int8"
[ -s "$dir/supertonic-3-int8/voice.bin" ] && exit 0
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fL --retry 3 -o "$tmp/$name.tar.bz2" "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$name.tar.bz2"
echo "$sha  $tmp/$name.tar.bz2" | sha256sum -c -
tar -xjf "$tmp/$name.tar.bz2" -C "$tmp" --no-same-owner
cp "$tmp/$name"/*.onnx "$tmp/$name"/*.bin "$tmp/$name"/tts.json "$tmp/$name"/LICENSE "$dir/supertonic-3-int8/"
