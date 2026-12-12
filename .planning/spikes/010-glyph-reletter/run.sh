#!/bin/sh
# Full 010 run: selftest -> build all variants (CPU, ~1 min) -> VLM read-back (Ollama qwen3.5:9b, already running) -> score -> viewer
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe
O=C:/dev/tmp/comics/spikes/010-glyph-reletter
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")"
$PY reletter.py selftest || exit 1
$PY reletter.py build > $O/build.log 2>&1 && $PY reletter.py vlm > $O/vlm.log 2>&1 && $PY reletter.py score > $O/score.log 2>&1 && $PY reletter.py viewer
