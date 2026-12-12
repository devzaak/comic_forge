#!/bin/sh
# Full 009 run: lines/bank round 0 (font templates) -> round 1 (bank_0 templates) -> verify with bank_1 -> score -> viewer.
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe
O=C:/dev/tmp/comics/spikes/009-synth-verify
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")"
$PY synth.py selftest || exit 1
$PY synth.py lines 0 > $O/lines_0.log 2>&1 && $PY synth.py bank 0 > $O/bank_0.log 2>&1 &&
$PY synth.py lines 1 > $O/lines_1.log 2>&1 && $PY synth.py bank 1 > $O/bank_1.log 2>&1 &&
$PY synth.py verify 1 > $O/verify_run.log 2>&1 && $PY synth.py score > $O/score.log 2>&1 && $PY synth.py viewer
