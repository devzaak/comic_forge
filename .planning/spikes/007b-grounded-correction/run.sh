#!/bin/sh
# 007b: all choosers, forward and reversed option order, then score + viewer. Ollama must already serve the models.
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe
O=C:/dev/tmp/comics/spikes/007b-grounded-correction
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
$PY grounded.py selftest || exit 1
for m in qwen3.5:9b gemma4:26b qwen3.6:35b; do
  t=${m%%:*}_${m#*:}
  $PY grounded.py ask $m > $O/ask_$t.log 2>&1
  $PY grounded.py ask $m --rev > $O/ask_${t}_rev.log 2>&1
done
$PY grounded.py ask qwen3.5:9b --neutral > $O/ask_qwen3.5_9b_neutral.log 2>&1
$PY grounded.py ask qwen3.5:9b --neutral --rev > $O/ask_qwen3.5_9b_neutral_rev.log 2>&1
$PY grounded.py score > $O/score.log 2>&1 && $PY grounded.py viewer
echo 007B RUN DONE
