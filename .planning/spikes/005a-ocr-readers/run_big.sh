#!/usr/bin/env bash
# Big (CPU-offloaded) models: page l2/l4 + tiles raw/l2 only. Crops scored below tiles for every 8-9B model.
O=/c/dev/tmp/comics/spikes/005a-ocr-readers; PY=$O/venv/Scripts/python.exe; cd "$(dirname "$0")"
run() { local m=$1 n=$2; shift 2
  echo "== $n $(date +%T)"
  $PY bake.py ollama $m --name $n --modes page --vars l2,l4 "$@" >> $O/log_$n.txt 2>&1
  $PY bake.py ollama $m --name $n --modes tiles --vars raw,l2 "$@" >> $O/log_$n.txt 2>&1
  $O/ollama/ollama.exe stop $m >/dev/null 2>&1; echo "   done $(date +%T) errs=$(grep -c ERR $O/log_$n.txt)"; }
run qwen3.6:35b qwen36-35b
run gemma4:26b gemma4-26b
run qwen3.6:27b qwen36-27b
run qwen3-vl:32b qwen3vl-32b
run qwen3.5:27b qwen35-27b
run qwen3-vl:8b qwen3vl8b-think --think 1
echo ALLDONE $(date +%T)
