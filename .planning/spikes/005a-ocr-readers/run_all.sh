#!/usr/bin/env bash
# Sequential bake-off driver (one model on the GPU at a time). Waits for each Ollama pull to land.
O=/c/dev/tmp/comics/spikes/005a-ocr-readers; PY=$O/venv/Scripts/python.exe; cd "$(dirname "$0")"
run() { # model name extra-args...
  local m=$1 n=$2; shift 2
  until $O/ollama/ollama.exe show $m >/dev/null 2>&1; do sleep 20; done
  echo "== $n $(date +%T)"; $PY bake.py ollama $m --name $n --modes page,crops,tiles "$@" > $O/log_$n.txt 2>&1
  $O/ollama/ollama.exe stop $m >/dev/null 2>&1; echo "   done $(date +%T) errs=$(grep -c ERR $O/log_$n.txt)"
}
until grep -q "HR_049_l4_t11" $O/log_qwen3vl8b.txt; do sleep 20; done; sleep 5
run qwen3.5:9b qwen35-9b --vars raw,l2,l4
run glm-ocr glm-ocr --vars raw,l2,l4
run deepseek-ocr:3b deepseek-ocr --vars raw,l2,l4
run minicpm-v4.5:8b minicpm-v45 --vars raw,l2,l4
run gemma4:e4b gemma4-e4b --vars raw,l2,l4
run qwen3.6:35b qwen36-35b --vars raw,l2,l4
run qwen3.6:27b qwen36-27b --vars l2,l4
run gemma4:26b gemma4-26b --vars l2,l4
run qwen3-vl:32b qwen3vl-32b --vars l2,l4
run qwen3.5:27b qwen35-27b --vars l2,l4
run qwen3-vl:8b qwen3vl8b-think --vars l2,l4 --think 1
echo ALLDONE $(date +%T)
