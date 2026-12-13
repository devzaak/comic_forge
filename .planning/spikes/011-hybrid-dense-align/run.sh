#!/bin/sh
# Full 011 run: selftest (synthetic, CPU + GPU) -> pair -> run (all methods, all confident pairs) -> viewer -> ONNX probe.
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe
O=C:/dev/tmp/comics/spikes/011-hybrid-dense-align
export PYTHONIOENCODING=utf-8 TORCH_HOME=$O/models PYTHONPATH=$O/pylib   # pylib: uv pip install --target (see README)
cd "$(dirname "$0")"
$PY align.py selftest && $PY align.py selftest --gpu || exit 1
$PY align.py pair > $O/pair.log 2>&1 && $PY align.py run > $O/run.log 2>&1 && $PY align.py viewer
CUDA_VISIBLE_DEVICES= $PY onnx_probe.py > $O/onnx/probe.log 2>&1
