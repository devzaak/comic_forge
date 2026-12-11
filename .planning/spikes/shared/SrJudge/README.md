# SrJudge (shared by spikes 003a-c)

An OCR judge and side-by-side viewer for the SR comparison spikes. It runs as a separate process, because RapidOcrNet's CPU `onnxruntime.dll` cannot coexist with the DirectML package an SR app uses (spikes 001/002).

- `prep --out <inputs> --gt <this dir>/gt` writes the fixed input set:
  - HR pages
  - IT pages degraded to 0.33x, plus their full-res refs
  - synthetic diacritic strips (from `../../002-ocr-judge/Synth.cs`)
  - the GT files
  - `targets.json`, with the per-page archival target `DstW x DstH`
  - The canonical set is at `C:\dev\tmp\comics\spikes\003a-sr-classical\inputs`.
- `score --inputs <inputs> --out <dir> [--model v6m|v6s|v5] name=<candDir> ...` scores each candidate dir against raw:
  - GT word recall, diacritic hits and false diacritics
  - word F1 against full-res for IT
  - It writes `results.json` and `viewer.html`.
  - OCR is cached next to each PNG as `<Id>.<model>.ocr.json`.
- Upscaler contract: write `<candDir>/<Id>.png` at exactly `DstW x DstH` for every target. Optionally write `timing.json` with `{"<Id>": ms}`.
- `gt/` is git-ignored, because it holds copyrighted text and exists only on the dev machine.

Usage, numbers and baseline: see `../../003a-sr-classical/README.md`.
