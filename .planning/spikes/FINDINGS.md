# Spike Findings: fidelity-sr-dewarp

Living summary for the user. Updated by the orchestrator after each spike is reviewed. Details per spike in `.planning/spikes/NNN-*/README.md`.

**Status (2026-12-11):** 001 done; 002 running. Order: 001 stack-smoke, 002 ocr-judge, 003a/b/c SR, 004a/b dewarp.

## Context
- Croatian/Serbian scan pages are tiny (~350-390 x 500-591 px); archival target ~3508 px tall needs ~6-7x upscale. Glyph invention is the main risk.
- Italian master pages are ~1100 x 1600 px.

## Results by spike
| # | Spike | Verdict | Key finding | Reviewed |
|---|-------|---------|-------------|----------|
| 001 | stack-smoke | VALIDATED | net11 + OpenCvSharp5 5.1 + ORT DirectML 1.24.4 work; DML 7-19x faster than CPU on conv; DML and CUDA ORT packages clash (one native flavour per build) | 2026-12-11 |
| 002 | ocr-judge | PENDING | | |
| 003a | sr-classical | PENDING | | |
| 003b | sr-span | PENDING | | |
| 003c | sr-realesrgan | PENDING | | |
| 004a | dewarp-classical | PENDING | | |
| 004b | dewarp-uvdoc | PENDING | | |

## Decisions needed from you
(none yet)

## Orchestrator notes
- **001:**
  - **Build:** DirectML is the practical GPU default. CUDA needs a separate install of CUDA 12 plus cuDNN 9, several hundred MB.
  - **Packaging:** `Microsoft.ML.OnnxRuntime.DirectML` and `...Gpu.Windows` silently overwrite each other's `onnxruntime.dll`, and DML disappears. Ship one native flavour per build, so FND-02/INF-01 must change.
  - **Version pin:** the DirectML package is pinned at 1.24.4 while ORT core is 1.32.0. Track Windows ML as its successor.
  - **Models:** one unsupported op silently falls back to CPU. Keep resampling in OpenCV, and check EP attribution for every model; UVDoc `grid_sample` is at risk.
  - **Tiling:** every new input shape pays a 11-234 ms DML warm-up, so tile to a fixed shape.
