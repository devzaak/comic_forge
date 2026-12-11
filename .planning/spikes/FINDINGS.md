# Spike Findings: fidelity-sr-dewarp

Living summary for the user. Updated by the orchestrator after each spike is reviewed. Details per spike in `.planning/spikes/NNN-*/README.md`.

**Status (2026-12-11):** 001-002 done; 003a running. Order: 001 stack-smoke, 002 ocr-judge, 003a/b/c SR, 004a/b dewarp.

## Context
- Croatian/Serbian scan pages are tiny (~350-390 x 500-591 px); archival target ~3508 px tall needs ~6-7x upscale. Glyph invention is the main risk.
- Italian master pages are ~1100 x 1600 px.

## Results by spike
| # | Spike | Verdict | Key finding | Reviewed |
|---|-------|---------|-------------|----------|
| 001 | stack-smoke | VALIDATED | net11 + OpenCvSharp5 5.1 + ORT DirectML 1.24.4 work; DML 7-19x faster than CPU on conv; DML and CUDA ORT packages clash (one native flavour per build) | 2026-12-11 |
| 002 | ocr-judge | PARTIAL | RapidOcrNet 4.2 works on net11, but OCR *confidence* does not track accuracy (cannot rank upscalers); raw HR scans lose nearly all diacritics (0-2/16 words) | 2026-12-11 |
| 003a | sr-classical | PENDING | | |
| 003b | sr-span | PENDING | | |
| 003c | sr-realesrgan | PENDING | | |
| 004a | dewarp-classical | PENDING | | |
| 004b | dewarp-uvdoc | PENDING | | |

## Decisions needed from you
- **QA-05 rework (non-blocking):** spike 002 shows OCR confidence cannot detect legibility loss. Proposal: QA-05 compares raw vs restored with a *disagreement* check (word diff between two OCR models / raw vs restored text), and the real metric becomes word recall against a small hand-transcribed local GT set (5+ pages, git-ignored). Confirm when you review.

## Orchestrator notes
- **001:**
  - **Build:** DirectML is the practical GPU default. CUDA needs a separate install of CUDA 12 plus cuDNN 9, several hundred MB.
  - **Packaging:** `Microsoft.ML.OnnxRuntime.DirectML` and `...Gpu.Windows` silently overwrite each other's `onnxruntime.dll`, and DML disappears. Ship one native flavour per build, so FND-02/INF-01 must change.
  - **Version pin:** the DirectML package is pinned at 1.24.4 while ORT core is 1.32.0. Track Windows ML as its successor.
  - **Models:** one unsupported op silently falls back to CPU. Keep resampling in OpenCV, and check EP attribution for every model; UVDoc `grid_sample` is at risk.
  - **Tiling:** every new input shape pays a 11-234 ms DML warm-up, so tile to a fixed shape.
- **002:**
  - **Judge:** PP-OCRv6 medium (multilingual, about 10 s/page on CPU) reads Đ and Ć from 12 px up. v5 latin never outputs Đ.
  - **Raw HR scans:** carons are about 1 px, so every model reads only 0-2 of 16 diacritic words. Source resolution is the limit, not the dictionary.
  - **Confidence:** Spearman rho between confidence and accuracy is about 0-0.6 in the useful range, so confidence only flags catastrophic failures.
  - **Lanczos alone:** it already lifts recall on degraded Italian pages (v5: +12 points).
  - **003 judging:** word recall against hand GT, plus synthetic diacritic counts as the invented-glyph check, plus your eyes in the viewer.
  - **GT transcript:** git-ignored, because it is copyrighted text (DEC-004).
