# Spike Manifest

## Ideas

### fidelity-sr-dewarp
Prove that a local net11 + OpenCvSharp5 + ONNX Runtime (DirectML/CPU) pipeline on Windows x64 can upscale and dewarp very low-resolution Croatian/Serbian Dylan Dog scans without inventing glyphs, measured by a local OCR judge, and compare SPAN vs Real-ESRGAN anime_6B vs classical upscale, and UVDoc vs classical dewarp.

**Requirements:**
- Fidelity wins over crispness: no invented glyphs; OCR must not regress vs raw (QA-05)
- Upscale factor chosen per page from measured source size vs profile target (INF-06)
- Archival target ~A4 at 300 dpi (~2480x3508); ipad = iPad Pro 13"; kindle = Paperwhite (INF-07)
- Real scans are read-only at `C:\dev\tmp\comics\Dylan Dog Episode 1`; all spike outputs, temp files and model downloads go under `C:\dev\tmp\comics\` (user-authorised). Never commit scans or outputs.
- Each comparison spike ships an HTML side-by-side viewer (zoomed crops + OCR text/confidence + time/page) for human judgement
- Build order agreed: 001, 002, 003a-c, 004a-b

**Test data inventory (2026-12-11):**
- Croatian/Serbian (bad scan): `Dylan Dog - ZS 1 - Doktor Ksabaras (1987)` (.cbz + unpacked), 50 jpg, ~350-390 x 500-591 px, aspect 0.66-1.52 (includes 2-page spreads). Reaching archival 3508 px tall needs ~6-7x upscale.
- Italian master: `001 - L.Alba.Dei.Morti.Viventi` (.cbr + unpacked), 97 jpg, ~1100-1165 x 1600-1652 px singles (cover 381x500), names like `01b.JPG`, `02 b.jpg` (irregular numbering).
- Toolchain: .NET SDK 11.0.101, Python 3.12 (no torch yet), RTX 4080 Laptop 12 GB.

### text-legibility
Since pixel SR cannot recover the lettering (003a-c), find the best local way to *read* the lettering and make it legible: stronger local OCR/VLM readers, language-aware correction, segment-wise processing (text regions vs art), OCR before upscale, text-specific enhancement (contrast, binarisation, line tracing/vectorisation), and Gemini-style re-lettering (read text, clean balloon, re-typeset).

**Requirements:**
- **Quality over speed (user, 2026-12-12):** minutes to tens of minutes per page are acceptable; never trade output quality for speed. Rank candidates by quality, report time only as a cost.
- 100% local, fits RTX 4080 Laptop 12 GB (benchmarked); a 48 GB Apple Silicon Mac on the LAN is a research-only option for bigger models; Python allowed in spikes, product path must be reachable from .NET (ONNX, Ollama, or a sidecar noted as a cost)
- Judge = shared SrJudge GT (6 HR pages / 540 words, git-ignored) plus diacritic recall; character error rate where useful
- Same data, runbook and no-commit rules as fidelity-sr-dewarp

## Spikes

| # | Idea | Name | Type | Validates | Verdict | Tags |
|---|------|------|------|-----------|---------|------|
| 001 | fidelity-sr-dewarp | stack-smoke | standard | Given net11 + OpenCvSharp5 win-x64 + ORT DirectML, when a console app loads an image and runs a tiny ONNX model, then it runs on GPU with CPU fallback | VALIDATED | stack, onnx, directml |
| 002 | fidelity-sr-dewarp | ocr-judge | standard | Given RapidOcrNet ONNX on net11, when reading a raw scan crop, then it returns text + confidence for Č Ć Ž Š Đ | PARTIAL | ocr, qa |
| 003a | fidelity-sr-dewarp | sr-classical | comparison | Lanczos + unsharp to target: OCR no worse; timing | PARTIAL | sr |
| 003b | fidelity-sr-dewarp | sr-span | comparison | SPAN ONNX tiled on DirectML: OCR no worse, no invented glyphs, sharper than 003a | INVALIDATED | sr, onnx |
| 003c | fidelity-sr-dewarp | sr-realesrgan | comparison | Real-ESRGAN anime_6B ONNX: crispness vs glyph invention vs 003b | INVALIDATED | sr, onnx, gan |
| 004a | fidelity-sr-dewarp | dewarp-classical | comparison | Panel-border/contour remap in OpenCvSharp straightens frames | PARTIAL | dewarp |
| 004b | fidelity-sr-dewarp | dewarp-uvdoc | comparison | UVDoc ONNX grid + remap straighter than 004a, no pixel invention | PARTIAL | dewarp, onnx |
| 005a | text-legibility | ocr-readers | comparison | Deep research + bake-off of local OCR/VLM readers (PP-OCRv6 baseline, Surya, Florence-2, GOT-OCR2, Qwen-VL / MiniCPM-V / Gemma via Ollama, PaddleOCR-VL, etc.) on raw HR pages, with and without LLM/dictionary diacritic correction: who reads Croatian lettering best, at what cost | VALIDATED | ocr, vlm, research |
| 005b | text-legibility | segment-enhance | comparison | Segment text regions vs art; text-specific enhancement (contrast, binarisation, text SR, line tracing / vectorisation) and OCR-before-upscale; does any make lettering more legible than Lanczos without inventing glyphs | INVALIDATED | text, sr, vector |
| 005c | text-legibility | relettering | comparison | Gemini-style: best reader from 005a, clean balloons (inpaint/fill), re-typeset in a comic font matched to size; readability vs fidelity to the original hand lettering | PARTIAL | text, typeset |
| 006 | text-legibility | lit-review | research | Deep online research: papers, tools and practitioner pipelines for restoring/reading text and line art in degraded low-res scans (document image enhancement, text SR, historical-document OCR, comic/manga restoration & translation tools, scanlation workflows); map ideas onto our measured results and propose next spikes | VALIDATED | research |
| 007a | text-legibility | tta-consensus-read | comparison | Best reader x N=8 augmented crops, alignment fusion, per-word consensus entropy: recall > 86.9%, dia > 71/84, entropy ranks wrong words (AUROC); Mac 35B escalation arm research-only | PARTIAL | ocr, vlm, gate |
| 008 | text-legibility | glyph-bank | standard | Per-issue glyph bank: cluster and sub-pixel-fuse glyph instances from high-agreement words; leave-one-out prototypes beat single-instance Lanczos; carons visibly resolved | PARTIAL | text, glyph, opencv |
| 009 | text-legibility | synth-verify | comparison | Render reader hypotheses with 008 prototypes, degrade with estimated PSF, score vs crop: lowers 005c wrong-word rate (75/538) without lowering recall | INVALIDATED | text, verify, glyph |
| 007b | text-legibility | grounded-correction | comparison | VLM picks among Hunspell candidates with crop for 007a-flagged words: recall rises, 0 broken GT words | PARTIAL | ocr, vlm |
| 010 | text-legibility | glyph-reletter | comparison | Re-letter only verified words with the letterer's own prototypes: read-back >= original pixels (85.6%), look faithful | PARTIAL | text, typeset |
| 011 | text-legibility | hybrid-dense-align | comparison | Panel homography + RoMa/LightGlue dense flow for HR/IT pairs: lower residual misalignment; EP attribution (Phase 5 prep) | VALIDATED | hybrid, onnx |

