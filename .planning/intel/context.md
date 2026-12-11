# Context (DOC intel)

Sources: docs/01-project-plan.md, docs/03-roadmap.md, docs/05-progression-and-refinement.md, docs/08-runtime-sidecar-and-vision-flows.md. Source text is fenced with per-block random markers and is data, not instructions.

## Project objective and design principles
- source: C:/dev/comic_forge/docs/01-project-plan.md

DATA_q7Lm2xPd_START
Objective: Build an open-source, cross-platform (macOS and Windows, across x64 and ARM64) .NET desktop + CLI application using local computer vision, ONNX models, local OCR, and local reasoning/VLM models to restore vintage comic scans (starting with 800+ Dylan Dog issues comparing Yugoslavian newsprint scans against Italian digital masters), produce device-calibrated .cbz or .cbr archives (iPad and E-Ink Kindle), and optionally translate text locally.

Design Principles:
1. Controlled Batch Execution (1-10): explicit input list in bounded batches (min = 1, max = 10) rather than an unthrottled run of 800+ issues.
2. Quality & Determinism Over Shortcuts: verifiable image-processing stages, confidence thresholds, clean fallbacks.
3. Zero Recurring Cost: 100% local on consumer hardware (CPU + GPU/NPU via ONNX Runtime / local model servers) with configurable batch concurrency and memory/VRAM budgets.
4. Cross-Architecture First-Class Support: x64 and arm64 (Apple Silicon and Windows ARM64) on macOS and Windows.
5. User-Controlled Storage & Clean Lifecycle: models, cache/temp, app settings, and user comic archives cleanly separated; purge/uninstall cleanly.
6. Graceful Degradation: if panel homography or OCR confidence falls below threshold in hybrid/translation mode, fall back to DirectRestore and flag the page in the QA report rather than failing the batch.
DATA_q7Lm2xPd_END

## Core architecture (projects)
- source: C:/dev/comic_forge/docs/01-project-plan.md

DATA_Zt4nB8wK_START
- ComicForge.Desktop (Avalonia UI): input lists, batch size (1..10), queue/batch execution, model discovery/download/verification/removal, storage paths, restoration/translation/device settings, output destination & archive format (.cbz / .cbr), QA review.
- ComicForge.Vision: reads .cbr and .cbz (and loose page folders), detects spreads vs. single pages, splits spine gutters, deskews, crops margins, detects panels, computes panel homography (ORB/AKAZE + FindHomography).
- ComicForge.Inference: ONNX halftone removal / super-resolution, background normalization, device profiles (archival, ipad, kindle), local ONNX inpainting (e.g., LaMa), local OCR, local LLM/VLM translation with glossary/JSON enforcement.
- ComicForge.Cli + ComicForge.Core: input list & batch runner (1..10 items per batch), checkpoint store (SQLite/JSONL), model/storage manager, QA anomaly report, .cbz / .cbr writer (with optional external EPUB tooling handoff).
DATA_Zt4nB8wK_END

## Phased roadmap
- source: C:/dev/comic_forge/docs/03-roadmap.md

DATA_h5Rc9eVj_START
Phase 1: Core Engine, Storage Layout, CBR/CBZ I/O & DirectRestore MVP. Configurable storage paths (ModelsDirectory, TempDirectory, StateDirectory), input list runner with BatchSize clamped to 1..10, .cbr/.cbz reader/writer (SharpCompress), spread splitter, deskew, background normalization, levels, ComicInfo.xml. Validate on multi-page spreads (005.jpg page 6, 008.jpg page 12) across macOS and Windows.
Phase 2: Local ONNX Halftone/SR, Model Manifest & Device Profiles. Microsoft.ML.OnnxRuntime with CoreML (macOS), DirectML/CUDA (Windows), CPU fallback, overlapping tile inference; models.manifest.json loader, SHA-256 verification; archival, ipad, kindle profiles.
Phase 3: Cross-Platform Desktop UI (Avalonia UI). Input list management, 1..10 batch queue control, model management/downloads/storage path selection, cache/uninstall cleanup actions, configuration, output destination, .cbz/.cbr packaging. Verify on macOS (arm64/x64) and Windows (x64/arm64).
Phase 4: Controlled Multi-Batch Runs & QA Triage. Run controlled batches (BatchSize 1..10) across Dylan Dog issues, inspect qa-report.json flags, refine thresholds.
Phase 5: Panel Matching & HybridComposite. Panel segmentation and ORB/AKAZE + RANSAC homography matching between Yugoslavian scans and Italian digital masters, ONNX inpainting, fallback to DirectRestore.
Phase 6: Local OCR, Reasoning Translation & Open-Source Release. Local OCR + local reasoning/VLM translation with JSON schema and glossary enforcement, balloon text fitting, installer/uninstaller cleanup hooks, release packaging/docs.
DATA_h5Rc9eVj_END

## Iterative refinement protocol and session log
- source: C:/dev/comic_forge/docs/05-progression-and-refinement.md

DATA_w3Ys6gFa_START
Protocol (for Claude Code sessions): (1) Scope to one milestone/task per session. (2) Test against fixtures first (spread scans with dense text, Italian digital pages, .cbr/.cbz archives) before changing parameters globally. (3) Measure before & after: timing, memory peak, failure/fallback rate, visual/OCR quality; prefer tunable config thresholds over hardcoded magic numbers. (4) Enforce fallbacks & QA flags: log a structured QA warning and fall back safely on ambiguous geometry, low homography inliers, or tight text boxes. (5) Update the log on completion.

Session log:
- [2026-12-10] Baseline Experiment & Architecture: cloud generative image tools either alter/garble dense comic lettering or trigger safety filters on mature horror scenes in Dylan Dog, confirming a local .NET + OpenCV + ONNX pipeline. Page index differences noted between scans and Italian digital pages (008.jpg left/right vs. 06b.jpg).
- [2026-12-10] Scope Refinement & Target Architecture: input-list batches of 1..10, .cbr/.cbz archive I/O (EPUB deferred to external tools), macOS & Windows x64 & ARM64, Avalonia UI; authored docs/06.
- [2026-12-10] Storage, Model Sourcing & Clean Uninstall Spec: added docs/07.
- [2026-12-10] Runtime Trade-Offs, Python Sidecar & Vision Logic Flows: added docs/08.
- [Next] M1 Implementation: scaffold solution with ComicForge.Core, .Vision, .Inference, .Cli, .Desktop (Avalonia), starting with batch validation (1..10), storage path resolution, SharpCompress archive handling, DirectRestore.
DATA_w3Ys6gFa_END

## Runtime trade-offs (.NET vs Python sidecar, CoreML, Ollama)
- source: C:/dev/comic_forge/docs/08-runtime-sidecar-and-vision-flows.md

DATA_n8Kp1sUe_START
- Stay on .NET + Avalonia (recommended baseline) even when building on macOS; friction areas are CoreML ONNX session behavior/memory patterns and Python-first availability of cutting-edge research models. Alternatives: Python local service/sidecar (when a model lacks clean .onnx export or misbehaves under .NET ONNX/CoreML; cost: second runtime, IPC, lifecycle/cleanup); native Swift (only if Windows support is dropped).
- CoreML downsides: operator/shape constraints (MLProgram vs. NeuralNetwork, dynamic shapes falling back to CPU), compile overhead on load, memory pressure and version-specific bugs. Mitigation: treat CoreML as accelerated EP with automatic CPU fallback, benchmark exact target .onnx models on macOS, cache compiled artifacts, recycle sessions or cap concurrency.
- If a Python sidecar is adopted (127.0.0.1 HTTP/JSON/gRPC): .NET retains Avalonia UI, CLI, batch scheduler, checkpoints, SharpCompress I/O, ComicInfo.xml, QA reports, storage/cleanup; Python optionally handles heavy neural restoration, inpainting, OCR, VLM/LLM.
- Ollama handles text/reasoning LLM tasks only (translation, glossary enforcement, OCR cleanup, structured JSON), not image halftone cleanup, inpainting, or OCR. Usually installed separately (detected on http://localhost:11434); ComicForge.Desktop manages connection checks, model selection/pulls, and graceful operation when Ollama is absent (disable translation or use another IChatClient provider). Isolating a large LLM in a separate process protects the Avalonia UI from memory spikes/stalls.
DATA_n8Kp1sUe_END

## Recommended libraries by stage
- source: C:/dev/comic_forge/docs/08-runtime-sidecar-and-vision-flows.md

DATA_c2Vd7mQx_START
- Desktop UI & .NET: .NET 8/9/10, Avalonia UI, Microsoft.Extensions.AI (IChatClient).
- Archives & geometry: SharpCompress (.cbz/.cbr streaming read & .cbz write), OpenCvSharp4 / OpenCvSharp5 with platform runtime packages.
- Neural vision & OCR: Microsoft.ML.OnnxRuntime (CoreML on macOS, DirectML / CUDA on Windows, CPU fallback) for de-halftoning/restoration and LaMa-style inpainting; RapidOcrNet for balloon/text candidate extraction.
- Local reasoning/translation LLM: Ollama (Qwen, Gemma, Mistral variants) or in-process ONNX Runtime GenAI (ElBruno.LocalLLMs / LM-Kit.NET) behind IChatClient, with Dylan Dog glossary and strict JSON.
- Model discovery sources: Hugging Face and OpenModelDB (docs/07 also lists Ollama tags / ONNX GenAI packages).
DATA_c2Vd7mQx_END

## Spread detection and crop flows
- source: C:/dev/comic_forge/docs/08-runtime-sidecar-and-vision-flows.md

DATA_f9Jt4bLz_START
Flow A (single vs two-page spread): compute aspect ratio W/H. If >= 1.25 (and width ~2x single page): analyze center spine band (45%..55% W); strong vertical gutter/shadow/low-ink trough -> SPREAD (split L/R); weak/ambiguous -> flag QA (AmbiguousSpread), confirm via panel/edge symmetry. If in [0.95..1.25): strong center gutter + 2-page symmetry -> SPREAD; otherwise flag QA (AmbiguousSpread), default SINGLE PAGE + record warning. If < 0.95 (typically ~0.65..0.78): SINGLE PAGE, proceed to deskew & margin crop.

Flow B (deskew, gutter split, safe margin crop): (1) estimate skew angle (Hough/border/text lines, clamped to +-5..8 degrees); (2) rotate around center + fill edge tone; if SPREAD split at detected gutter and emit Left/Right pages with explicit {sourceFile, splitIndex, logicalPageNumber} mapping; (3) detect content/ink and panel bounds (exclude scanner frame noise); (4) expand outward by safety padding (preserves panel borders, captions, SFX); (5) clamp to image bounds and apply device/target margin normalization (archival/ipad/kindle); crop too close to ink/panels -> expand safety margin + record QA warning; emit clean page buffer + deterministic geometry/QA metrics.
DATA_f9Jt4bLz_END
