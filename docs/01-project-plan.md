# Project Plan: ComicForge

## Objective
Build an open-source, cross-platform (**macOS** and **Windows**, across x64 and ARM64) `.NET` desktop + CLI application using local computer vision, ONNX models, local OCR, and local reasoning/VLM models to restore vintage comic scans (starting with 800+ *Dylan Dog* issues comparing Yugoslavian newsprint scans against Italian digital masters), produce device-calibrated `.cbz` or `.cbr` archives (iPad and E-Ink Kindle), and optionally translate text locally.

## Design Principles
1. **Controlled Batch Execution (1–10):** Work off an explicit input list in bounded batches (`min = 1`, `max = 10`) rather than dumping 800+ issues into an unthrottled run.
2. **Quality & Determinism Over Shortcuts:** Prefer verifiable image-processing stages, confidence thresholds, and clean fallbacks over fragile one-shot hacks.
3. **Zero Recurring Cost:** Run 100% locally on consumer hardware (CPU + GPU/NPU via ONNX Runtime / local model servers) with configurable batch concurrency and memory/VRAM budgets.
4. **Cross-Architecture First-Class Support:** Support both `x64` and `arm64` (Apple Silicon and Windows ARM64) on macOS and Windows.
5. **User-Controlled Storage & Clean Lifecycle:** Keep models, cache/temp files, app settings, and user comic archives cleanly separated so users control where large weights live and can purge/uninstall cleanly.
6. **Graceful Degradation:** If panel homography or OCR confidence falls below threshold in hybrid/translation mode, fall back cleanly to `DirectRestore` and flag the page in the QA report rather than failing the batch.

## Core Architecture
- **Cross-Platform Desktop UI (`ComicForge.Desktop` — Avalonia UI):** Manages input lists, batch size (`1..10`), queue/batch execution, model discovery/download/verification/removal, storage paths, restoration/translation/device settings, output destination & archive format (`.cbz` / `.cbr`), and QA review.
- **Ingestion, Archives & Geometry (`ComicForge.Vision`):** Reads `.cbr` and `.cbz` (and loose page folders), detects spreads vs. single pages, splits spine gutters, deskews, crops margins, detects panels, and computes panel homography (`ORB`/`AKAZE` + `FindHomography`).
- **Restoration, Inference & Translation (`ComicForge.Inference`):** ONNX halftone removal / super-resolution, background normalization, device profiles (`archival`, `ipad`, `kindle`), local ONNX inpainting (e.g., LaMa), local OCR, and local LLM/VLM translation with glossary/JSON enforcement.
- **Orchestration & Packaging (`ComicForge.Cli` + `ComicForge.Core`):** Input list & batch runner (`1..10` items per batch), checkpoint store (SQLite/JSONL), model/storage manager, QA anomaly report, and `.cbz` / `.cbr` writer (with optional external EPUB tooling handoff).
