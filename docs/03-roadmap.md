# Phased Roadmap

## Phase 1: Core Engine, Storage Layout, CBR/CBZ I/O & DirectRestore MVP
- Implement configurable storage paths (`ModelsDirectory`, `TempDirectory`, `StateDirectory`), input list runner with `BatchSize` clamped to `1..10`, `.cbr`/`.cbz` reader/writer (`SharpCompress`), spread splitter, deskew, background normalization, levels, and `ComicInfo.xml`.
- Validate on multi-page spreads (`005.jpg` page 6, `008.jpg` page 12) across macOS and Windows.

## Phase 2: Local ONNX Halftone/SR, Model Manifest & Device Profiles
- Integrate `Microsoft.ML.OnnxRuntime` with cross-platform execution providers (`CoreML` on macOS, `DirectML`/`CUDA` on Windows, `CPU` fallback) and overlapping tile inference.
- Implement `models.manifest.json` loader, SHA-256 verification, and `archival`, `ipad`, and `kindle` device profiles.

## Phase 3: Cross-Platform Desktop UI (Avalonia UI)
- Build Avalonia desktop UI for input list management, `1..10` batch queue control, model management/downloads/storage path selection, cache/uninstall cleanup actions, configuration, output destination, and `.cbz`/`.cbr` packaging.
- Verify builds and UI behavior on macOS (`arm64`/`x64`) and Windows (`x64`/`arm64`).

## Phase 4: Controlled Multi-Batch Runs & QA Triage
- Run controlled batches (`BatchSize` `1..10`) from the input list across *Dylan Dog* issues, inspect `qa-report.json` flags, and refine thresholds.

## Phase 5: Panel Matching & `HybridComposite`
- Implement panel segmentation and `ORB`/`AKAZE` + RANSAC homography matching between Yugoslavian scans and Italian digital masters, plus ONNX inpainting and fallback to `DirectRestore`.

## Phase 6: Local OCR, Reasoning Translation & Open-Source Release
- Integrate local OCR + local reasoning/VLM translation with JSON schema and glossary enforcement, balloon text fitting, installer/uninstaller cleanup hooks, and release packaging/docs.
