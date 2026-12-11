# Progression Log & Refinement Loop

## Iterative Refinement Protocol (For Claude Code Sessions)
1. **Scope to One Milestone/Task:** Pick one concrete deliverable or bug fix per session; inspect only relevant files and referenced docs.
2. **Test Against Fixtures First:** Run against known fixtures (e.g., spread scans with dense text, Italian digital pages, `.cbr`/`.cbz` archives) before changing parameters globally.
3. **Measure Before & After:** Record timing, memory peak, failure/fallback rate, and visual/OCR quality observations; prefer tunable config thresholds over hardcoded magic numbers.
4. **Enforce Fallbacks & QA Flags:** When an algorithm hits ambiguous geometry, low homography inliers, or tight text boxes, log a structured QA warning and fall back safely rather than crashing or silently corrupting output.
5. **Update Log on Completion:** Append completed work, discovered edge cases, and parameter changes below.

## Session Log
- **[2026-12-10] Baseline Experiment & Architecture:** Validated that cloud generative image tools either alter/garble dense comic lettering or trigger safety filters on mature horror scenes in *Dylan Dog*, confirming a local `.NET` + OpenCV + ONNX pipeline. Noted page index differences between scans and Italian digital pages (e.g., `008.jpg` left/right vs. `06b.jpg`).
- **[2026-12-10] Scope Refinement & Target Architecture:** Scoped execution to input-list batches of `1..10` items, added `.cbr`/`.cbz` archive I/O (deferring EPUB to dedicated external tools), added cross-platform/cross-architecture support (macOS & Windows, x64 & ARM64) with Avalonia UI for model/download/queue/config management, and authored `docs/06-target-architecture.md`.
- **[2026-12-10] Storage, Model Sourcing & Clean Uninstall Spec:** Added `docs/07-storage-and-models.md` defining user-controlled `ModelsDirectory`, `models.manifest.json` schema with SHA-256 & license metadata, memory/concurrency gates, and clean uninstall/cleanup rules.
- **[2026-12-10] Runtime Trade-Offs, Python Sidecar & Vision Logic Flows:** Added `docs/08-runtime-sidecar-and-vision-flows.md` capturing macOS/.NET evaluation, CoreML + ONNX trade-offs and release timing, optional Python local service architecture, Ollama vs. in-process LLM reasoning, and deterministic-first spread detection & cropping flows.
- **[Next] M1 Implementation:** Scaffold solution with `ComicForge.Core`, `ComicForge.Vision`, `ComicForge.Inference`, `ComicForge.Cli`, and `ComicForge.Desktop` (Avalonia), starting with batch validation (`1..10`), storage path resolution, `SharpCompress` archive handling, and `DirectRestore`.
