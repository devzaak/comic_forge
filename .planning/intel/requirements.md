# Requirements (PRD intel)

Sources: docs/02-feature-set.md (PRD, F1-F6) and docs/04-milestones-and-gates.md (PRD via manifest override; exit criteria treated as acceptance criteria).
No competing acceptance variants detected between the two PRDs (see INGEST-CONFLICTS.md for the .cbr capability warning).

## REQ-input-list-batch-ingestion
- source: C:/dev/comic_forge/docs/02-feature-set.md (F1)
- description: Load and validate an input list of items (Yugoslavian scan archives/folders and optional matching Italian master archives/folders). Enforce configurable `BatchSize` strictly in range `[1, 10]` (defaulting to a safe small batch such as `1`-`5`), executing one controlled batch at a time with queue state (`Queued`, `Running`, `Completed`, `Flagged`, `Failed`, `Paused`). Read `.cbz` (ZIP) and `.cbr` (RAR/archive) inputs via `SharpCompress` using streaming extraction so large archives do not exhaust RAM. Detect spreads vs. single pages, split spine gutters, deskew, crop outer borders, and pad clean margins.
- acceptance: absent in source (milestone exit criteria in docs/04: REQ-m1-geometry-storage-restore-mvp)
- scope: input list, batch sizing, archive ingestion, queue state, spread detection, deskew, crop

## REQ-direct-restore
- source: C:/dev/comic_forge/docs/02-feature-set.md (F2, Mode A `DirectRestore`)
- description: Flatten uneven paper lighting and spine shadows without destroying fine ink strokes. Remove newsprint halftone dot patterns and scan speckle via local ONNX model + calibrated tonal mapping. Export device profiles: `archival` (high-detail preservation, minimal clipping); `ipad` (balanced contrast, preserved subtle gray tones/shading); `kindle` (tuned contrast/gamma and tonal handling to avoid muddy E-Ink gray blocks while keeping small Serbian/Croatian/Italian glyphs intact).
- acceptance: absent in source (milestone exit criteria in docs/04: REQ-m2-onnx-manifest-device-profiles)
- scope: DirectRestore, halftone removal, tonal mapping, device profiles

## REQ-hybrid-composite
- source: C:/dev/comic_forge/docs/02-feature-set.md (F3, Mode B `HybridComposite`)
- description: Match each panel on a Yugoslavian scan to its counterpart on the Italian digital page using feature detection and homography verification. Verify alignment via inlier ratio and reprojection error; fall back to `DirectRestore` per-panel or per-page if alignment is unreliable. Support two sub-strategies for Yugoslavian text: (1) Balloon/Text Extraction & Placement: isolate/clean Yugoslavian dialogue/SFX regions and composite onto aligned clean Italian art; (2) Inpaint + Typeset: mask text regions on Italian art, run local ONNX inpainting, and render text with line-wrapping and balloon bounds checking.
- acceptance: absent in source (milestone exit criteria in docs/04: REQ-m4-hybrid-alignment-inpainting)
- scope: HybridComposite, panel matching, homography, inpainting, typesetting, fallback

## REQ-local-ocr-translation
- source: C:/dev/comic_forge/docs/02-feature-set.md (F4, `Translate` stage)
- description: Run local OCR on detected text/balloon regions (supporting Latin/Serbian/Croatian/Italian characters). Pass OCR candidates + panel context + project glossary (character names like Dylan Dog, Groucho, Sibil Browning, recurring terms, humor/idiom notes) to a local reasoning/VLM model returning strict JSON (`balloon_id`, `source_text`, `translated_text`, `confidence`). Render translated text cleanly inside balloon bounds with automatic font-size step-down and overflow warning flags.
- acceptance: absent in source (milestone exit criteria in docs/04: REQ-m5-local-translation-typesetting)
- scope: local OCR, translation, glossary, strict JSON, typesetting

## REQ-output-packaging-qa
- source: C:/dev/comic_forge/docs/02-feature-set.md (F5)
- description: Write output archives to the configured destination in `.cbz` (standard ZIP) or `.cbr` format in reading order, including `ComicInfo.xml` metadata. Keep EPUB conversion out of core scope by default (relying on dedicated EPUB tools), while keeping file naming/metadata clean for downstream EPUB converters. Generate `qa-report.json` and `qa-summary.md` highlighting low-confidence homographies, low-confidence OCR, text overflows, and fallback pages.
- acceptance: absent in source (output validity criteria in docs/04: REQ-m1-geometry-storage-restore-mvp)
- scope: output packaging, cbz, cbr, ComicInfo.xml, QA report

## REQ-desktop-ui-storage
- source: C:/dev/comic_forge/docs/02-feature-set.md (F6)
- description: Cross-platform desktop UI (`ComicForge.Desktop`). Input List & Queue Manager: add/remove/reorder items, set `BatchSize` (`1..10`), run next batch / pause / resume / retry flagged items, view live per-page and per-batch progress. Model Manager & Storage Controls: choose custom `ModelsDirectory` (e.g., secondary/external SSD), inspect required/optional ONNX and local LLM/OCR models, verify SHA-256 hashes and licenses, download/update models, delete individual or all downloaded models. Maintenance & Clean Reset: one-click purge of temporary tile/staging caches and optional full app-data reset for clean uninstall. Configuration & Output: restoration mode (`DirectRestore` vs. `HybridComposite`), device profile (`archival`, `ipad`, `kindle`), translation toggle/glossary path, output directory, output archive format (`.cbz` vs. `.cbr`).
- acceptance: absent in source (milestone exit criteria in docs/04: REQ-m3-desktop-ui)
- scope: desktop UI, queue manager, model manager, storage controls, maintenance, configuration

## REQ-m1-geometry-storage-restore-mvp
- source: C:/dev/comic_forge/docs/04-milestones-and-gates.md (M1: Geometry, Storage, CBR/CBZ & Direct Restoration MVP)
- description: Geometry, storage, CBR/CBZ I/O and DirectRestore MVP. Gate for all milestones: every milestone requires passing automated unit/integration tests and fixture verification before advancing.
- acceptance: Enforces `BatchSize` in `[1, 10]`; isolates temp/staging files and cleans them post-run; reads `.cbr` and `.cbz` inputs; splits test spreads cleanly; deskews and crops without clipping outer panel frames; preserves dense dialogue legibility; outputs valid `.cbz`/`.cbr` with `ComicInfo.xml`.
- scope: M1, batch bounds, temp isolation, archive I/O, spread splitting, deskew, crop, ComicInfo.xml

## REQ-m2-onnx-manifest-device-profiles
- source: C:/dev/comic_forge/docs/04-milestones-and-gates.md (M2: Cross-Platform ONNX, Manifest Verification & Device Profiles)
- description: Cross-platform ONNX inference, manifest verification, and device profiles.
- acceptance: Verifies SHA-256 checksums on downloaded models; runs ONNX halftone/SR model with overlapping tiles and automatic execution-provider fallback (`CoreML` / `DirectML` / `CUDA` / `CPU`); produces verified `archival`, `ipad`, and `kindle` outputs.
- scope: M2, SHA-256, ONNX, tiling, execution providers, device profiles

## REQ-m3-desktop-ui
- source: C:/dev/comic_forge/docs/04-milestones-and-gates.md (M3: Desktop UI)
- description: Desktop UI for model, storage, queue and config management.
- acceptance: Avalonia UI runs on macOS and Windows, enforces `BatchSize` `1..10`, allows user-selected `ModelsDirectory`, supports model download/verify/delete and cache/data cleanup, manages input list & queue state, and configures output destination & `.cbz`/`.cbr` format.
- scope: M3, Avalonia UI, ModelsDirectory, queue state, cleanup, output format

## REQ-m4-hybrid-alignment-inpainting
- source: C:/dev/comic_forge/docs/04-milestones-and-gates.md (M4: Hybrid Alignment & Inpainting)
- description: Hybrid panel alignment and inpainting.
- acceptance: Aligns matching panels across Yugoslavian/Italian page pairs with homography inlier checks; falls back cleanly to `DirectRestore` on mismatched/cropped panels; inpaints text areas without obvious smear artifacts.
- scope: M4, homography alignment, inpainting, fallback

## REQ-m5-local-translation-typesetting
- source: C:/dev/comic_forge/docs/04-milestones-and-gates.md (M5: Local Translation & Typesetting)
- description: Local translation and typesetting.
- acceptance: Produces valid JSON translations adhering to glossary terms; fits translated text inside target balloon bounds on standard panels; flags text overflow or low-confidence OCR in `qa-report.json`.
- scope: M5, local translation, glossary, typesetting, qa-report.json

## REQ-m6-v1-release-clean-uninstall
- source: C:/dev/comic_forge/docs/04-milestones-and-gates.md (M6: Cross-Arch Open-Source v1.0 & Clean Uninstall Readiness)
- description: Cross-architecture open-source v1.0 and clean uninstall readiness.
- acceptance: Builds and passes tests across macOS (`arm64`/`x64`) and Windows (`x64`/`arm64`); uninstaller and in-app cleanup remove managed app data/caches cleanly without touching user comic archives; configuration and model manifest documented with reproducible sample run.
- scope: M6, cross-arch builds, clean uninstall, documentation, release
