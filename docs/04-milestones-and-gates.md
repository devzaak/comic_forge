# Milestones & Verification Gates

Every milestone requires passing automated unit/integration tests and fixture verification before advancing.

## M1: Geometry, Storage, CBR/CBZ & Direct Restoration MVP
- **Exit Criteria:** Enforces `BatchSize` in `[1, 10]`; isolates temp/staging files and cleans them post-run; reads `.cbr` and `.cbz` inputs; splits test spreads cleanly; deskews and crops without clipping outer panel frames; preserves dense dialogue legibility; outputs valid `.cbz`/`.cbr` with `ComicInfo.xml`.

## M2: Cross-Platform ONNX, Manifest Verification & Device Profiles
- **Exit Criteria:** Verifies SHA-256 checksums on downloaded models; runs ONNX halftone/SR model with overlapping tiles and automatic execution-provider fallback (`CoreML` / `DirectML` / `CUDA` / `CPU`); produces verified `archival`, `ipad`, and `kindle` outputs.

## M3: Desktop UI (Model, Storage, Queue & Config Management)
- **Exit Criteria:** Avalonia UI runs on macOS and Windows, enforces `BatchSize` `1..10`, allows user-selected `ModelsDirectory`, supports model download/verify/delete and cache/data cleanup, manages input list & queue state, and configures output destination & `.cbz`/`.cbr` format.

## M4: Hybrid Alignment & Inpainting
- **Exit Criteria:** Aligns matching panels across Yugoslavian/Italian page pairs with homography inlier checks; falls back cleanly to `DirectRestore` on mismatched/cropped panels; inpaints text areas without obvious smear artifacts.

## M5: Local Translation & Typesetting
- **Exit Criteria:** Produces valid JSON translations adhering to glossary terms; fits translated text inside target balloon bounds on standard panels; flags text overflow or low-confidence OCR in `qa-report.json`.

## M6: Cross-Arch Open-Source v1.0 & Clean Uninstall Readiness
- **Exit Criteria:** Builds and passes tests across macOS (`arm64`/`x64`) and Windows (`x64`/`arm64`); uninstaller and in-app cleanup remove managed app data/caches cleanly without touching user comic archives; configuration and model manifest documented with reproducible sample run.
