# Requirements: ComicForge

**Defined:** 2026-12-11
**Core Value:** A batch of up to 10 vintage comic issues restores unattended, entirely on the user's machine, into `.cbz` files readable on iPad and Kindle, with every doubtful page flagged in `qa-report.json` instead of silently wrong.

Locked decisions DEC-001..DEC-006 are in `.planning/PROJECT.md`. Wording below already applies them: `.cbz` output only (`.cbr` read-only), `net11.0` + OpenCvSharp5, Windows x64 first, thin UI early. Thresholds marked TBD are set at the named phase's planning step.

## v1 Requirements

Each maps to exactly one roadmap phase (Traceability below). Phases 1-7 target Windows x64. Phase 8 items are marked **(Deferred)**: kept, not deleted.

### Foundation

- [ ] **FND-01**: The solution targets a single TFM `net11.0` (`global.json` pins the 11.x SDK) and `dotnet build ComicForge.sln` and `dotnet test ComicForge.sln` succeed on Windows x64
- [ ] **FND-02**: A Windows-x64-only stack check, recorded in a short committed report, shows on net11.0: OpenCvSharp5 `win-x64` runtime loads and runs read/rotate/threshold plus ORB/AKAZE + `FindHomography`; ONNX Runtime runs a trivial model on the CPU EP, and DirectML / CUDA EP sessions are created where the hardware exists (an absent EP is recorded as unavailable, not as a failure); the report also states how the DirectML and CUDA native packages coexist. A blocking failure is escalated to the user before later phases start
- [ ] **FND-03**: Fixtures follow DEC-004: a deterministic, seeded generator and/or public-domain pages are committed (halftone, spreads with gutter shadow, skew, dense text incl. Č Ć Ž Š Đ); real scans are read from the git-ignored path in `COMICFORGE_FIXTURES`; tests needing them are reported as skipped (with reason) when it is absent; `.gitignore` covers the local fixture path

### Cross-Cutting (established in Phase 1, enforced in every later phase)

- [ ] **XCUT-01**: `BatchSize` is validated to `1..10` in the domain model (`ArgumentOutOfRangeException` outside the range), the CLI (non-zero exit with a clear message) and `config.json` load; an input list may hold 800+ items but one run executes at most one bounded batch. (UI numeric input: UI-02)
- [ ] **XCUT-02**: Every public pipeline stage accepts a `CancellationToken` and honors it within a bounded latency (at most one page or tile); an architecture test fails the build if any public stage in any assembly lacks the parameter
- [ ] **XCUT-03**: Every stage exposes deterministic diagnostic/QA metrics (same input + config gives identical values); tests assert determinism on fixtures
- [ ] **XCUT-04**: Pipeline execution makes no network calls; the only network egress is user-initiated model download; translation/chat endpoints must be loopback or in-process (non-local endpoints rejected); a test runs the pipeline with network access blocked
- [ ] **XCUT-05**: Raw input files are never modified, overwritten or deleted by any stage; an end-to-end test compares input hashes before and after; output destinations equal to or inside an input path are rejected
- [ ] **XCUT-06**: `dotnet test ComicForge.sln` passes offline on a clean checkout with `COMICFORGE_FIXTURES` unset (real-scan tests skipped, not failed)
- [ ] **XCUT-07**: Core/Vision/Inference stay portable: no Windows-only APIs (no `net11.0-windows` TFM, no Win32 P/Invoke, no registry, no `System.Drawing`, no hard-coded path separators); EP availability is probed at runtime, not with compile-time `#if`; an automated check (banned-API analyzer or reference scan) fails if violated

### Storage and Lifecycle

- [ ] **STOR-01**: The directory model (table below) is implemented behind a platform-neutral resolver; `ModelsDirectory` and `TempDirectory` are user-configurable, `StateDirectory` is fixed per-OS (override via `COMICFORGE_HOME` for tests/portable runs); Windows defaults are implemented and unit-tested via injected environment; macOS defaults are XPL-04
- [ ] **STOR-02**: `config.json` (ModelsDirectory, TempDirectory, BatchSize, thresholds, presets) loads and saves atomically, rejects invalid values (BatchSize outside 1..10, unwritable directories, TempDirectory overlapping an input or ModelsDirectory), and falls back to documented defaults
- [ ] **STOR-03**: All tile/archive staging lives under `<TempDirectory>/jobs/<jobId>/`; the job folder is deleted on completion, cancellation and failure; stale orphan job folders are swept at startup; a test proves no temp files are written outside `TempDirectory`
- [ ] **STOR-04**: Rotating diagnostic logs with capped retention are written under the state root

### Archives

- [ ] **ARCH-01**: Pages are read from `.cbz` (ZIP), `.cbr` (RAR) and loose page folders through SharpCompress using streaming extraction (no shelling out to `unrar`), in natural page order, with peak memory bounded independent of archive size (measured on a large synthetic archive)
- [ ] **ARCH-02**: Output is a `.cbz` written in reading order with a valid `ComicInfo.xml`, staged as a `.part` file and atomically renamed; a re-run replaces a previous ComicForge output atomically
- [ ] **ARCH-03**: `.cbr` is read-only input (DEC-001): no `.cbr` writer exists, the CLI `--format` accepts only `cbz` (anything else is rejected with a clear error), and no UI or doc offers a `.cbr` output option

### Geometry and DirectRestore Baseline

- [ ] **VIS-01**: Single page vs. two-page spread is detected from aspect ratio and a center-gutter analysis (docs/08 Flow A); ambiguous cases default to single page and raise an `AmbiguousSpread` QA flag
- [ ] **VIS-02**: Spreads are split at the detected gutter into left/right pages with an explicit `{sourceFile, splitIndex, logicalPageNumber}` mapping, in correct reading order
- [ ] **VIS-03**: Page skew is estimated and corrected (clamped to a configured maximum, docs/08 suggests +-5..8 degrees) with edge-tone fill; angle error on synthetic fixtures is within a threshold TBD at Phase 1 planning
- [ ] **VIS-04**: Outer borders are cropped with safety padding so panel frames, captions and SFX are never clipped (frame containment verified on fixtures); a crop that would touch ink expands the margin and records a QA warning
- [ ] **VIS-05**: Uneven paper lighting and spine shadows are flattened and levels applied without destroying fine ink strokes (the non-ONNX DirectRestore baseline), measured by MET-01
- [ ] **VIS-06**: Non-flat (curled/warped) pages are dewarped, not just deskewed: a classical OpenCV baseline (panel-border and/or text-line based remap) straightens curved panel frames; residual frame curvature on synthetic warped fixtures is within a threshold TBD at Phase 1 planning; low-confidence dewarp is skipped and flagged `DewarpSkipped` (neural UVDoc-style dewarp is evaluated by the SR/dewarp spike)

### Queue, CLI and Input List

- [ ] **QUE-01**: An input list (JSON) of items (Yugoslavian scan archive/folder plus optional Italian master archive/folder) is loaded and validated: paths exist and are readable, formats are supported, duplicates and empty lists are reported
- [ ] **QUE-02**: A batch run executes exactly one bounded batch of up to `BatchSize` items; the next batch is an explicit action, never automatic
- [ ] **QUE-03**: Item and batch state (`Queued`, `Running`, `Completed`, `Flagged`, `Failed`, `Paused`) persists in `state/checkpoints.db` (SQLite) and survives a crash or restart; a re-run resumes without reprocessing `Completed` items
- [ ] **QUE-04**: A failing item never aborts the batch (it becomes `Failed` with a reason); `Failed` and `Flagged` items can be re-queued
- [ ] **CLI-01**: `dotnet run --project src/ComicForge.Cli -- restore --input-list <list.json> --batch-size N --out <dir> --format cbz` runs the pipeline end to end, reports progress, cancels cleanly on Ctrl+C, and returns documented exit codes

### QA Reporting

- [ ] **QA-01**: Each issue gets a versioned `qa-report.json` and a human-readable `qa-summary.md` listing per-page flags with reason codes (Phase 1: `AmbiguousSpread`, crop-safety expansion, skew clamp; later phases add homography, OCR, overflow and fallback flags); output is deterministic
- [ ] **QA-02**: All QA thresholds are config values with documented defaults (no hard-coded magic numbers) and are recorded in the report so a run is reproducible
- [ ] **QA-03**: An issue is marked `Flagged` when its flagged-page ratio exceeds the configured threshold; the agreed v1 threshold value (DEC-006) is recorded in docs and the default config
- [ ] **QA-04**: Each batch records timing, peak memory and failure/fallback rate so before/after comparisons can drive threshold tuning (docs/05 protocol); results are logged in the progression log
- [ ] **QA-05**: Legibility non-regression gate (DEC-009): at run time the READ-01 reader reads the raw and the restored page and a word-level diff flags `LegibilityRegression` when the restored page loses words beyond a threshold TBD at Phase 3 planning (set above the single-read noise floor, ~7-9 words/page per spike 010); without Ollama the PP-OCRv6 fallback reader does the diff with a looser threshold. OCR confidence and character count are not used (spike 002: they do not track accuracy). In development, word recall and diacritic recall against the git-ignored hand-transcribed GT pages (`COMICFORGE_FIXTURES`) are the quality metric for restoration changes; those tests skip when GT is absent

### Quality Metric Proxies

Replace subjective exit criteria with measurable proxies. Table of metrics below; thresholds TBD at phase planning.

- [ ] **MET-01**: A metrics harness on synthetic dense-text fixtures defines "preserves dense dialogue legibility" for geometry + DirectRestore baseline (SSIM and edge-preservation within the text mask, stroke-width retention) and gates Phase 1 outputs
- [ ] **MET-02**: Halftone-removal and device-profile fidelity proxies on synthetic halftone/newsprint fixtures (spectral halftone-residual ratio, edge preservation, Kindle small-glyph preservation, Kindle mid-gray-mass in flat regions) gate Phase 3 outputs
- [ ] **MET-03**: Inpainting "no obvious smear" is defined by ground-truth-based proxies on synthetic text-over-art fixtures (masked SSIM/PSNR, Laplacian-variance ratio mask vs. ring, boundary gradient discontinuity, residual-text response) and gates Phase 4
- [ ] **MET-04**: "Text fits standard panels" is defined by declared synthetic balloon classes and size/aspect limits plus proxies (text bbox containment inside balloon interior, font-size floor, overflow-flag precision/recall; OCR CER delta on lettering fixtures) and gates Phase 6

### Inference and Device Profiles

- [ ] **INF-01**: ONNX Runtime EP selection supports `Auto`, `DirectML`, `CUDA`, `CPU` (CoreML: XPL-03); `Auto` picks the best available and falls back to CPU automatically; the chosen EP and any fallback are recorded in diagnostics
- [ ] **INF-02**: Full-page restoration runs in overlapping tiles with seam blending so peak RAM/VRAM stays bounded on large pages (measured on a large synthetic page); seam artifacts are within the MET-02 threshold
- [ ] **INF-03**: `InferenceSession` instances are reused across pages in a batch; a `MaxConcurrentInference` semaphore (default 1 on <=16 GB machines) is configurable
- [ ] **INF-04**: (Secondary; user pain ranking puts halftone below resolution, legibility, warp and blur) A local ONNX halftone/speckle-removal model reduces newsprint halftone patterns on synthetic fixtures (MET-02) while preserving ink strokes; optional per issue
- [ ] **INF-05**: Device profiles `archival`, `ipad`, `kindle` produce distinct, verified outputs: `archival` preserves detail with minimal clipping, `ipad` keeps subtle grays, `kindle` avoids muddy gray blocks while keeping small Serbian/Croatian/Italian glyphs intact
- [ ] **INF-06**: (DEC-008) Upscale: the default is Lanczos (or linear) resampling to the active profile's target size, with the factor chosen per page from measured source resolution; no unsharp mask or other sharpening (spikes 003a-c, 005b: learned SR and sharpening lower word recall). Learned SR is an optional per-page stage, off by default, applied only when QA-05 shows no legibility loss for that page, else the page falls back to Lanczos; any SR model output is range-guarded
- [ ] **INF-07**: Profile target sizes: `archival` is the largest output, sized to about A4 at 300 dpi (~2480x3508 px per page) so it views well on a 4K screen and covers the other profiles; `ipad` targets iPad Pro 13-inch (2752x2064 class); `kindle` targets Kindle Paperwhite (300 ppi, ~1264x1680 class). Exact device generations confirmed at Phase 3 planning

### Reading (DEC-007)

- [ ] **READ-01**: Each page is read by a local vision model on a loopback Ollama endpoint (default `qwen3.5:9b`, a MOD-04 manifest entry) followed by a diacritic-only dictionary pass (`WeCantSpell.Hunspell`, hr/sr/bs dictionaries plus frequency list; it never changes a word to a non-diacritic variant); the per-page transcript is stored in the `.cbz` as a sidecar text layer and in `qa-report.json`. Without Ollama, a PP-OCRv6 ONNX reader is used and recorded as the fallback
- [ ] **READ-02**: Per-word certainty: the reader reads N augmented copies of each text region (default N=8, spike 007a) and fuses them by alignment; per-word entropy is recorded, unanimous words are marked confident, and a page whose uncertain-word ratio exceeds a threshold TBD at Phase 3 planning is flagged `UncertainReading` for review
- [ ] **READ-03**: Restoration keeps the original lettering pixels by default; no stage replaces lettering with typeset text unless the opt-in reprint look (TRN-08) is chosen

### Model Management

- [ ] **MOD-01**: `models.manifest.json` is loaded and validated against the contract (`id`, `name`, `version`, `task` in `halftone-restore|inpaint|ocr|translation`, SPDX `license`, `downloadUrls` primary+mirror, `sha256`, `sizeBytes`, `tensorContract`); invalid entries are rejected with a clear error
- [ ] **MOD-02**: Downloads go to `<ModelsDirectory>/.downloads/<id>.part`, SHA-256 is verified before an atomic move to `<ModelsDirectory>/<id>/<version>/`, an `.installed.json` receipt is written, and a hash mismatch deletes the partial file and reports an error; mirror fallback is used when the primary fails
- [ ] **MOD-03**: ComicForge-managed models exist only under `ModelsDirectory`; the user can list/inspect required and optional models, see license and hash status, and delete one or all
- [ ] **MOD-04**: The manifest supports tag-based Ollama entries (`runtime: ollama`, tag, no `downloadUrls`/`sha256`); ComicForge never downloads, hash-verifies or deletes Ollama models; the schema test covers this shape (consumed by READ-01 in Phase 3 and by translation in Phase 6)

### Desktop UI (Avalonia, Windows x64 first)

- [ ] **UI-01**: `ComicForge.Desktop` launches on Windows 11 x64 and persists window/session settings
- [ ] **UI-02**: Queue manager: add/remove/reorder items, `BatchSize` numeric input restricted to 1..10, run next batch, pause, resume, cancel, retry failed/flagged items, live per-page and per-batch progress, queue state restored after restart
- [ ] **UI-03**: Basic configuration: output directory and `TempDirectory`; output is `.cbz` only with no format toggle (DEC-001)
- [ ] **UI-04**: The UI is driven by a capability registry so it never exposes a mode or option whose backend is not built (DEC-005); a test asserts unbuilt options (Hybrid, translation, profiles before Phase 3, CoreML) are absent
- [ ] **UI-05**: Model manager and storage controls: choose `ModelsDirectory` (e.g. external SSD), list/download/verify/delete models with license and hash status, select EP (`Auto`/`DirectML`/`CUDA`/`CPU`), select device profile (`archival`/`ipad`/`kindle`)
- [ ] **UI-06**: QA review: per-issue view of flagged pages with reasons from `qa-report.json`, opening `qa-summary.md`, re-queueing flagged items
- [ ] **UI-07**: Mode toggle `DirectRestore` / `HybridComposite` and an optional Italian master path per item, exposed only once Hybrid exists
- [ ] **UI-08**: Translation settings (enable, language pair, glossary path, Ollama connection check and model selection) exposed only once Translate exists; absent Ollama disables translation gracefully
- [ ] **UI-09**: Maintenance: Purge Temp & Cache, Delete Model / Purge All Models, Full App Data Reset with explicit confirmation when `ModelsDirectory` is a custom external path

### Unattended Batch Gate (DEC-006)

- [ ] **BAT-01**: A batch of 10 issues runs unattended from the input list to `.cbz` (HybridComposite for items with an Italian master, DirectRestore otherwise; `ipad` and `kindle` profiles) via CLI and UI, with flagged pages under the agreed threshold (QA-03)
- [ ] **BAT-02**: The user confirms sample output from that batch reads correctly on iPad and Kindle (device or reader-app sign-off recorded)

### HybridComposite

- [ ] **HYB-01**: Panels are segmented on both pages, and pages are paired between the Yugoslavian scan and the Italian master even when page indexes differ (e.g. 008.jpg left/right vs 06b.jpg); ambiguous pairing is flagged instead of guessed
- [ ] **HYB-02**: Panels are matched with ORB/AKAZE features and RANSAC homography, then refined by a dense residual flow field (OpenCV DIS by default, CPU, no model; RoMa-class matchers optional; spike 011: p90 misalignment 0.72 -> 0.28 HR px); inlier ratio, reprojection error and residual misalignment are recorded per panel in `qa-report.json`
- [ ] **HYB-03**: Panels or pages below the alignment thresholds fall back to DirectRestore (per panel or per page), are flagged in the QA report, and never fail the batch
- [ ] **HYB-04**: Strategy 1 (balloon/text extraction and placement): Yugoslavian dialogue/SFX regions are isolated, cleaned and composited onto aligned Italian art
- [ ] **HYB-05**: Strategy 2 groundwork (inpainting): text regions on Italian art are masked and inpainted by a local ONNX model in overlapping tiles, with no smear per MET-03; the typesetter that renders onto it is TRN-05

### Local OCR and Translation

- [ ] **TRN-01**: Translation reads its source text from the READ-01/READ-02 transcript (Latin, Serbian, Croatian and Italian incl. Č Ć Ž Š Đ) per balloon region, with per-word certainty; no separate OCR engine
- [ ] **TRN-02**: Translation runs through `IChatClient` against a loopback Ollama endpoint and/or an in-process ONNX GenAI model, supporting it->hr, it->en, hr/sr->en (DEC-003) selected per run; model choice and selection UX decided at Phase 6 planning
- [ ] **TRN-03**: Model output is strict JSON (`balloon_id`, `source_text`, `translated_text`, `confidence`, `needs_review`); invalid JSON is retried a bounded number of times, then flagged for review without failing the batch
- [ ] **TRN-04**: A project glossary (character names such as Dylan Dog, Groucho, Sibil Browning, recurring terms, idiom notes) is loaded from a user path and enforced; tests assert glossary terms survive translation
- [ ] **TRN-05**: Translated text is typeset inside balloon bounds with line wrapping, automatic font-size step-down to a floor, and an overflow flag when the floor is reached
- [ ] **TRN-06**: Translation is optional per run; with Ollama or a model absent, translation is disabled with a clear reason and non-translation runs are unaffected
- [ ] **TRN-07**: Low-confidence OCR and text overflow are flagged in `qa-report.json` / `qa-summary.md`
- [ ] **TRN-08**: Opt-in "reprint look" (DEC-007): balloons are re-lettered only for words that pass the agreement gate (READ-02), low-agreement balloons are queued for review, and the original page is kept alongside; never a default (spikes 005c, 010: re-lettering prints reader errors and lowers page read-back)

### Windows Release and Clean Uninstall

- [ ] **REL-01**: A Windows x64 release build of Desktop and CLI is produced (self-contained publish) and `dotnet test` passes on it
- [ ] **REL-02**: A Windows installer (Inno Setup or WiX) installs the app; the uninstaller removes program files and offers an explicit checkbox to remove `%LOCALAPPDATA%\ComicForge` (and the default models directory), respecting custom external model paths
- [ ] **REL-03**: Cleanup core, available from the UI and `comicforge cleanup --all`: Purge Temp & Cache (keeps models/config/checkpoints), delete models, Full App Data Reset; an automated test proves no managed data remains afterward and input/output folders are untouched
- [ ] **REL-04**: Documentation covers configuration, directory model and `models.manifest.json`, includes a reproducible sample run using only repo-committed synthetic fixtures, and the repo carries an open-source `LICENSE` (license choice by the user) plus third-party/model license notices

### Cross-Platform Hardening (Deferred - Phase 8, may become v2)

- [ ] **XPL-01 (Deferred)**: OpenCvSharp5 native runtimes and ONNX Runtime verified on net11 for `osx-arm64`, `osx-x64` and `win-arm64` (the spike DEC-002 deferred)
- [ ] **XPL-02 (Deferred)**: Build and `dotnet test` pass on `osx-arm64`, `osx-x64` and `win-arm64` with a `win-x64` regression run
- [ ] **XPL-03 (Deferred)**: CoreML EP on macOS: selectable, `MLComputeUnits` tuned, compiled-model cache, automatic CPU fallback for unsupported ops/dynamic shapes; UI exposes CoreML only after this ships
- [ ] **XPL-04 (Deferred)**: macOS directory defaults (`~/Library/Application Support/ComicForge`, `~/Library/Caches/ComicForge`) implemented and verified; Avalonia Desktop runs on macOS
- [ ] **XPL-05 (Deferred)**: macOS `.app` packaging (self-contained, `/Applications/ComicForge.app`) with `comicforge cleanup --all` and UI reset giving clean removal; `win-arm64` installer variant
- [ ] **XPL-06 (Deferred)**: The reproducible sample run and a DEC-006-style batch pass on each added platform

## Directory Model (proposed; confirm at Phase 1 discuss)

| Directory | User-configurable | Windows x64 default (Phase 1) | macOS default (deferred, XPL-04) |
|-----------|-------------------|-------------------------------|----------------------------------|
| Config root (`config.json`, `logs/`) | No (bootstrap location); `COMICFORGE_HOME` env override | `%LOCALAPPDATA%\ComicForge\` | `~/Library/Application Support/ComicForge/` |
| `StateDirectory` (`checkpoints.db`) | No; follows config root / `COMICFORGE_HOME` | `%LOCALAPPDATA%\ComicForge\state\` | `~/Library/Application Support/ComicForge/state/` |
| `ModelsDirectory` | Yes (`config.json`, UI from Phase 3) | `%LOCALAPPDATA%\ComicForge\models\` | `~/Library/Application Support/ComicForge/models/` |
| `TempDirectory` (`jobs/<jobId>/`; persistent compiled-EP cache decided Phase 3) | Yes (`config.json`, UI from Phase 2) | `%LOCALAPPDATA%\ComicForge\tmp\` | `~/Library/Caches/ComicForge/tmp/` |

Rules: directories must not overlap an input or output folder; custom paths are validated writable at startup; Ollama's own model store is outside this model (MOD-04).

## Quality Metric Proxies (thresholds TBD at the phase's planning step)

| Subjective criterion (source) | Proxy metrics (all on synthetic fixtures with known ground truth) | Req / Phase |
|-------------------------------|--------------------------------------------------------------------|-------------|
| "Preserves dense dialogue legibility" (M1) | SSIM and edge-preservation (Canny/Sobel edge F1 or gradient-magnitude correlation) inside the text mask vs. clean render; median stroke-width ratio via distance transform. OCR character-error-rate delta before/after restore is reported once OCR exists (Phase 6) | MET-01 / 1 |
| Halftone removal and Kindle "no muddy gray" (M2) | Radial-band FFT energy at halftone frequency, output/input ratio; edge preservation; fraction of mid-gray mass in flat regions; small-glyph SSIM for Kindle | MET-02 / 3 |
| "No obvious smear artifacts" (M4) | Masked SSIM/PSNR vs. ground-truth clean art; Laplacian variance inside the inpainted mask / surrounding ring (blur detector); gradient discontinuity along the mask boundary; residual stroke-edge response in the mask | MET-03 / 4 |
| "Fits inside target balloon on standard panels" (M5) | "Standard" = synthetic balloon classes (ellipse, rounded rectangle, caption box) with interior area >= A and aspect ratio in [a, b] (A, a, b TBD); text bbox fully inside the inset balloon interior mask; font size >= floor; overflow-flag recall 100% on over-long text, zero false flags on fitting text; OCR CER delta on lettering fixtures | MET-04 / 6 |
| Spread split, deskew, crop (M1) | Gutter position error (px), skew angle error (degrees), panel-frame containment inside the crop | VIS-02..04 / 1 |

## v2 Requirements

Deferred beyond the current roadmap (Phase 8 items above may also move here).

### Platforms and Runtimes

- **PLAT-01**: Linux desktop target
- **PLAT-02**: Python sidecar (127.0.0.1) for models without a clean ONNX export or that misbehave under ONNX Runtime

### Translation and Output

- **TRN-V2-01**: Additional translation language pairs beyond DEC-003
- **OUT-V2-01**: Optional EPUB hand-off helper (external tool invocation); core stays `.cbz`

## Out of Scope

| Feature | Reason |
|---------|--------|
| `.cbr` output | RAR writing is proprietary/unsupported (DEC-001); `.cbr` is read-only |
| EPUB conversion in core | Use dedicated external tools; ComicForge keeps names/metadata clean |
| Paid cloud APIs / SaaS endpoints | Hard rule: 100% local inference and translation |
| Unbounded runs over 800+ issues | Hard rule: each run is one batch of 1..10 |
| Committing real Dylan Dog scans / Italian masters | Copyright; real scans stay at the git-ignored `COMICFORGE_FIXTURES` path (DEC-004) |
| Windows-only APIs in Core/Vision/Inference | Keeps Phase 8 a verification effort, not a rewrite |
| Cross-platform verification before Windows v1 | User scope decision 2026-12-11; Phase 8 |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| FND-01 | Phase 1 | Pending |
| FND-02 | Phase 1 | Pending |
| FND-03 | Phase 1 | Pending |
| XCUT-01 | Phase 1 | Pending |
| XCUT-02 | Phase 1 | Pending |
| XCUT-03 | Phase 1 | Pending |
| XCUT-04 | Phase 1 | Pending |
| XCUT-05 | Phase 1 | Pending |
| XCUT-06 | Phase 1 | Pending |
| XCUT-07 | Phase 1 | Pending |
| STOR-01 | Phase 1 | Pending |
| STOR-02 | Phase 1 | Pending |
| STOR-03 | Phase 1 | Pending |
| STOR-04 | Phase 1 | Pending |
| ARCH-01 | Phase 1 | Pending |
| ARCH-02 | Phase 1 | Pending |
| ARCH-03 | Phase 1 | Pending |
| VIS-01 | Phase 1 | Pending |
| VIS-02 | Phase 1 | Pending |
| VIS-03 | Phase 1 | Pending |
| VIS-04 | Phase 1 | Pending |
| VIS-05 | Phase 1 | Pending |
| VIS-06 | Phase 1 | Pending |
| QUE-01 | Phase 1 | Pending |
| QUE-02 | Phase 1 | Pending |
| QUE-03 | Phase 1 | Pending |
| QUE-04 | Phase 1 | Pending |
| CLI-01 | Phase 1 | Pending |
| QA-01 | Phase 1 | Pending |
| QA-02 | Phase 1 | Pending |
| MET-01 | Phase 1 | Pending |
| UI-01 | Phase 2 | Pending |
| UI-02 | Phase 2 | Pending |
| UI-03 | Phase 2 | Pending |
| UI-04 | Phase 2 | Pending |
| INF-01 | Phase 3 | Pending |
| INF-02 | Phase 3 | Pending |
| INF-03 | Phase 3 | Pending |
| INF-04 | Phase 3 | Pending |
| INF-05 | Phase 3 | Pending |
| INF-06 | Phase 3 | Pending |
| INF-07 | Phase 3 | Pending |
| QA-05 | Phase 3 | Pending |
| READ-01 | Phase 3 | Pending |
| READ-02 | Phase 3 | Pending |
| READ-03 | Phase 3 | Pending |
| MOD-01 | Phase 3 | Pending |
| MOD-02 | Phase 3 | Pending |
| MOD-03 | Phase 3 | Pending |
| MOD-04 | Phase 3 | Pending |
| UI-05 | Phase 3 | Pending |
| MET-02 | Phase 3 | Pending |
| HYB-01 | Phase 4 | Pending |
| HYB-02 | Phase 4 | Pending |
| HYB-03 | Phase 4 | Pending |
| HYB-04 | Phase 4 | Pending |
| HYB-05 | Phase 4 | Pending |
| MET-03 | Phase 4 | Pending |
| UI-07 | Phase 4 | Pending |
| QA-03 | Phase 5 | Pending |
| QA-04 | Phase 5 | Pending |
| UI-06 | Phase 5 | Pending |
| BAT-01 | Phase 5 | Pending |
| BAT-02 | Phase 5 | Pending |
| TRN-01 | Phase 6 | Pending |
| TRN-02 | Phase 6 | Pending |
| TRN-03 | Phase 6 | Pending |
| TRN-04 | Phase 6 | Pending |
| TRN-05 | Phase 6 | Pending |
| TRN-06 | Phase 6 | Pending |
| TRN-07 | Phase 6 | Pending |
| TRN-08 | Phase 6 | Pending |
| MET-04 | Phase 6 | Pending |
| UI-08 | Phase 6 | Pending |
| REL-01 | Phase 7 | Pending |
| REL-02 | Phase 7 | Pending |
| REL-03 | Phase 7 | Pending |
| REL-04 | Phase 7 | Pending |
| UI-09 | Phase 7 | Pending |
| XPL-01 | Phase 8 | Deferred |
| XPL-02 | Phase 8 | Deferred |
| XPL-03 | Phase 8 | Deferred |
| XPL-04 | Phase 8 | Deferred |
| XPL-05 | Phase 8 | Deferred |
| XPL-06 | Phase 8 | Deferred |

**Coverage:**
- v1 requirements: 85 total (79 active in Phases 1-7, 6 deferred in Phase 8)
- Mapped to phases: 85
- Unmapped: 0

### Source intel to requirement IDs

| Intel requirement | Covered by |
|-------------------|------------|
| REQ-input-list-batch-ingestion (F1) | QUE-01..04, XCUT-01, ARCH-01, VIS-01..04 |
| REQ-direct-restore (F2) | VIS-05, VIS-06, INF-04..07, QA-05 |
| REQ-hybrid-composite (F3) | HYB-01..05 |
| REQ-local-ocr-translation (F4) | TRN-01..07 |
| REQ-output-packaging-qa (F5) | ARCH-02, ARCH-03, QA-01 |
| REQ-desktop-ui-storage (F6) | UI-01..09, STOR-01..04, MOD-03, REL-03 |
| REQ-m1 | XCUT-01, STOR-03, ARCH-01..03, VIS-01..05, MET-01 |
| REQ-m2 | MOD-01, MOD-02, INF-01..05, MET-02 |
| REQ-m3 | UI-01..09 (Windows x64; macOS: XPL-04) |
| REQ-m4 | HYB-01..05, MET-03 |
| REQ-m5 | TRN-01..07, MET-04 |
| REQ-m6 | REL-01..04 (Windows x64); cross-arch parts: XPL-01..06 (Deferred) |

---
*Requirements defined: 2026-12-11*
*Last updated: 2026-12-13 after spike review: DEC-007..010 applied (READ-01..03 and TRN-08 added; INF-06, QA-05, HYB-02, TRN-01, BAT-01 rewritten; HybridComposite is Phase 4, the unattended gate Phase 5)*
