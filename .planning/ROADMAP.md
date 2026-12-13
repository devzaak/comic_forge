# Roadmap: ComicForge

## Overview

ComicForge goes from an empty repo to a Windows x64 v1 that restores a batch of 10 vintage comic issues unattended into `.cbz` files readable on iPad and Kindle (DEC-006). Phase 1 builds the core engine (stack check, storage model, archives, geometry, bounded queue, CLI). Phase 2 puts a thin Avalonia UI on it (DEC-005). Phase 3 adds the Lanczos upscale, the local reading stage and legibility gate, model management and device profiles. Phase 4 adds HybridComposite (Italian art under the Yugoslavian lettering), and Phase 5 proves the unattended 10-issue gate over both modes with QA triage (DEC-010). Phase 6 adds local translation. Phase 7 delivers the Windows release, installer and clean uninstall. Phase 8 (macOS, win-arm64, CoreML) is deferred by user scope decision and may move to v2; code stays portable so it is verification work, not a rewrite.

Locked decisions DEC-001..DEC-006 are in `.planning/PROJECT.md`. Granularity: no `config.json` existed, so `standard` was assumed; seven active phases plus one deferred phase is above the 4-6 baseline because DEC-005 forces the UI into its own early phase and DEC-006 needs a dedicated gate phase. If fewer phases are wanted, the first fold candidate is Phase 5 into Phase 4.

## Cross-Cutting Constraints (apply to every phase)

Established in Phase 1 (XCUT-01..07, FND-03) with automated checks that cover later stages automatically. Every phase must keep them true:

- `BatchSize` stays within `1..10` everywhere it can be set; no unbounded runs
- Every public pipeline stage takes a `CancellationToken` and exposes deterministic QA metrics
- No paid cloud/SaaS calls; no network during pipeline execution; chat endpoints loopback or in-process
- Raw inputs never modified; outputs staged and atomically renamed; `.cbz` is the only output
- Models only under `ModelsDirectory`, temp only under `TempDirectory`
- Core/Vision/Inference contain no Windows-only APIs
- Every behavior change ships with an automated test or fixture verification; real-scan tests skip without `COMICFORGE_FIXTURES`
- The UI never exposes a mode or option whose backend is not built

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [ ] **Phase 1: Core Engine** - Stack check, storage model, archive I/O, geometry, DirectRestore baseline, bounded resumable queue, CLI `restore`, QA report
- [ ] **Phase 2: Thin Desktop UI** - Minimal Avalonia queue/config UI over the Phase 1 engine, exposing only built capabilities
- [ ] **Phase 3: Upscale, Reading, Models & Device Profiles** - Lanczos per-page upscale (learned SR optional, gated), local VLM reading + dictionary, legibility gate, EP selection, verified model downloads, archival/ipad/kindle profiles, model manager UI
- [ ] **Phase 4: HybridComposite** - Page pairing and panel matching against Italian masters, homography + dense flow alignment, fallback, text compositing, ONNX inpainting, mode toggle
- [ ] **Phase 5: Unattended Batch & QA Triage** - 10-issue unattended run over both modes, flagged-page threshold, QA review UI, device readability sign-off
- [ ] **Phase 6: Local OCR & Translation** - OCR, local translation (it->hr, it->en, hr/sr->en), glossary, JSON contract, typesetting, translation settings UI
- [ ] **Phase 7: Windows Release & Clean Uninstall** - Windows x64 release build, installer/uninstaller, in-app cleanup, docs, reproducible sample run
- [ ] **Phase 8: Cross-Platform Hardening (Deferred)** - macOS arm64/x64, win-arm64, CoreML EP, macOS packaging and cleanup; may become v2

## Phase Details

### Phase 1: Core Engine
**Goal**: A user can run a bounded batch from an input list through the CLI and get valid `.cbz` files restored to a DirectRestore baseline, with a recorded Windows x64 stack check, safe storage, a resumable queue and QA flags.
**Depends on**: Nothing (first phase)
**Requirements**: FND-01, FND-02, FND-03, XCUT-01, XCUT-02, XCUT-03, XCUT-04, XCUT-05, XCUT-06, XCUT-07, STOR-01, STOR-02, STOR-03, STOR-04, ARCH-01, ARCH-02, ARCH-03, VIS-01, VIS-02, VIS-03, VIS-04, VIS-05, VIS-06, QUE-01, QUE-02, QUE-03, QUE-04, CLI-01, QA-01, QA-02, MET-01
**Success Criteria** (what must be TRUE):
  1. A committed stack-check report shows, on Windows x64 with net11.0, that the OpenCvSharp5 `win-x64` runtime runs image read/rotate and ORB/AKAZE + homography, and that ONNX Runtime runs a trivial model on CPU (plus DirectML/CUDA where hardware exists, unavailable EPs recorded not failed), including how the DirectML and CUDA packages coexist; any blocking failure was escalated to the user.
  2. Running `restore --input-list list.json --batch-size 5 --out out --format cbz` over synthetic items (a `.cbz`, a `.cbr` and a loose folder) yields one valid `.cbz` per item (pages in reading order, `ComicInfo.xml` present, opens in a standard reader) while the input files stay byte-identical; `--batch-size 0`, `--batch-size 11` and `--format cbr` are rejected with clear errors; a 12-item list processes only one bounded batch per invocation.
  3. On synthetic fixtures, spreads split into left/right pages in the right reading order, skewed pages are straightened, borders are cropped without clipping outer panel frames, uneven lighting is flattened, and dense-text pages meet the legibility proxy (SSIM/edge preservation, thresholds fixed at planning); ambiguous spreads show up as flags in `qa-report.json` and `qa-summary.md`.
  4. After a completed, cancelled (Ctrl+C) or failed run the `TempDirectory` holds no job leftovers and orphans from a prior crash are swept at next start; killing a run mid-batch and re-running resumes without reprocessing `Completed` items; a failing item is reported `Failed` and the other items still finish.
  5. `dotnet test ComicForge.sln` passes offline on a clean checkout with `COMICFORGE_FIXTURES` unset (real-scan tests skipped), and architecture checks fail the build when a public stage lacks a `CancellationToken`, or Core/Vision/Inference use a Windows-only API.
**Plans**: TBD

### Phase 2: Thin Desktop UI
**Goal**: A user can manage the input list and run batches from a minimal Avalonia window on Windows, with the UI showing only what the backend can actually do.
**Depends on**: Phase 1
**Requirements**: UI-01, UI-02, UI-03, UI-04
**Success Criteria** (what must be TRUE):
  1. User launches `ComicForge.Desktop` on Windows 11 x64, adds, removes and reorders input items, and sets `BatchSize` in a numeric input that rejects values outside 1..10.
  2. User picks the output directory (and `TempDirectory`), clicks Run next batch, sees live per-page and per-batch progress, can pause, resume and cancel, and the resulting `.cbz` files match what the CLI produces for the same inputs and config.
  3. Failed and flagged items show their state and reason and can be retried from the UI; closing and reopening the app restores the queue and item states.
  4. The window offers only DirectRestore and `.cbz` output: no Hybrid, translation, device-profile, CoreML or format controls appear, enforced by a capability-registry test.
**Plans**: TBD
**UI hint**: yes

### Phase 3: Upscale, Reading, Models & Device Profiles
**Goal**: Pages are upscaled to distinct archival, iPad and Kindle outputs without losing legibility, every page gets a local transcript with per-word certainty that drives the legibility gate, and models come from verified downloads.
**Depends on**: Phase 1, Phase 2
**Requirements**: INF-01, INF-02, INF-03, INF-04, INF-05, INF-06, INF-07, QA-05, READ-01, READ-02, READ-03, MOD-01, MOD-02, MOD-03, MOD-04, UI-05, MET-02
**Success Criteria** (what must be TRUE):
  1. User downloads a model from the manager (UI and CLI); it lands in `<ModelsDirectory>/<id>/<version>/` with an `.installed.json` receipt, a wrong-hash download is rejected and removed, and the user can move `ModelsDirectory` (e.g. to an external drive), see each model's SPDX license and delete one or all models.
  2. Each page is upscaled with Lanczos to its profile target with the factor chosen per page and no sharpening; an optional learned-SR stage, off by default, applies to a page only when QA-05 shows no word loss, else that page falls back to Lanczos. Halftone removal is secondary and optional. A very large page runs in overlapping tiles with bounded peak memory and no visible seams (thresholds fixed at planning).
  2a. Every page gets a transcript from the local reader (Ollama VLM + diacritic-only dictionary, PP-OCRv6 fallback without Ollama) stored in the `.cbz` and `qa-report.json`, with per-word certainty from augmented reads; on the hand-transcribed GT pages word recall and diacritic recall meet the thresholds fixed at planning, and pages with too many uncertain words or a raw-vs-restored word loss are flagged.
  3. Execution provider `Auto` picks the best available of DirectML, CUDA and CPU and falls back to CPU automatically with the fallback recorded in diagnostics; the user can force an EP in the UI, and CoreML is not offered.
  4. User selects `archival`, `ipad` or `kindle` and gets three distinct outputs: iPad keeps subtle grays, Kindle avoids muddy gray blocks and keeps small Serbian/Croatian/Italian glyphs, archival preserves detail with minimal clipping.
  5. A tag-based Ollama manifest entry validates without `downloadUrls`/`sha256`, while any non-Ollama entry missing them is rejected.
**Plans**: TBD
**UI hint**: yes

### Phase 4: HybridComposite
**Goal**: A user can restore a Yugoslavian scan against its Italian master, getting aligned clean art with Yugoslavian text composited, and unreliable alignments fall back safely.
**Depends on**: Phase 3
**Requirements**: HYB-01, HYB-02, HYB-03, HYB-04, HYB-05, MET-03, UI-07
**Success Criteria** (what must be TRUE):
  1. User adds an Italian master path per item (the field exists only now), switches the mode to HybridComposite and gets a `.cbz` where matched panels use Italian art with the Yugoslavian dialogue/SFX composited on top.
  2. Each matched panel is aligned by homography plus a dense residual flow (OpenCV DIS default) and records inlier ratio, reprojection error and residual misalignment in `qa-report.json`; a mismatched or cropped panel falls back to DirectRestore for that panel or page, is flagged, and the batch still completes.
  3. On fixtures with differing page indexes between scan and master, pages are paired correctly, and ambiguous pairs are flagged rather than guessed.
  4. ONNX inpainting removes text from Italian art on synthetic fixtures with smear proxies within the MET-03 thresholds fixed at planning.
**Plans**: TBD
**UI hint**: yes

### Phase 5: Unattended Batch & QA Triage
**Goal**: The DEC-006 gate holds over both modes (HybridComposite where an Italian master exists, DirectRestore otherwise): 10 issues run unattended to `.cbz` with flagged pages under an agreed threshold, readable on iPad and Kindle.
**Depends on**: Phase 4
**Requirements**: QA-03, QA-04, UI-06, BAT-01, BAT-02
**Success Criteria** (what must be TRUE):
  1. User runs a batch of 10 issues (their own scans at the `COMICFORGE_FIXTURES` path) from the input list to `.cbz`, with `ipad` and `kindle` profiles, via CLI and UI, with no intervention; a failing item does not stop the others.
  2. Every issue has `qa-report.json` and `qa-summary.md`; an issue is marked `Flagged` when its flagged-page ratio exceeds the configured threshold, and the agreed v1 threshold value is recorded in docs and the default config, with the 10-issue run under it.
  3. The UI lists an issue's flagged pages with reasons, opens its QA summary and re-queues flagged items.
  4. Each batch records timing, peak memory and failure/fallback rate, and the before/after comparison of any threshold tuning is logged in `docs/05-progression-and-refinement.md`.
  5. The user signs off that sample pages from the batch read correctly on iPad and Kindle (device or reader app).
**Plans**: TBD
**UI hint**: yes

### Phase 6: Local OCR & Translation
**Goal**: A user can optionally translate comic lettering locally between the DEC-003 pairs and get translated text typeset inside balloons.
**Depends on**: Phase 3, Phase 4
**Requirements**: TRN-01, TRN-02, TRN-03, TRN-04, TRN-05, TRN-06, TRN-07, TRN-08, MET-04, UI-08
**Success Criteria** (what must be TRUE):
  1. User enables translation, picks a pair (it->hr, it->en or hr/sr->en) and a glossary file, and the run outputs a `.cbz` with translated text typeset inside balloons on inpainted art.
  2. OCR reads Č Ć Ž Š Đ and Italian text on synthetic lettering fixtures within the MET-04 error threshold, and low-confidence regions appear in `qa-report.json`.
  3. Model output validates against the five-field JSON contract and keeps glossary terms (Dylan Dog, Groucho, Sibil Browning) intact; invalid JSON is retried a bounded number of times, then flagged without failing the batch.
  4. Text that does not fit steps its font size down to the floor and, if it still overflows, is flagged as overflow in the QA report; balloons of the declared standard classes always fit.
  5. With Ollama or the model absent, the translation controls show why they are unavailable and non-translation runs are unaffected; a non-loopback endpoint is rejected.
  6. The opt-in reprint look re-letters only gate-verified words, queues low-agreement balloons for review and keeps the original page; it is never on by default.
**Plans**: TBD
**UI hint**: yes

### Phase 7: Windows Release & Clean Uninstall
**Goal**: A Windows x64 user can install ComicForge, run the DEC-006 batch, and remove everything it created without touching their comics.
**Depends on**: Phase 6
**Requirements**: REL-01, REL-02, REL-03, REL-04, UI-09
**Success Criteria** (what must be TRUE):
  1. A Windows x64 release build of Desktop and CLI is produced, `dotnet test` passes on it, and the installed app launches.
  2. The Windows uninstaller removes program files and, via an explicit checkbox, `%LOCALAPPDATA%\ComicForge`; a custom external `ModelsDirectory` is only removed after explicit confirmation.
  3. In-app Maintenance and `comicforge cleanup --all` offer Purge Temp & Cache (keeps models, config, checkpoints), delete models and Full App Data Reset; an automated check shows no managed data remains afterward and input and output folders are byte-untouched.
  4. A fresh Windows x64 checkout follows the docs (configuration, directory model, `models.manifest.json`) and reproduces a sample run from repo-committed synthetic fixtures only; the repo has a `LICENSE` and third-party/model license notices.
  5. Re-running the DEC-006 gate on the installed release build (10 issues unattended to `.cbz`, flagged pages under the agreed threshold, readable on iPad and Kindle) passes.
**Plans**: TBD
**UI hint**: yes

### Phase 8: Cross-Platform Hardening (Deferred)
**Goal**: ComicForge builds, tests and runs on macOS (arm64, x64) and Windows arm64 with CoreML acceleration and clean macOS packaging. Deferred by user decision (2026-12-11); may be re-scoped to v2.
**Depends on**: Phase 7
**Requirements**: XPL-01, XPL-02, XPL-03, XPL-04, XPL-05, XPL-06
**Success Criteria** (what must be TRUE):
  1. OpenCvSharp5 native runtimes and ONNX Runtime are verified on net11 for `osx-arm64`, `osx-x64` and `win-arm64`, and `dotnet test` passes on each plus a `win-x64` regression run.
  2. On macOS the CoreML EP is selectable, falls back to CPU for unsupported ops or dynamic shapes, and the UI offers CoreML only on macOS builds that ship it.
  3. macOS uses `~/Library/Application Support/ComicForge` and `~/Library/Caches/ComicForge`; the `.app` bundle plus `comicforge cleanup --all` and the UI reset remove all managed data, and a `win-arm64` installer variant exists.
  4. The reproducible sample run and a DEC-006-style batch pass on each added platform.
**Plans**: TBD
**UI hint**: yes

## Progress

**Execution Order:**
Phases execute in numeric order: 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 (Phase 8 deferred)

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Core Engine | 0/TBD | Not started | - |
| 2. Thin Desktop UI | 0/TBD | Not started | - |
| 3. Upscale, Reading, Models & Device Profiles | 0/TBD | Not started | - |
| 4. HybridComposite | 0/TBD | Not started | - |
| 5. Unattended Batch & QA Triage | 0/TBD | Not started | - |
| 6. Local OCR & Translation | 0/TBD | Not started | - |
| 7. Windows Release & Clean Uninstall | 0/TBD | Not started | - |
| 8. Cross-Platform Hardening | 0/TBD | Deferred | - |
