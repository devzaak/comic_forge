# ComicForge

## What This Is

ComicForge is an open-source, 100% local .NET desktop (Avalonia) + CLI application that restores vintage comic scans (starting with 800+ Dylan Dog issues, Yugoslavian newsprint scans vs. Italian digital masters) into clean `.cbz` files calibrated for iPad and E-Ink Kindle, and optionally translates the lettering locally. It processes an explicit input list in bounded batches of 1..10 issues, using OpenCV geometry, ONNX Runtime models, local OCR and a local LLM. Built for one developer-user on a Windows x64 machine; other platforms follow later.

## Core Value

A batch of up to 10 vintage comic issues restores unattended, entirely on the user's machine, into `.cbz` files readable on iPad and Kindle, with every doubtful page flagged in `qa-report.json` instead of silently wrong.

## Requirements

### Validated

(None yet - ship to validate)

### Active

Full list with IDs, acceptance wording and traceability: `.planning/REQUIREMENTS.md`. Summary of v1 scope (Windows x64, Phases 1-7):

- [ ] Input-list batch runner (BatchSize 1..10), resumable queue, CLI `restore` (Phase 1)
- [ ] `.cbz`/`.cbr`/folder ingestion (streaming), `.cbz`-only output with `ComicInfo.xml` (Phase 1)
- [ ] Geometry: spread detection/split, deskew, safe crop, background normalization (Phase 1)
- [ ] Storage model, temp isolation, clean lifecycle; QA report + deterministic metrics (Phase 1)
- [ ] Thin Avalonia queue/config UI that only exposes built capabilities (Phase 2)
- [ ] ONNX halftone restoration, tiling, EP selection (DirectML/CUDA/CPU), model manifest + SHA-256 downloads, device profiles archival/ipad/kindle (Phase 3)
- [ ] Unattended 10-issue batch with QA triage, flagged-page threshold, iPad/Kindle readability (Phase 4)
- [ ] HybridComposite: panel matching, homography, fallback, text compositing, inpainting (Phase 5)
- [ ] Local OCR, local translation (it->hr, it->en, hr/sr->en), glossary, typesetting (Phase 6)
- [ ] Windows release, installer/uninstaller, in-app cleanup, docs, reproducible sample run (Phase 7)

Deferred (kept, not deleted; Phase 8, may become v2): macOS (osx-arm64, osx-x64) and win-arm64 verification, CoreML EP, macOS defaults/packaging/cleanup.

### Out of Scope

- `.cbr` output - RAR writing is proprietary and unsupported by SharpCompress (DEC-001); `.cbr` stays read-only input
- EPUB conversion - left to dedicated external tools; ComicForge only keeps naming/metadata clean for them
- Paid cloud APIs / external SaaS inference or translation - hard rule, everything runs locally
- Unbounded runs over 800+ issues - hard rule, every run is one bounded batch (1..10)
- Committing real Dylan Dog scans or Italian masters to the repo - copyright; real scans live at a git-ignored local path (DEC-004)
- Python sidecar - pure .NET baseline; only revisit if a required model cannot run under ONNX Runtime (contingency, v2)
- Linux desktop - not a target platform for v1
- macOS and win-arm64 verification before Windows v1 ships - deferred to Phase 8 (user scope decision 2026-12-11); code stays portable
- Translation pairs beyond DEC-003 - v2

## Context

- Source docs ingested into `.planning/intel/` (8 docs: 2 SPEC, 2 PRD, 4 DOC; 0 ADR). Full specs stay in `docs/01..08`; read on demand per CLAUDE.md.
- Planned projects: `ComicForge.Core` (queue, checkpoints, storage, QA, `.cbz` writer), `ComicForge.Vision` (OpenCvSharp5 geometry, panels, homography), `ComicForge.Inference` (ONNX Runtime, tiling, profiles, OCR, `IChatClient` translation), `ComicForge.Cli`, `ComicForge.Desktop` (Avalonia).
- Baseline experiment (docs/05, 2026-12-10): cloud generative tools garble dense lettering or trip safety filters on Dylan Dog horror pages, which confirmed the local CV + ONNX pipeline.
- Page indexes differ between Yugoslavian scans and Italian digital pages (008.jpg left/right vs 06b.jpg), so Hybrid needs explicit page pairing.
- Dev machine: Windows 11 x64, `dotnet --version` 11.0.101 (SDK 10.0.405 also installed).
- No `config.json` existed at roadmap time: granularity treated as `standard`, phase IDs `sequential`.

## Constraints

- **Tech stack**: single TFM `net11.0`, OpenCvSharp5 + `OpenCvSharp5.runtime.*`, SharpCompress, Microsoft.ML.OnnxRuntime, Avalonia, `Microsoft.Extensions.AI` - locked by DEC-002
- **Platform**: Windows x64 only until Phase 8; Core/Vision/Inference stay portable (no Windows-only APIs, no `net11.0-windows` TFM) so Phase 8 is verification, not a rewrite
- **Local-only**: no paid cloud/SaaS calls; pipeline makes no network calls; only user-initiated model download may touch the network; chat endpoints must be loopback or in-process
- **Batch bound**: `1 <= BatchSize <= 10` enforced in domain (`ArgumentOutOfRangeException`), CLI, config and UI
- **Input safety**: raw inputs never overwritten; outputs staged then atomically renamed
- **Storage**: downloaded models only under `ModelsDirectory`; temp/tile/staging only under `TempDirectory`; clean uninstall leaves no orphans and never touches comic input/output folders
- **Contracts**: every public pipeline stage takes a `CancellationToken` and exposes deterministic diagnostic/QA metrics
- **Verification**: every behavior change to vision/inference/translation/UI/archives/storage ships with an automated test or fixture-based verification command (`dotnet test ComicForge.sln`)
- **Concurrency**: `MaxConcurrentInference` default 1 on machines with <=16 GB RAM/VRAM; `InferenceSession` reused across pages
- **Model manifest**: `models.manifest.json` entries need `id`, `name`, `version`, `task`, SPDX `license`, `downloadUrls`, `sha256`, `sizeBytes`, `tensorContract`; Ollama (tag-based) entries are exempt from `downloadUrls`/`sha256`

## Key Decisions

<decisions>
<!-- LOCKED by the user on 2026-12-11. Do not reopen without explicit user instruction. -->

<decision id="DEC-001" status="locked">
Output archive format is `.cbz` only. Read `.cbr` and `.cbz` (and loose page folders) via SharpCompress; write `.cbz` only.
Rationale: RAR writing is proprietary and unsupported by SharpCompress; every comic reader accepts `.cbz`.
Effect: every requirement or exit criterion that said ".cbz/.cbr output" now says `.cbz` output, with `.cbr` read-only. No `.cbz`/`.cbr` toggle in UI or docs; the CLI `--format` option accepts only `cbz` (default `cbz`).
</decision>

<decision id="DEC-002" status="locked">
Stack pin: single target framework `net11.0`; OpenCvSharp5 with its `OpenCvSharp5.runtime.*` native packages.
Prerequisite: .NET 11 SDK installed (met: 11.0.101 present on the dev machine, 2026-12-11).
Platform focus (user, 2026-12-11): Windows x64 only for now. No early cross-platform/cross-arch spike. macOS and arm64 verification is deferred to a late phase (Phase 8); keep code portable but do not gate earlier phases on other platforms.
Early check stays Windows-only: OpenCvSharp5 `win-x64` runtime and ONNX Runtime (DirectML/CUDA/CPU) work on net11.
</decision>

<decision id="DEC-003" status="locked">
Translation language pairs (locked at pair level): Italian -> Croatian; Italian -> English; Croatian/Serbian -> English.
Exact model choice, glossary content and per-run selection UX are decided when Phase 6 is planned.
</decision>

<decision id="DEC-004" status="locked">
Fixture policy: commit generated or public-domain test pages (halftone, spreads, skew, dense text) so CI and the reproducible sample run work anywhere. Real Dylan Dog scans and Italian masters stay out of the repo at a git-ignored local path (default `fixtures-local/`) referenced by the `COMICFORGE_FIXTURES` env var; tests that need them skip when it is absent. Short text-only samples taken from real scans may be committed: words, letters or phrases, as text or as crops that show only the lettering (no art), at most a few sentences in total, so they read clearly as samples (user clarification 2026-12-13).
</decision>

<decision id="DEC-005" status="locked">
Phase order is "thin UI early". A minimal Avalonia queue/config UI lands right after the core engine is usable (Phase 2), then grows with each later phase: model manager with ONNX (3), QA review (4), mode toggle with Hybrid (5), translation settings with Translate (6), cleanup/uninstall with release (7). The UI never exposes a mode or option whose backend is not built yet.
</decision>

<decision id="DEC-006" status="locked">
v1 success metric: a batch of 10 issues runs unattended from the input list to `.cbz`, with flagged pages in `qa-report.json` under an agreed threshold (set during Phase 1/4 planning), and the output is readable on iPad and Kindle device profiles.
</decision>

<!-- LOCKED by the user on 2026-12-13 after the spike review (.planning/spikes/FINDINGS.md). -->

<decision id="DEC-007" status="locked">
Reading stage early: a local reading stage (vision model on loopback Ollama plus a diacritic-only dictionary, ~87% word recall on the HR scans, spike 005a) with per-word certainty from augmented reads (spike 007a) lands in Phase 3 (READ-01..03). Restoration keeps the original lettering pixels by default. Re-lettering is an opt-in "reprint look" and the core of Phase 6 translation lettering (TRN-08), never a default (spikes 005c, 010).
</decision>

<decision id="DEC-008" status="locked">
Upscale default is Lanczos (or linear) to each profile's target size, factor chosen per page, no sharpening (spikes 003a-c, 005b). Learned SR is an optional per-page stage, off by default, applied only when QA-05 shows no legibility loss, with a Lanczos fallback (INF-06).
</decision>

<decision id="DEC-009" status="locked">
QA-05 legibility gate: at run time a word-level diff of the reader's raw vs restored page reading flags `LegibilityRegression` (PP-OCRv6 fallback without Ollama); OCR confidence and character count are not used (spike 002). In development, word and diacritic recall against git-ignored hand-transcribed GT pages are the quality metric.
</decision>

<decision id="DEC-010" status="locked">
HybridComposite moves to Phase 4, right after Phase 3; the unattended 10-issue gate (DEC-006) moves to Phase 5 and covers both modes (HybridComposite where an Italian master exists, DirectRestore otherwise). Alignment follows spike 011: per-panel homography plus a dense residual flow, OpenCV DIS by default (HYB-02).
</decision>

</decisions>

Proposed (not locked; confirm at the named phase's discuss/plan step):

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Directory model: `ModelsDirectory` and `TempDirectory` user-configurable; `StateDirectory` (config, `checkpoints.db`, logs) fixed per-OS, overridable only via `COMICFORGE_HOME` env (tests/portable). Windows defaults under `%LOCALAPPDATA%\ComicForge\`; macOS defaults deferred to Phase 8. Table in REQUIREMENTS.md (STOR-01) | Models are large (external SSD use case) and temp tiles are heavy I/O, so both move; state is small and holds the bootstrap `config.json`, so moving it risks lost queue state | Pending - confirm Phase 1 |
| Ollama models are exempt from `downloadUrls`+`sha256`; manifest uses a tag-based shape; ComicForge never downloads, verifies by hash or deletes them; the Ollama endpoint must be loopback | Ollama pulls by tag into its own store, outside `ModelsDirectory` (a documented carve-out to the models-under-`ModelsDirectory` rule, which covers ComicForge-managed downloads) | Pending - schema Phase 3, use Phase 6 |
| Subjective exit criteria get measurable proxies (SSIM, edge-F1, halftone spectral residual, Laplacian-variance ratio, OCR CER delta, balloon containment); thresholds TBD at each phase's planning | CLAUDE.md requires deterministic QA metrics and automated checks | Pending - REQUIREMENTS.md "Quality Metric Proxies" |
| Phase 4 ships the inpainting engine and Strategy 1 (text extraction + placement); the typesetter that renders text onto inpainted art ships in Phase 6 with OCR/translation | Typeset text needs OCR/translation as its source; no earlier phase can produce it | Pending |
| DirectML and CUDA execution providers: resolve how both ship (the ORT DirectML and GPU packages carry the same native library name) during the Phase 1 check | Avoids a Phase 3 surprise | Pending - Phase 1 check |
| Phase 8 (Cross-Platform Hardening) kept in the roadmap as Deferred; may be re-scoped to v2 | User scope decision 2026-12-11 | Pending |
| Cross-cutting rules (batch bound, cancellation, QA metrics, local-only, input safety, portability, test gate) are established in Phase 1 with architecture tests that cover later stages automatically | One owner phase, enforced everywhere afterward | Pending |

---
*Last updated: 2026-12-11 after roadmap creation (Windows x64 scope change applied)*
