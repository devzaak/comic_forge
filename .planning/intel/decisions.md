# Decisions

No ADR-classified documents exist in the ingest set (0 of 8 docs). The decisions below were made by the user on 2026-12-11 while resolving ingest warnings, and are LOCKED.

## DEC-001: Output archive format is .cbz only (LOCKED)
- Read `.cbr` and `.cbz` (and loose page folders) via SharpCompress; write `.cbz` only.
- Rationale: RAR writing is proprietary and unsupported by SharpCompress; every comic reader accepts `.cbz`.
- Effect: Reword M1 ("outputs valid .cbz with ComicInfo.xml") and M3 (no .cbr output format option) exit criteria; drop the `.cbz`/`.cbr` output toggle from F5/F6 and the CLI `--format` option (or accept only `cbz`).

## DEC-002: Stack pin is net11.0 + OpenCvSharp5 (LOCKED)
- Single target framework `net11.0`; OpenCvSharp5 with its `OpenCvSharp5.runtime.*` native packages.
- Prerequisite: .NET 11 SDK must be installed (the dev machine had only SDK 10.0.405 at decision time).
- Platform focus (user, 2026-12-11): Windows x64 only for now. No early cross-platform/cross-arch spike. macOS and arm64 verification is deferred to a late phase (release/hardening); keep code portable but do not gate earlier phases on other platforms.
- Early check stays Windows-only: OpenCvSharp5 `win-x64` runtime and ONNX Runtime (DirectML/CUDA/CPU) work on net11.

## DEC-003: Translation language pairs (LOCKED at pair level; details deferred to Phase 6)
- Italian -> Croatian
- Italian -> English
- Croatian/Serbian -> English
- Exact model choice, glossary content and per-run selection UX are decided when Phase 6 is planned.

## DEC-004: Fixture policy is synthetic in-repo + real scans local-only (LOCKED)
- Commit generated or public-domain test pages (halftone, spreads, skew, dense text) so CI and the M6 reproducible sample run work anywhere.
- Real Dylan Dog scans and Italian masters stay out of the repo at a git-ignored local path (e.g. `COMICFORGE_FIXTURES` env var); tests that need them skip when absent.

## DEC-005: Phase order is "thin UI early" (LOCKED)
- A minimal Avalonia queue/config UI lands early (right after the core engine is usable), then grows alongside each later phase: model manager with ONNX, mode toggle with Hybrid, translation settings with Translate, and cleanup/uninstall with release.
- UI never exposes a mode or option whose backend is not built yet.

## DEC-006: v1 success metric (LOCKED)
- A batch of 10 issues runs unattended from the input list to `.cbz`, with flagged pages in `qa-report.json` under an agreed threshold (set during Phase 1/4 planning), and the output is readable on iPad and Kindle device profiles.
