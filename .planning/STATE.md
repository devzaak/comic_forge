---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: planning
stopped_at: context exhaustion at 75% (2026-12-13)
last_updated: "2026-12-13T14:18:01.723Z"
last_activity: 2026-12-13 - Spike decisions DEC-007..010 applied to REQUIREMENTS and ROADMAP (Phases 4/5 swapped)
progress:
  percent: 0
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-12-11)

**Core value:** A batch of up to 10 vintage comic issues restores unattended, entirely locally, into `.cbz` files readable on iPad and Kindle, with doubtful pages flagged in `qa-report.json`.
**Current focus:** Phase 1 - Core Engine

## Current Position

Phase: 1 of 8 (Core Engine); Phase 8 is deferred, so 7 active phases
Plan: 0 of TBD in current phase
Status: Ready to plan
Last activity: 2026-12-13 - Spike decisions DEC-007..010 applied to REQUIREMENTS and ROADMAP (Phases 4/5 swapped)

Progress: [░░░░░░░░░░] 0%

## Performance Metrics

**Velocity:**

- Total plans completed: 0
- Average duration: - min
- Total execution time: 0.0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

**Recent Trend:**

- Last 5 plans: -
- Trend: -

*Updated after each plan completion*

## Accumulated Context

### Decisions

Full log in PROJECT.md `<decisions>` (DEC-001..006 LOCKED, 2026-12-11).

- [DEC-001]: `.cbz` output only; `.cbr` read-only; CLI `--format` accepts only `cbz`
- [DEC-002]: `net11.0` + OpenCvSharp5; Windows x64 only for now; macOS/arm64/CoreML deferred to Phase 8
- [DEC-003]: Translation pairs it->hr, it->en, hr/sr->en; details at Phase 6 planning
- [DEC-004]: Synthetic fixtures in repo; real scans at git-ignored `COMICFORGE_FIXTURES`, tests skip when absent
- [DEC-005/006]: Thin UI early (Phase 2); v1 gate = 10 issues unattended, flagged pages under threshold, iPad + Kindle readable
- [DEC-007]: Reading stage (Ollama VLM + diacritic dictionary, per-word certainty) in Phase 3; original lettering kept; re-lettering opt-in (TRN-08)
- [DEC-008]: Upscale default Lanczos/linear, no sharpening; learned SR optional, off, gated by QA-05
- [DEC-009]: QA-05 = raw vs restored reading word diff at run time; recall vs hand GT in development
- [DEC-010]: HybridComposite is Phase 4; unattended gate is Phase 5 over both modes; alignment = homography + DIS flow

### Pending Todos

- Reconcile stale docs: CLAUDE.md stack line (".NET 8/9/10", OpenCvSharp4/5, CoreML) and docs/01-04, 06, 08 (".cbz/.cbr output", macOS in early milestones) still contradict DEC-001/002; orchestrator/user to decide when to edit
- Add `COMICFORGE_FIXTURES` local fixture path to `.gitignore` (FND-03, Phase 1)

### Blockers/Concerns

- [Phase 1] .NET 11 SDK prerequisite is met (`dotnet --version` = 11.0.101, 2026-12-11); `global.json` must pin it so SDK 10.0.405 is not picked
- [Phase 1] OpenCvSharp5 `win-x64` runtime and ONNX Runtime on net11 are unverified; FND-02 is the first task and a failure is escalated to the user (DEC-002 is locked)
- [Phase 1/3] ORT DirectML and GPU (CUDA) packages share a native library name; how both ship is unresolved
- [Phase 1] Directory model (ModelsDirectory/TempDirectory configurable, StateDirectory fixed, Windows defaults) is a proposal; confirm at Phase 1 discuss
- [Phase 1/4] DEC-006 flagged-page threshold and all MET-* thresholds are TBD at planning; real-scan acceptance (Phase 4) needs the user's local scans
- [Phase 4/6] Typesetter ships in Phase 6 (needs translation text); Phase 4 ships inpainting + Strategy 1 only
- [Phase 1] VIS-06 still says dewarp; spike 004a found the scans flat and proposes per-half deskew from panel borders (curl opt-in). Confirm at Phase 1 discuss
- [Phase 4] DEC-010 assumes Italian masters exist for most issues; confirm coverage at Phase 4 planning
- [Phase 6] Translation LLM runtime (Ollama vs in-process ONNX GenAI), model and glossary content are open; the reader is decided (DEC-007, Ollama `qwen3.5:9b`); Ollama models sit outside `ModelsDirectory`
- [Phase 7] Open-source license choice is needed from the user (REL-04)

## Deferred Items

Items acknowledged and deferred at milestone close, most recent first:

| Category | Item | Status | Deferred At | Milestone |
|----------|------|--------|-------------|-----------|
| Platform | macOS (arm64/x64), win-arm64, CoreML EP, macOS packaging (Phase 8, XPL-01..06) | Deferred | 2026-12-11 | v1 |

## Session Continuity

Last session: 2026-12-13T14:18:01.720Z
Stopped at: context exhaustion at 75% (2026-12-13)
Resume file: None
