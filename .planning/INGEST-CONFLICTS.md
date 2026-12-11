## Conflict Detection Report

### BLOCKERS (0)

(none)

### WARNINGS (4)

[WARNING] .cbr output promised unconditionally but SPEC makes it capability-gated
  Found: docs/01-project-plan.md, docs/02-feature-set.md (F5, F6), docs/03-roadmap.md (Phase 1, 3) and docs/04-milestones-and-gates.md (M1 "outputs valid .cbz/.cbr", M3 "configures ... .cbz/.cbr format") promise .cbr output. docs/06-target-architecture.md (SPEC) supports .cbr output "only where archive writing is supported/verified in the chosen SharpCompress version" or else writes .cbz with format validation and UI capability indicators. docs/08-runtime-sidecar-and-vision-flows.md lists SharpCompress as ".cbr streaming read & .cbz write" only.
  Impact: SPEC outranks PRD/DOC, so intel treats .cbr writing as unverified and .cbz as the guaranteed output. M1 and M3 exit criteria are unmeetable as written if .cbr writing is unsupported (RAR writing is proprietary). Requirements REQ-output-packaging-qa, REQ-m1-geometry-storage-restore-mvp and REQ-m3-desktop-ui keep the source wording verbatim.
  → Decide: (a) .cbz-only output with .cbr read-only, (b) .cbr written via a verified method (state which), or (c) .cbr shown in the UI but gated by a capability check that falls back to .cbz. Then reword the M1/M3 criteria.

[WARNING] Single .NET target framework and OpenCvSharp major version not chosen
  Found: docs/06-target-architecture.md, docs/08-runtime-sidecar-and-vision-flows.md and CLAUDE.md all state ".NET 8/9/10" and "OpenCvSharp4 / OpenCvSharp5" without selecting one.
  Impact: Solution scaffolding (M1 "Next" step in docs/05) needs one TFM and one native-runtime package family. The choice affects ONNX Runtime package compatibility, win-arm64 / osx runtime package availability, and the cross-arch M6 gate.
  → Pick one TFM (for example net8.0 LTS or newer) and one OpenCvSharp major version before Phase 1 planning, and record it as a locked decision.

[WARNING] Translation source and target languages are not specified
  Found: docs/01, 02 (F4) and 06 require local translation and name Serbian/Croatian/Italian OCR support, but no doc states the translation target language (or whether the source is Serbian/Croatian text, Italian text, or both). docs/02 F3 and 04 M4/M5 do not say which language is rendered into the typeset text.
  Impact: M5 ("valid JSON translations adhering to glossary terms") cannot be tested without a language pair. Glossary content, model selection and OCR language packs depend on it.
  → State the source and target language pair(s) for translation, and whether translation is optional per run (docs/01 says "optionally").

[WARNING] Test fixtures may include copyrighted Dylan Dog scans in an open-source repository
  Found: docs/05-progression-and-refinement.md (fixture-first protocol: spread scans with dense text, Italian digital pages, .cbr/.cbz archives), docs/03-roadmap.md Phase 1 (005.jpg page 6, 008.jpg page 12) and docs/04-milestones-and-gates.md (fixture verification gate for every milestone; M6 "reproducible sample run"). docs/01 states the project is open-source. CLAUDE.md requires fixture-based verification for every behavior change.
  Impact: Committing Dylan Dog scans or Italian masters risks copyright infringement and takedowns. Without redistributable fixtures, the M6 reproducible sample run and CI cannot run on other machines.
  → Decide a fixture policy: synthetic or public-domain pages committed to the repo, with real scans kept out of the repo and referenced via a local path (git-ignored).

### INFO (9)

[INFO] Auto-resolved: translation JSON field set (SPEC over PRD)
  Note: docs/02-feature-set.md (F4, PRD) lists `balloon_id`, `source_text`, `translated_text`, `confidence`; docs/06-target-architecture.md (SPEC) adds `needs_review`. SPEC wins; constraints.md uses the five-field schema. REQ-local-ocr-translation keeps the four-field source text.

[INFO] Auto-resolved: checkpoint store (SPEC over DOC)
  Note: docs/01-project-plan.md (DOC) says "checkpoint store (SQLite/JSONL)"; docs/07-storage-and-models.md (SPEC) defines `state/checkpoints.db`. SPEC wins: SQLite-style database. JSONL is not carried into constraints.

[INFO] Phase ordering: Desktop UI (Phase 3 / M3) precedes Hybrid (Phase 5 / M4) and Translation (Phase 6 / M5)
  Note: docs/03-roadmap.md and docs/04-milestones-and-gates.md agree on the order, so this is not a contradiction. The UI in M3 and docs/02 F6 exposes `HybridComposite` mode and translation toggle/glossary path before those features exist, and Phase 4 QA triage precedes homography/OCR QA flags. docs/05 also scaffolds ComicForge.Desktop in the "M1 Implementation" step. The roadmapper should stub or hide unavailable options, or reorder.

[INFO] Manual type override applied
  Note: docs/04-milestones-and-gates.md was classified UNKNOWN (low) by the classifier and retagged PRD by the orchestrator (manifest_override: true). Its exit criteria are treated as acceptance criteria. No UNKNOWN docs remain.

[INFO] No locked decisions and no reference cycles
  Note: The ingest set has no ADR documents, so no LOCKED-vs-LOCKED contradictions are possible. The cross_refs graph has only docs/05 -> docs/06, 07, 08 (acyclic, depth 1). No competing PRD acceptance variants were found between docs/02 and docs/04.

[INFO] Directory and path model is incomplete
  Note: docs/03 Phase 1 names `ModelsDirectory`, `TempDirectory`, `StateDirectory`; docs/07 config.json stores only `ModelsDirectory` and fixes `state/` and `tmp/` under `<LocalAppData>/ComicForge/`; CLAUDE.md requires a user-configured `TempDirectory`. docs/07 uses `<LocalAppData>` and also macOS `~/Library/Application Support` and `~/Library/Caches` without mapping them to the layout. Confirm which directories are configurable and the per-OS resolution.

[INFO] Model manifest contract vs Ollama model sources
  Note: docs/07 requires every manifest entry to have `downloadUrls` and `sha256`, but also lists Ollama model tags (pulled by tag, not URL) as a source and docs/08 says Ollama is installed and managed separately. Translation-task manifest entries for Ollama models will need a different shape or exemption.

[INFO] Several library choices remain open
  Note: OCR (`RapidOcrNet` or PaddleOCR ONNX), in-process LLM runtime (`ElBruno.LocalLLMs` or `LM-Kit.NET`), Ollama vs in-process, and an optional Python sidecar (docs/06, 08) are all offered as options. docs/08 recommends pure .NET + Avalonia as the baseline and the sidecar as optional.

[INFO] Several exit criteria are subjective
  Note: docs/04 M1 "preserves dense dialogue legibility", M4 "without obvious smear artifacts" and M5 "standard panels" have no metric or threshold. CLAUDE.md requires deterministic diagnostic/QA metrics and an automated or fixture-based check. Thresholds must be defined at planning time.

### RESOLUTIONS (2026-12-11, user)

[RESOLVED] .cbr output -> .cbz only; .cbr is read-only (DEC-001)
[RESOLVED] Stack pin -> net11.0 + OpenCvSharp5 (DEC-002; .NET 11 SDK install + arm64/osx-x64 runtime spike required)
[RESOLVED] Translation pairs -> it->hr, it->en, hr/sr->en; specifics deferred to Phase 6 (DEC-003)
[RESOLVED] Fixtures -> synthetic/public-domain committed; real scans git-ignored local path, tests skip when absent (DEC-004)
