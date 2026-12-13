# ComicForge (.NET Local Comic Restoration & Translation)

## Stack & Commands
- Runtime: `net11.0` (C#, pin SDK 11 via `global.json`), **Avalonia UI** (desktop UI), `OpenCvSharp5` (+ `win-x64` runtime package), `SharpCompress` (read CBR/CBZ/ZIP/RAR, write CBZ), `Microsoft.ML.OnnxRuntime` (DirectML / CUDA / CPU), local OCR & local LLM/VLM (Ollama / ONNX).
- Platform: Windows x64 only for now. Keep Core/Vision/Inference free of Windows-only APIs; macOS/arm64/CoreML are deferred to Phase 8.
- Output: `.cbz` only. `.cbr` is input-only (RAR writing is proprietary).
- Build: `dotnet build ComicForge.sln`
- Test: `dotnet test ComicForge.sln`
- CLI run: `dotnet run --project src/ComicForge.Cli -- restore --input-list <list.json> --batch-size 5 --out <dir> --format cbz`

## Hard Rules
- Never call paid cloud APIs or external SaaS endpoints; all inference and translation must support 100% local execution.
- Enforce batch size bounds strictly between `1` and `10` (`1 <= BatchSize <= 10`) on input-list runs; never process 800+ issues in a single unbounded run.
- Never overwrite raw input files; write outputs to staging/output paths with atomic rename or manifest recording.
- Store downloaded models strictly under the user-configured `ModelsDirectory` and keep temporary tile/staging files isolated under `TempDirectory` so cleanup and uninstall leave no orphaned data.
- Every public pipeline stage must accept a `CancellationToken` and expose deterministic diagnostic/QA metrics.
- Every behavior change to vision/inference/translation/UI/archives/storage must include an automated test or fixture-based verification command before marking done.
- Do not put full specs inside `CLAUDE.md`; read `.planning/` and `docs/` on demand when planning or implementing a phase.
- Never commit copyrighted comic scans (pages, panels, issues). Committed fixtures are synthetic, public-domain, or short text-only samples (words, letters, phrases, or crops showing only that text, at most a few sentences in total). Real scans live at the git-ignored `COMICFORGE_FIXTURES` path (default `fixtures-local/`) and tests needing them skip when absent.

## Planning (source of truth)
- `.planning/PROJECT.md` (locked decisions DEC-001..006), `.planning/REQUIREMENTS.md`, `.planning/ROADMAP.md`, `.planning/STATE.md`.
- Where `docs/` conflicts with `.planning/` (e.g. .NET 8/9/10, `.cbr` output, macOS-first milestones, old phase order), `.planning/` wins.

## Reference Docs (background; partly superseded by `.planning/`)
- Project plan & architecture: `docs/01-project-plan.md`
- Feature specifications: `docs/02-feature-set.md`
- Phased roadmap: `docs/03-roadmap.md`
- Milestones & exit gates: `docs/04-milestones-and-gates.md`
- Progression log & refinement loop: `docs/05-progression-and-refinement.md`
- Target architecture & implementation research: `docs/06-target-architecture.md`
- Storage layout, model sourcing & clean uninstall: `docs/07-storage-and-models.md`
- Mac vs .NET trade-offs, Python sidecar & vision logic flows: `docs/08-runtime-sidecar-and-vision-flows.md`
