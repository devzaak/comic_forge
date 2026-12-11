# ComicForge (.NET Local Comic Restoration & Translation)

## Stack & Commands
- Runtime: .NET 8/9/10 (C#), **Avalonia UI** (desktop UI), `OpenCvSharp4` / `OpenCvSharp5` (with platform runtime packages), `SharpCompress` (CBR/CBZ/ZIP/RAR), `Microsoft.ML.OnnxRuntime` (CoreML / DirectML / CUDA / CPU), local OCR & local LLM/VLM (Ollama / ONNX).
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
- Do not put full specs inside `CLAUDE.md`; read files in `docs/` on demand when planning or implementing a phase.

## Reference Docs
- Project plan & architecture: `docs/01-project-plan.md`
- Feature specifications: `docs/02-feature-set.md`
- Phased roadmap: `docs/03-roadmap.md`
- Milestones & exit gates: `docs/04-milestones-and-gates.md`
- Progression log & refinement loop: `docs/05-progression-and-refinement.md`
- Target architecture & implementation research: `docs/06-target-architecture.md`
- Storage layout, model sourcing & clean uninstall: `docs/07-storage-and-models.md`
- Mac vs .NET trade-offs, Python sidecar & vision logic flows: `docs/08-runtime-sidecar-and-vision-flows.md`
