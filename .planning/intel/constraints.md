# Constraints (SPEC intel + project Hard Rules)

Sources: docs/06-target-architecture.md (SPEC), docs/07-storage-and-models.md (SPEC), and C:/dev/comic_forge/CLAUDE.md "Hard Rules" (project constraints supplied by orchestrator; not a classified doc).

## Target frameworks and architectures
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 1)
- type: nfr
- content: .NET 8/9/10 across macOS (`osx-arm64`, `osx-x64`) and Windows (`win-x64`, `win-arm64`). Single TFM not specified (see conflicts report).

## Desktop UI framework
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 1)
- type: nfr
- content: Avalonia UI for `ComicForge.Desktop`, single shared XAML/C# codebase with consistent rendering across macOS and Windows (rationale: .NET MAUI has no official Linux desktop support and relies on Mac Catalyst on macOS).

## Archive I/O
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 1)
- type: protocol
- content: Use `SharpCompress` to read `.cbz` (ZIP) and `.cbr` (RAR/archive) streams cross-platform without shelling out to platform-specific `unrar` binaries. Write standard `.cbz` (ZIP) reliably; support `.cbr` output only where archive writing is supported/verified in the chosen `SharpCompress` version, or write `.cbz` with explicit format validation and clear UI capability indicators. EPUB out of scope.

## Computer vision library
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 1)
- type: nfr
- content: `OpenCvSharp4` / `OpenCvSharp5` managed wrapper paired with native runtime packages (`OpenCvSharp4.runtime.win`, `OpenCvSharp4.runtime.win-arm64`, `OpenCvSharp4.runtime.osx.arm64`, `OpenCvSharp4.runtime.osx.x64`, or the corresponding `OpenCvSharp5.runtime.*`). No official CUDA bindings, so neural inference belongs in ONNX Runtime / local model runtimes, not `Cv2.Dnn`.

## Execution providers
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 2)
- type: nfr
- content: `Microsoft.ML.OnnxRuntime`. macOS: CoreML EP (`CoreMLExecutionProvider`), tune `MLComputeUnits` (`CPUAndGPU` / `ALL`) and cache compiled models. Windows: DirectML (`Microsoft.ML.OnnxRuntime.DirectML`) or CUDA (`Microsoft.ML.OnnxRuntime.Gpu`), always retaining CPU EP fallback. EP selection configurable in the UI (`Auto`, `CoreML`, `DirectML`, `CUDA`, `CPU`).

## Tiled inference
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 2); C:/dev/comic_forge/docs/07-storage-and-models.md (section 3)
- type: nfr
- content: Always run full-page restoration/super-resolution and inpainting in overlapping tiles with seam blending/cropping so high-resolution pages do not spike unified memory or GPU VRAM during `1..10` item batches.

## Local OCR
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 2)
- type: nfr
- content: Local OCR via ONNX Runtime (`RapidOcrNet` / PaddleOCR ONNX) on detected text/balloon regions. Because of diacritics (`Č`, `Ć`, `Ž`, `Š`, `Đ`) and all-caps shouting/SFX noise, pass OCR output as candidate text to the LLM with panel context and a glossary.

## Local translation runtime
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 2)
- type: protocol
- content: Abstract chat/translation behind `Microsoft.Extensions.AI` (`IChatClient`). Support local Ollama endpoints (e.g., Gemma, Qwen, Mistral variants) and/or in-process ONNX Runtime GenAI (`ElBruno.LocalLLMs` / `LM-Kit.NET`).

## Translation output JSON contract
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 2)
- type: schema
- content: Structured JSON output with fields `balloon_id`, `source_text`, `translated_text`, `confidence`, `needs_review`; apply a character/humor glossary for Dylan Dog. (docs/02 F4 lists the first four fields only; see conflicts report INFO.)

## Batch size enforcement
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 3)
- type: nfr
- content: Validate `BatchSize` in both domain model (`ArgumentOutOfRangeException` if `< 1` or `> 10`) and UI numeric input (`1` to `10`).

## Resumable queue
- source: C:/dev/comic_forge/docs/06-target-architecture.md (section 3)
- type: nfr
- content: Persist input list items and batch run state locally so a user can run a batch of `1..10` comics, inspect output and `qa-report.json`, adjust settings, and queue the next batch.

## Model manifest contract
- source: C:/dev/comic_forge/docs/07-storage-and-models.md (section 1); C:/dev/comic_forge/docs/06-target-architecture.md (section 3)
- type: schema
- content: `models.manifest.json` entries must declare `id`, `name`, `version`, `task` (`halftone-restore` | `inpaint` | `ocr` | `translation`), `license` (explicit SPDX identifier), `downloadUrls` (primary + mirror), `sha256`, `sizeBytes`, and `tensorContract` (input/output names, layout `NCHW`/`NHWC`, normalization range `[0,1]` / `[-1,1]`, dynamic-shape compatibility notes). docs/06 additionally mentions an approximate size and local target folder.

## Model download safety
- source: C:/dev/comic_forge/docs/07-storage-and-models.md (section 1)
- type: protocol
- content: Download to `<ModelsDirectory>/.downloads/<id>.part`, verify SHA-256 before atomic move into `<ModelsDirectory>/<id>/<version>/`, and write an `.installed.json` receipt (SHA-256, source URL, installed timestamp).

## User storage layout
- source: C:/dev/comic_forge/docs/07-storage-and-models.md (section 2)
- type: schema
- content: `<LocalAppData>/ComicForge/` holds `config.json` (custom ModelsDirectory, BatchSize 1..10, presets), `state/checkpoints.db` (input list and batch queue state), `logs/` (rotating, capped retention), `tmp/` (ephemeral tile/archive staging, purged after each batch). `<ModelsDirectory>/` (default `<LocalAppData>/ComicForge/models`, user-configurable) holds `manifest-cache/models.manifest.json` and `<model-id>/<version>/{model.onnx, .installed.json}`. Binaries, model weights, temp/cache and user comic archives kept separate.

## Memory and concurrency guardrails
- source: C:/dev/comic_forge/docs/07-storage-and-models.md (section 3)
- type: nfr
- content: Configurable concurrency semaphore `MaxConcurrentInference` (default `1` on <=16 GB RAM/VRAM machines); reuse `InferenceSession` instances across pages in a batch rather than reloading weights per page.

## Clean uninstall and cache lifecycle
- source: C:/dev/comic_forge/docs/07-storage-and-models.md (section 4)
- type: nfr
- content: Always delete per-job staging subdirectories under `tmp/` on completion or cancellation; sweep stale orphaned `tmp/` folders on startup. In-app controls: Purge Temp & Cache (deletes `tmp/` and compiled ONNX/CoreML cache, preserves models/config/checkpoints); Delete Model / Purge All Models; Full App Data Reset (removes `<LocalAppData>/ComicForge/` and optionally `<ModelsDirectory>`, explicit confirmation for custom external path). Never touch input comic folders or exported `.cbz`/`.cbr` output folders.

## Platform packaging and uninstall hooks
- source: C:/dev/comic_forge/docs/07-storage-and-models.md (section 4)
- type: protocol
- content: Windows (Inno Setup / WiX): uninstaller removes program files and offers an explicit checkbox to remove `%LOCALAPPDATA%\ComicForge` (and default models directory), respecting custom external model paths. macOS: self-contained `/Applications/ComicForge.app`, user state in `~/Library/Application Support/ComicForge`, scratch in `~/Library/Caches/ComicForge`, CLI flag `comicforge cleanup --all` plus UI reset button.

## Hard Rule: local-only execution
- source: C:/dev/comic_forge/CLAUDE.md
- type: nfr
- content: Never call paid cloud APIs or external SaaS endpoints; all inference and translation must support 100% local execution.

## Hard Rule: batch bounds
- source: C:/dev/comic_forge/CLAUDE.md
- type: nfr
- content: Enforce `1 <= BatchSize <= 10` on input-list runs; never process 800+ issues in a single unbounded run.

## Hard Rule: input safety
- source: C:/dev/comic_forge/CLAUDE.md
- type: nfr
- content: Never overwrite raw input files; write outputs to staging/output paths with atomic rename or manifest recording.

## Hard Rule: model and temp storage
- source: C:/dev/comic_forge/CLAUDE.md
- type: nfr
- content: Store downloaded models strictly under the user-configured `ModelsDirectory`; keep temporary tile/staging files isolated under `TempDirectory` so cleanup and uninstall leave no orphaned data.

## Hard Rule: cancellation and diagnostics
- source: C:/dev/comic_forge/CLAUDE.md
- type: nfr
- content: Every public pipeline stage must accept a `CancellationToken` and expose deterministic diagnostic/QA metrics.

## Hard Rule: test coverage
- source: C:/dev/comic_forge/CLAUDE.md
- type: nfr
- content: Every behavior change to vision/inference/translation/UI/archives/storage must include an automated test or fixture-based verification command before marking done.
