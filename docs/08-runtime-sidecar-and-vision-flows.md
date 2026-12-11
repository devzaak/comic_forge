# Runtime Trade-Offs, Python Sidecar & Vision Logic Flows

## 1. Building on macOS: Should You Choose Something Other Than .NET?
- **No need to abandon .NET just because you build on macOS**, provided you design around macOS-specific ML/runtime behavior:
  - **Where .NET + Avalonia shines:** Single shared desktop UI across macOS (`osx-arm64`, `osx-x64`) and Windows (`win-x64`, `win-arm64`), strong C# control over `1..10` batching, checkpointing, QA reporting, and `SharpCompress` archive handling.
  - **Where friction can appear on macOS:** CoreML ONNX session behavior/memory patterns on specific models, and Python-first availability of cutting-edge PyTorch/vision/OCR research models.
  - **Alternatives to weigh:**
    - **Pure .NET + Avalonia (Recommended baseline):** Best when cross-platform parity with Windows and single-stack simplicity are top priorities.
    - **Python local service/sidecar:** Useful if a needed model lacks a clean `.onnx` export or misbehaves under .NET ONNX/CoreML, at the cost of managing a second runtime and IPC.
    - **Native Swift / macOS-only:** Only if Windows support is dropped in favor of macOS-exclusive native APIs.

## 2. CoreML + ONNX: Real Downsides vs. Release Timing
- **Both technical trade-offs and version/release timing matter:**
  - **Real technical downsides:** Operator/shape constraints (`MLProgram` vs. `NeuralNetwork`, dynamic shapes falling back to CPU), model compilation overhead on load, and potential memory pressure or version-specific bugs in CoreML execution loops.
  - **Why dates/versions matter:** ONNX Runtime releases fix execution-provider bugs over time, macOS versions evolve Apple's ML stack, and new ML/framework directions (such as WWDC 2026 announcements alongside Core ML) affect conversion and runtime behavior.
  - **Mitigation:** Treat CoreML as an accelerated execution provider with automatic fallback to CPU, benchmark exact target `.onnx` models on macOS, cache compiled artifacts where supported, and recycle sessions or cap concurrency when needed.

## 3. Model Availability Without a Python Sidecar & Sidecar Architecture Shift
- **Same models without a sidecar?** Mostly yes for ONNX vision/OCR models and HTTP-served local LLMs, though cutting-edge PyTorch weights, custom export scripts, or tricky CoreML graph partitions can sometimes favor Python.
- **How architecture shifts with a local Python service (e.g., `127.0.0.1` HTTP/JSON/gRPC worker):**
  - **.NET retains:** Avalonia UI, CLI, input-list `1..10` batch scheduler, checkpoints, `SharpCompress` `.cbz`/`.cbr` I/O, `ComicInfo.xml`, QA reports, and storage/cleanup lifecycle.
  - **Python worker handles (optional):** Heavy neural restoration, inpainting, OCR, or VLM/LLM inference when Python-native execution is advantageous.
  - **Shift cost:** Two runtimes to package/deploy for `x64` and `arm64`, IPC/serialization overhead for page tiles, and explicit process lifecycle/cleanup on exit or uninstall.

## 4. Ollama & Local LLMs: Why Not Run Every Model Like an Image ONNX Model?
- **Architecture boundary (`Microsoft.Extensions.AI` `IChatClient`):** Keeps translation/reasoning decoupled so Ollama or ONNX GenAI / local endpoints can be swapped cleanly.
- **Ollama's role:** Focused on text/reasoning LLM tasks (translation, glossary enforcement, OCR cleanup, structured JSON), **not** all ML models—image halftone cleanup, inpainting, and OCR belong in specialized vision/ONNX pipelines.
- **Why LLMs differ from vision ONNX models in memory/execution:**
  - Autoregressive token generation + growing **KV cache** + tokenizers/chat templates vs. deterministic single/tiled forward tensor passes.
  - Multi-gigabyte LLM weights + KV cache compete directly with `1..10` batch image buffers and GPU/unified memory, and isolating a large model in a separate local process prevents an LLM memory spike or stall from crashing the Avalonia UI process.
- **Ollama installation & management:** Usually **installed separately** (detected automatically on `http://localhost:11434`, avoiding duplicate installs or breaking other apps on uninstall), while **ComicForge.Desktop** manages connection checks, model selection/pulls, and graceful operation when Ollama is absent (disabling translation or using another `IChatClient` provider).

## 5. Recommended Libraries & ML Models by Stage
- **Desktop UI & Cross-Platform .NET:** .NET 8/9/10, **Avalonia UI** (`ComicForge.Desktop`), `Microsoft.Extensions.AI` (`IChatClient`).
- **Archives & Geometry:** **`SharpCompress`** (`.cbz`/`.cbr` streaming read & `.cbz` write), **`OpenCvSharp4` / `OpenCvSharp5`** with platform runtime packages (`win-x64`, `win-arm64`, `osx-arm64`, `osx-x64`).
- **Neural Vision & OCR:** **`Microsoft.ML.OnnxRuntime`** (`CoreMLExecutionProvider` on macOS, `DirectML` / `CUDA` on Windows, `CPU` fallback) for de-halftoning/restoration ONNX models and **LaMa-style ONNX inpainting**; **`RapidOcrNet`** (ONNX OCR) for balloon/text candidate extraction.
- **Local Reasoning / Translation LLM:** **Ollama** (local models such as Qwen, Gemma, or Mistral instruction/reasoning variants) or in-process ONNX Runtime GenAI (`ElBruno.LocalLLMs` / `LM-Kit.NET`) behind `IChatClient`, paired with a *Dylan Dog* glossary and strict JSON output.
- **Model Discovery Sources:** **Hugging Face** (`.onnx` vision/OCR/inpainting & quantized LLMs) and **OpenModelDB** (open restoration/de-halftoning/SR models with license verification).

## 6. Logic Flows: Single vs. Two-Page Spread Detection & Cropping

### Flow A: Single Page vs. Two-Page Spread Detection
```text
[Load Page Image]
       │
       ▼
[Compute Aspect Ratio (W/H) & Dimensions]
       │
       ├── Aspect Ratio >= 1.25 (and width ~2x single page)?
       │       ├── Yes -> [Analyze Center Spine Band (45%..55% W)]
       │       │              ├── Strong vertical gutter/shadow/low-ink trough -> SPREAD (Split L/R)
       │       │              └── Weak/ambiguous signal -> Flag QA (AmbiguousSpread) -> Confirm via panel/edge symmetry
       │       │
       │       └── Aspect Ratio in [0.95..1.25)?
       │               ├── Strong center gutter + 2-page symmetry -> SPREAD (Split L/R)
       │               └── Otherwise -> Flag QA (AmbiguousSpread) -> Default SINGLE PAGE + record warning
       │
       └── Aspect Ratio < 0.95 (typically ~0.65..0.78)?
               └── SINGLE PAGE (proceed directly to deskew & margin crop)
```

### Flow B: Deskew, Gutter Split & Safe Margin Cropping
```text
[Input Page or Spread]
       │
       ▼
[1. Estimate Skew Angle (Hough/border/text lines, clamped to ±5°..8°)]
       │
       ▼
[2. Rotate Around Center + Fill Edge Tone]
       │
       ├── If SPREAD:
       │      └── Split at detected spine gutter -> Emit Left Page & Right Page with explicit
       │          {sourceFile, splitIndex, logicalPageNumber} mapping
       │
       ▼
[3. Detect Content/Ink & Panel Bounds (exclude pure scanner frame noise)]
       │
       ▼
[4. Expand Outward by Safety Padding (preserves panel borders, captions & SFX)]
       │
       ▼
[5. Clamp to Image Bounds & Apply Device/Target Margin Normalization (archival/ipad/kindle)]
       │
       ├── Crop too close to ink/panels? -> Expand safety margin + record QA warning
       └── Emit Clean Page Buffer + Deterministic Geometry/QA Metrics
```
