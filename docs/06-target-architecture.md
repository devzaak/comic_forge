# Target Architecture & Implementation Research (macOS + Windows)

## 1. Cross-Platform & Cross-Architecture Strategy
- **Target Frameworks & Architectures:** .NET 8/9/10 across **macOS (`osx-arm64`, `osx-x64`)** and **Windows (`win-x64`, `win-arm64`)**.
- **Desktop UI — Avalonia UI:** Choose **Avalonia** for `ComicForge.Desktop` when targeting macOS and Windows desktop with a single shared XAML/C# codebase and consistent rendering across platforms (unlike .NET MAUI, which has no official Linux desktop support and relies on Mac Catalyst on macOS).
- **Archive I/O — `SharpCompress`:** Use `SharpCompress` to read `.cbz` (ZIP) and `.cbr` (RAR/archive) streams cross-platform in C# without shelling out to platform-specific `unrar` binaries. For output, write standard `.cbz` (ZIP) archives reliably, and support `.cbr` output only where archive writing is supported/verified in the chosen `SharpCompress` version or by writing `.cbz` with explicit format validation and clear UI capability indicators. Keep EPUB out of scope since specialized tools handle EPUB conversion.
- **Computer Vision — `OpenCvSharp4` / `OpenCvSharp5`:** Pair the managed wrapper with the appropriate native runtime package (`OpenCvSharp4.runtime.win`, `OpenCvSharp4.runtime.win-arm64`, `OpenCvSharp4.runtime.osx.arm64`, `OpenCvSharp4.runtime.osx.x64`, or the corresponding `OpenCvSharp5.runtime.*` packages). Note that OpenCvSharp does not provide official CUDA bindings out of the box, so neural inference belongs in ONNX Runtime / local model runtimes rather than `Cv2.Dnn`.

## 2. Hardware Acceleration & Model Execution
- **Vision & Inpainting (`Microsoft.ML.OnnxRuntime`):**
  - **macOS (Apple Silicon / Intel):** Use the CoreML Execution Provider (`CoreMLExecutionProvider`), tuning `MLComputeUnits` (`CPUAndGPU` / `ALL`) and model caching to avoid repeated compilation overhead.
  - **Windows (NVIDIA / AMD / Intel / ARM64):** Use **DirectML** (`Microsoft.ML.OnnxRuntime.DirectML`) or **CUDA** (`Microsoft.ML.OnnxRuntime.Gpu`), always retaining a **CPU** execution provider fallback. Keep execution provider selection configurable in the UI (`Auto`, `CoreML`, `DirectML`, `CUDA`, `CPU`).
  - **Tiling:** Always run full-page restoration/super-resolution and inpainting in overlapping tiles with seam blending/cropping so high-resolution pages do not spike unified memory or GPU VRAM during `1..10` item batches.
- **Local OCR (`RapidOcrNet` / PaddleOCR ONNX):**
  - Run local OCR via ONNX Runtime (`RapidOcrNet`) on detected text/balloon regions. Because comic lettering and Serbian/Croatian/Italian diacritics (`Č`, `Ć`, `Ž`, `Š`, `Đ`) and all-caps shouting/SFX can introduce OCR noise, pass OCR output as candidate text to the LLM along with panel context and a glossary.
- **Local Translation & Reasoning (`Microsoft.Extensions.AI` + Ollama / ONNX GenAI):**
  - Abstract chat/translation behind `Microsoft.Extensions.AI` (`IChatClient`).
  - Support local **Ollama** endpoints (great for running capable local instruction/reasoning models such as Gemma, Qwen, or Mistral variants on macOS/Windows) and/or in-process ONNX Runtime GenAI (`ElBruno.LocalLLMs` / `LM-Kit.NET`) where zero external server process is desired.
  - Require structured JSON output (`balloon_id`, `source_text`, `translated_text`, `confidence`, `needs_review`) and apply a character/humor glossary for *Dylan Dog*.

## 3. UI & Batch Queue Design (`1..10` Batch Limit)
- **Batch Enforcement:** Validate `BatchSize` in both domain model (`ArgumentOutOfRangeException` if `< 1` or `> 10`) and UI numeric input (`1` to `10`).
- **Model Manager:** Maintain a declarative model catalog (`models.manifest.json`) defining model ID, task (`halftone-restore`, `inpaint`, `ocr`, `translation`), download URL(s), expected SHA-256 checksum, approximate size, and local target folder so the UI can download, verify, or remove models cleanly.
- **Resumable Queue:** Persist input list items and batch run state locally so a user can run a batch of `1..10` comics, inspect output & `qa-report.json`, adjust settings, and queue the next batch of `1..10`.
