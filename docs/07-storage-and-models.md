# Storage Layout, Model Sourcing & Clean Uninstall

## 1. Model Sourcing & Verification (`models.manifest.json`)
- **Primary Model Sources:**
  - **Hugging Face:** Pre-converted `.onnx` models for denoising, halftone removal, inpainting (e.g., LaMa ONNX), OCR (PaddleOCR ONNX models), and quantized local LLMs/VLMs.
  - **OpenModelDB:** Catalog of open image restoration, de-halftoning, and super-resolution models with license and architecture metadata.
  - **Local LLM Runtimes:** Ollama model tags or ONNX Runtime GenAI model packages for local reasoning/translation.
- **Manifest Contract (`models.manifest.json`):** Every curated model entry must declare:
  - `id`, `name`, `version`, `task` (`halftone-restore` | `inpaint` | `ocr` | `translation`)
  - `license` (explicit SPDX identifier, e.g., `MIT`, `Apache-2.0`, so users know redistribution/usage terms)
  - `downloadUrls` (primary + mirror), `sha256`, `sizeBytes`
  - `tensorContract`: input/output names, layout (`NCHW`/`NHWC`), normalization range (`[0,1]` / `[-1,1]`), and dynamic-shape compatibility notes (critical for macOS `CoreML` execution provider).
- **Download Safety:** Download to `<ModelsDirectory>/.downloads/<id>.part`, verify SHA-256 before atomic move into `<ModelsDirectory>/<id>/<version>/`, and write an `.installed.json` receipt.

## 2. User-Controlled Storage Layout
Separate **application binaries**, **large model weights**, **ephemeral temp/cache**, and **user comic archives** so users can place models on a secondary/external drive and never risk user media during cleanup.

```text
<LocalAppData>/ComicForge/                  # Default config, checkpoints & scratch (per-user)
├── config.json                             # Stores custom ModelsDirectory, BatchSize (1..10), presets
├── state/
│   └── checkpoints.db                      # Input list & batch queue state
├── logs/                                   # Rotating diagnostic logs (capped retention)
└── tmp/                                    # Ephemeral tile/archive staging (purged after each batch)

<ModelsDirectory>/                          # Default: <LocalAppData>/ComicForge/models (user-configurable!)
├── manifest-cache/
│   └── models.manifest.json
└── <model-id>/<version>/
    ├── model.onnx
    └── .installed.json                     # SHA-256, source URL, installed timestamp
```

## 3. Memory & Concurrency Guardrails
- Even with `BatchSize` up to `10`, limit heavy neural inference sessions via a configurable concurrency semaphore (`MaxConcurrentInference`, default `1` on <=16 GB RAM/VRAM machines) and reuse `InferenceSession` instances across pages in a batch rather than reloading multi-hundred-MB weights per page.
- Process high-resolution comic pages via overlapping tiles with seam blending so peak RAM/VRAM stays bounded on both macOS unified memory and Windows discrete/integrated GPUs.

## 4. Clean Uninstall & Cache Lifecycle
- **Automatic Scratch Cleanup:** Always delete per-job staging subdirectories under `tmp/` on job completion or cancellation, and sweep stale orphaned `tmp/` folders on app startup.
- **In-App Storage & Reset Controls (`ComicForge.Desktop`):**
  - **Purge Temp & Cache:** Deletes `tmp/` and compiled ONNX/CoreML cache artifacts while preserving models, config, and checkpoints.
  - **Delete Model / Purge All Models:** Removes selected `<model-id>/<version>/` directories (or all managed models inside `<ModelsDirectory>`).
  - **Full App Data Reset (Pre-Uninstall):** Removes `<LocalAppData>/ComicForge/` and optionally `<ModelsDirectory>` (asking explicit confirmation if `<ModelsDirectory>` is a custom external path) while **never** touching input comic folders or exported `.cbz`/`.cbr` output folders.
- **Platform Packaging & Uninstall Hooks:**
  - **Windows (Inno Setup / WiX):** Uninstaller removes program files and offers an explicit checkbox to remove `%LOCALAPPDATA%\ComicForge` (and default models directory), respecting custom external model paths.
  - **macOS (`.app` bundle):** Keep application self-contained in `/Applications/ComicForge.app`, store user state in `~/Library/Application Support/ComicForge` and scratch in `~/Library/Caches/ComicForge`, and provide CLI flag (`comicforge cleanup --all`) + UI reset button for single-click clean removal.
