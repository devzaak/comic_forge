# Feature Set Specification

## F1. Input List, Batch Sizing (1–10) & Archive Ingestion
- Load and validate an input list of items (Yugoslavian scan archives/folders and optional matching Italian master archives/folders).
- Enforce configurable `BatchSize` strictly in range `[1, 10]` (defaulting to a safe small batch such as `1`–`5`), executing one controlled batch at a time with queue state (`Queued`, `Running`, `Completed`, `Flagged`, `Failed`, `Paused`).
- Read `.cbz` (ZIP) and `.cbr` (RAR/archive) inputs via `SharpCompress` using streaming extraction so large archives do not exhaust RAM.
- Detect spreads vs. single pages, split spine gutters, deskew, crop outer borders, and pad clean margins.

## F2. Mode A — Direct Scan Restoration (`DirectRestore`)
- Flatten uneven paper lighting and spine shadows without destroying fine ink strokes.
- Remove newsprint halftone dot patterns and scan speckle via local ONNX model + calibrated tonal mapping.
- Export device profiles:
  - `archival`: High-detail preservation, minimal clipping.
  - `ipad`: Balanced contrast, preserved subtle gray tones/shading.
  - `kindle`: Tuned contrast/gamma and tonal handling to avoid muddy E-Ink gray blocks while keeping small Serbian/Croatian/Italian glyphs intact.

## F3. Mode B — Hybrid Composite (`HybridComposite`)
- Match each panel on a Yugoslavian scan to its counterpart on the Italian digital page using feature detection and homography verification.
- Verify alignment via inlier ratio and reprojection error; fall back to `DirectRestore` per-panel or per-page if alignment is unreliable.
- Support two sub-strategies for Yugoslavian text:
  - **Balloon/Text Extraction & Placement:** Isolate/clean Yugoslavian dialogue/SFX regions and composite onto aligned clean Italian art.
  - **Inpaint + Typeset:** Mask text regions on Italian art, run local ONNX inpainting, and render text with line-wrapping and balloon bounds checking.

## F4. Local OCR, Reasoning & Translation (`Translate` Stage)
- Run local OCR on detected text/balloon regions (supporting Latin/Serbian/Croatian/Italian characters).
- Pass OCR candidates + panel context + project glossary (character names like *Dylan Dog*, *Groucho*, *Sibil Browning*, recurring terms, humor/idiom notes) to a local reasoning/VLM model returning strict JSON (`balloon_id`, `source_text`, `translated_text`, `confidence`).
- Render translated text cleanly inside balloon bounds with automatic font-size step-down and overflow warning flags.

## F5. Output Packaging (.cbz / .cbr) & QA Reporting
- Write output archives to the configured destination in `.cbz` (standard ZIP) or `.cbr` format in reading order, including `ComicInfo.xml` metadata.
- Keep EPUB conversion out of core scope by default (relying on dedicated EPUB tools), while keeping file naming/metadata clean for downstream EPUB converters.
- Generate `qa-report.json` and `qa-summary.md` highlighting low-confidence homographies, low-confidence OCR, text overflows, and fallback pages.

## F6. Cross-Platform Desktop UI (`ComicForge.Desktop`) & Storage Management
- **Input List & Queue Manager:** Add/remove/reorder items, set `BatchSize` (`1..10`), run next batch / pause / resume / retry flagged items, and view live per-page and per-batch progress.
- **Model Manager & Storage Controls:** Choose custom `ModelsDirectory` (e.g., secondary/external SSD), inspect required/optional ONNX and local LLM/OCR models, verify SHA-256 hashes and licenses, download/update models, and delete individual or all downloaded models.
- **Maintenance & Clean Reset:** One-click purge of temporary tile/staging caches and optional full app-data reset for clean uninstall.
- **Configuration & Output:** Configure restoration mode (`DirectRestore` vs. `HybridComposite`), device profile (`archival`, `ipad`, `kindle`), translation toggle/glossary path, output directory, and output archive format (`.cbz` vs. `.cbr`).
