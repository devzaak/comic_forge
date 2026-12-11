# Spike Runbook (fidelity-sr-dewarp)

Instructions for a spike worker agent running in its own herdr pane. One spike per worker.

## Rules
- Read `.planning/spikes/MANIFEST.md` (idea requirements + spike table) and `.planning/notes/restoration-priorities.md` first.
- Stack: net11.0 (SDK 11.0.101), OpenCvSharp5 + win-x64 runtime, Microsoft.ML.OnnxRuntime(.DirectML), Windows x64, RTX 4080 Laptop 12 GB. Python 3.12 may be used ONLY as a throwaway model-conversion tool in a venv under `C:\dev\tmp\comics\_venv`.
- Real scans: READ-ONLY at `C:\dev\tmp\comics\Dylan Dog Episode 1`. Never modify them.
- All outputs, model downloads, venvs, build artefacts and HTML viewers go under `C:\dev\tmp\comics\spikes\NNN-name\`.
- Spike source code and README go in `.planning/spikes/NNN-name/` in the repo. Never put scans, model weights, or generated images in the repo. Add a `.gitignore` in the spike dir for `bin/ obj/`.
- No paid/cloud APIs. Model downloads only from official repos / Hugging Face / OpenModelDB; record URL, license, SHA-256.
- Smallest code that answers the question. Depth over speed: test edge cases (tiny 350x500 Croatian page, a 2-page spread like `049.jpg`, dense lettering), not just the happy path.
- Comparison spikes: build an HTML side-by-side viewer (zoomed crops, OCR text/confidence, time per page) at `C:\dev\tmp\comics\spikes\NNN-name\viewer.html`.

## Deliverable
Write `.planning/spikes/NNN-name/README.md` with the frontmatter and sections from the GSD spike template (spike, idea: fidelity-sr-dewarp, name, type, validates, verdict VALIDATED|PARTIAL|INVALIDATED, related, tags; What This Validates, Research, How to Run, What to Expect, Investigation Trail, Results). Results must include concrete numbers (timings, sizes, OCR confidence) and surprises.
Update your row's Verdict in `.planning/spikes/MANIFEST.md`.
Do NOT git commit; the orchestrator reviews and commits.
When finished, reply with exactly one line: `SPIKE NNN DONE: <VERDICT> — <one-line key finding>`.
If blocked on a decision only the user can make, write it to the README under `## Open Question` and reply `SPIKE NNN BLOCKED: <question>`.
