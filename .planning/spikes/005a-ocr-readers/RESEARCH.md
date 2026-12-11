# 005a research: local OCR / document VLM readers (Dec 2026)

Web research on 2026-12-11. Most benchmark numbers are vendor self-reports. None of these benchmarks covers
low-resolution hand lettering, so the bake-off in README.md is what ranks candidates for this project.
Ollama tags were checked against `registry.ollama.ai` (HTTP 200) and pulled; HF repos were checked with the HF API.

## Ranked candidates for an RTX 4080 Laptop (12 GB), before the bake-off
Prior rank = expected fit for low-res hand lettering with Croatian/Serbian diacritics, from published evidence.
The measured rank is in README.md.

| Prior rank | Model | Size / quant (VRAM) | Run locally | .NET reachable | License | Evidence / notes |
|---|---|---|---|---|---|---|
| 1 | **Qwen3.6-35B-A3B** (`qwen3.6:35b`) | MoE 35B, 3B active; Q4 ~23 GB, CPU+GPU split | Ollama | yes (HTTP) | Apache-2.0 | Qwen3.5-35B-A3B OCRBench 91.0, CC-OCR 80.7 (Qwen model card). Strong multilingual LLM, so it should know Serbo-Croatian words. MoE runs acceptably with experts on CPU. |
| 2 | **Qwen3.6-27B / Qwen3.5-27B** (`qwen3.6:27b`, `qwen3.5:27b`) | dense 27B, Q4 ~17 GB, split | Ollama | yes | Apache-2.0 | Qwen3.5-27B OCRBench 89.4, CC-OCR 81.0. Dense, so slow when split (minutes per page). |
| 3 | **Qwen3-VL-8B Instruct / Thinking** (`qwen3-vl:8b-instruct`, `qwen3-vl:8b`) | Q4_K_M 6.1 GB | Ollama, llama.cpp, transformers | yes | Apache-2.0 | Datalab's olmOCR-bench run put it at 64.6 (doc parsing, not lettering). The default `qwen3-vl:8b` tag is the *thinking* variant and ignores `think:false`. |
| 4 | **Qwen3.5-9B** (`qwen3.5:9b`) | Q4 ~6.6 GB | Ollama | yes | Apache-2.0 | Early-fusion multimodal; newer than Qwen3-VL. |
| 5 | **Qwen3-VL-32B** (`qwen3-vl:32b`) | Q4 ~21 GB, split | Ollama | yes | Apache-2.0 | Bigger Qwen3-VL; dense, slow when split. |
| 6 | **Gemma 4 E4B / 26B MoE** (`gemma4:e4b`, `gemma4:26b`) | 9.6 GB / ~18 GB split | Ollama | yes | Apache-2.0 (first Gemma under Apache) | Strong multilingual (incl. Croatian); reports say "slightly less sharp for pure OCR" than Qwen. |
| 7 | **MiniCPM-V 4.5** (`minicpm-v4.5:8b`) | Q4 ~6 GB | Ollama | yes | MiniCPM model license (free commercial after registration) | Qwen3-8B based; high-res slicing (1.8 MP). No verified OCRBench number found. |
| 8 | **PaddleOCR-VL-1.6** (0.9B) | bf16 ~2 GB | transformers (`OCR:` task), PaddleOCR, vLLM | sidecar only (no ONNX/GGUF found) | Apache-2.0 | Leads OmniDocBench v1.6 (96.3). 109 languages, Croatian listed in the paper. Document-trained, small LM. |
| 9 | **olmOCR-2-7B** | bf16 16 GB; 8-bit ~9 GB | transformers, vLLM | sidecar | Apache-2.0 | olmOCR-bench 82.4. Qwen2.5-VL-7B fine-tune for English PDFs. |
| 10 | **Chandra OCR 2** (5B) | bf16 10.6 GB | `chandra-ocr` (HF/vLLM) | sidecar | modified OpenRAIL-M (commercial limits) | Highest open olmOCR-bench (85.8), 90+ languages. License is the blocker. |
| 11 | **GLM-OCR** (0.9B, `glm-ocr`) | ~2 GB | Ollama | yes | MIT | Document OCR; language list seen only on a mirror: zh en fr es ru de ja ko (no Croatian). |
| 12 | **DeepSeek-OCR** (3B, `deepseek-ocr:3b`) | ~6.7 GB | Ollama (needs ≥0.13) | yes | MIT | Compression-oriented doc OCR, English/Chinese focus. |
| - | dots.ocr / dots.mocr | 1.7B LM | transformers/vLLM | sidecar | MIT + dots terms | Gated on HF (needs an account request), so not tested. |
| - | Surya OCR 2 | small | `surya-ocr` | sidecar | Apache code, OpenRAIL-M weights | 90+ languages; same weight-license issue as Chandra. Not tested (time; same vendor as Chandra). |
| - | Florence-2, GOT-OCR2, TrOCR | 0.2-0.8B | transformers | ONNX ports exist | MIT / Apache | English (+Chinese) trained, no Č Ć Ž Š Đ in practice. Skipped on language coverage, not speed. |
| - | manga-ocr, MangaLMM | | | | | Japanese-only training; no Latin hand-lettering model exists publicly. |
| baseline | PP-OCRv6 medium (RapidOcrNet) | 139 MB ONNX, CPU | .NET native | yes (in-process) | Apache-2.0 | 53.0% HR recall in 003a. |

### How each path is reached from .NET
- **Ollama** (`/api/chat` or OpenAI-compatible `/v1/chat/completions` with base64 images): plain `HttpClient`,
  no Python. Product ships or detects Ollama, stores models under `ModelsDirectory` via `OLLAMA_MODELS`. Best path.
- **llama.cpp `llama-server`** (same GGUF + mmproj files): same HTTP shape, can be bundled as one exe. Alternative to Ollama.
- **transformers-only models** (PaddleOCR-VL, olmOCR, Chandra): Python sidecar (~3-5 GB venv with CUDA torch). Cost noted; avoid unless clearly better.
- **Hunspell / word frequency**: `WeCantSpell.Hunspell` (MIT, pure .NET) reads the same `.dic/.aff`; frequency list is a text file.

### Language data for correction
- Hunspell `hr_HR` (GPL-2.0/LGPL-2.1/MPL-1.1 tri-license) and `sr-Latn` (LGPL-3+/MPL-2+/GPL-3+), from LibreOffice/dictionaries master.
  sha256 hr_HR.dic 9c517653…469d, sr-Latn.dic f5195019…1ff.
- OpenSubtitles 2018 frequency lists sr/hr/bs 50k (hermitdave/FrequencyWords; code MIT, data CC-BY-SA-4.0).
- The lettering is mostly **ekavian Serbian** (DESILO, VERNO, ZAUVEK), so `hr_HR` alone rejects many correct words; `sr-Latn` is needed.

## Mac with 48 GB unified memory (research only, not benchmarked)
Rule of thumb: usable GPU memory on macOS is ~70-75% of RAM by default (~34-36 GB of 48 GB; raisable with
`sysctl iogpu.wired_limit_mb`). Q4 weights ≈ 0.55-0.6 GB per B params plus vision tower and KV cache.

| Model | Q4 size | Fits 48 GB? | Runtimes | Expected speed per page (whole page, ~1-3k image tokens, ~300 output tokens) |
|---|---|---|---|---|
| Qwen3.6-35B-A3B / Qwen3.5-35B-A3B | ~20-23 GB | yes, comfortably | Ollama, LM Studio (MLX), mlx-vlm, llama.cpp | M4 Pro 48 GB: ~80 tok/s gen, ~700-870 tok/s prompt (oMLX community runs, text). ≈ 5-10 s/page, ~1-2 s per balloon. |
| Qwen3.6-27B / Qwen3.5-27B dense | ~17 GB | yes | same | ~15-25 tok/s gen on M4 Pro/Max class ⇒ ~20-40 s/page. |
| Qwen3-VL-32B Instruct | ~20 GB (mlx-community 4-bit exists) | yes | mlx-vlm, LM Studio, Ollama | ~20 tok/s (text Qwen3-32B estimate on M4 Max) ⇒ ~30-60 s/page. |
| Gemma 4 31B dense / 26B MoE | ~19 / ~17 GB | yes | Ollama, LM Studio, mlx-vlm | 31B dense ~15-20 tok/s; 26B MoE several times faster. |
| InternVL3.5-38B | ~22 GB | yes (tight with long context) | mlx-vlm / llama.cpp community builds; not in Ollama library | slow (dense 38B), ~10-15 tok/s. |
| Qwen2.5-VL-72B / Qwen3-VL-235B-A22B | 40+ / 130 GB | 72B Q4 does not fit with headroom; 235B no | - | not practical on 48 GB. |
| Llama 4 Scout (109B MoE), Mistral/Pixtral Large | 60+ GB | no | - | - |
| Mistral Small 3.2 24B (vision), Pixtral 12B | 14 / 7 GB | yes | Ollama, LM Studio | fast, but weaker multilingual OCR than Qwen. |

**How the Windows app would call it (still 100% local):** run Ollama on the Mac with
`launchctl setenv OLLAMA_HOST 0.0.0.0:11434` (or LM Studio "Serve on Local Network", or `mlx_vlm.server` /
`mlx-openai-server`), then the Windows app points its reader base URL at `http://<mac-lan-ip>:11434`. The
request is the same `/api/chat` or `/v1/chat/completions` call as against local Ollama, so the reader is one
`IReader` with a configurable endpoint. The API has no auth: restrict to the LAN (macOS firewall / Tailscale), and
the app must never accept a non-private endpoint, to keep the no-cloud rule. LM Studio's REST vision path had a
reported bug (vision OK via SDK, failing via `/v1/chat/completions`) — test before relying on it; Ollama is the
safer server. MLX is the fastest Apple runtime; Ollama also has an MLX engine on macOS in recent versions.

**Where a 48 GB model should beat the best 12 GB result:** the 12 GB box can already *run* the 27-35B models by
CPU offload (measured in README, slow). So the Mac adds speed, not access, for those. It adds quality only where a
model cannot be offloaded usefully on the PC: dense 31-38B models (Gemma 4 31B, InternVL3.5-38B, Qwen3-VL-32B at Q5/Q6
or Q8 instead of Q4) and longer contexts for whole-page high-res input (l4 pages at full token budget). Expected
gain is in the language prior (guessing a blurred word from context), not in seeing pixels the source does not
contain: the diacritics at ~1 px (spike 002) stay ambiguous for any model, so a bigger model mostly improves
word recall on blurred words and the diacritic guess, and raises the risk of fluent invented words. Any Mac model must
pass the same GT + invented-word checks.

## Sources
- Datalab/olmOCR-bench & OmniDocBench summaries: https://www.docsumo.com/blog/best-ocr-models , https://www.koncile.ai/en/ressources/10-open-source-ocr-tools-you-should-know-about , https://ocrrouter.ai/blog/best-ocr-model
- PaddleOCR-VL paper (109 languages, Croatian in Latin group): https://arxiv.org/abs/2510.14528 ; model card https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6
- Qwen3.5 OCRBench / CC-OCR (model card): https://dell.huggingface.co/models/Qwen/Qwen3.5-27B
- Ollama qwen3-vl tags: https://ollama.com/library/qwen3-vl:8b-instruct ; deepseek-ocr: https://registry.ollama.ai/library/deepseek-ocr ; minicpm-v4.5: https://ollama.com/library/minicpm-v4.5:8b
- GLM-OCR: https://github.com/zai-org/GLM-OCR ; dots.ocr: https://huggingface.co/dots-studio/dots.ocr ; DeepSeek-OCR: https://huggingface.co/deepseek-ai/DeepSeek-OCR
- Gemma 4 Apache-2.0: https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html , https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
- Surya / Florence-2 / GOT licenses: https://huggingface.co/datalab-to/surya-ocr-2 , https://playground.roboflow.com/models/compare/florence-2-vs-surya , https://frontend.modal.com/blog/8-top-open-source-ocr-models-compared
- Comic OCR: https://github.com/kha-white/manga-ocr , https://arxiv.org/pdf/2505.20298 (MangaLMM)
- InternVL3.5: https://huggingface.co/OpenGVLab/InternVL3_5-8B , https://arxiv.org/pdf/2508.18265
- Mac speed: https://omlx.ai/benchmarks/34vy927s , https://huggingface.co/mlx-community/Qwen3-VL-32B-Instruct-4bit , https://llmcheck.net/models/qwen-3-32b-on-m4-max/
- LAN serving: https://docs.ollama.com/api/openai-compatibility , https://mljourney.com/how-to-expose-the-ollama-api-to-your-local-network/ , https://lmstudio.ai/docs/developer/core/server/serve-on-network , https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/968 , https://github.com/cubist38/mlx-openai-server
- Hunspell hr_HR: https://chromium.googlesource.com/chromium/deps/hunspell_dictionaries/+/master/README_hr_HR.txt ; frequency lists: https://github.com/hermitdave/FrequencyWords
