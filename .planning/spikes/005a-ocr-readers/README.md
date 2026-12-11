---
spike: "005a"
idea: text-legibility
name: ocr-readers
type: comparison
validates: "Given the 6 hand-transcribed HR pages, when local OCR/VLM readers (12 GB GPU, Ollama/transformers) read them raw or Lanczos 2-4x, as whole pages, balloon crops or tiles, with and without dictionary/LLM correction, then we know which reader reads the Croatian/Serbian lettering best and at what cost"
verdict: VALIDATED
related: ["002-ocr-judge", "003a-sr-classical", "005b-segment-enhance", "005c-relettering"]
tags: [ocr, vlm, ollama, qwen, gemma, hunspell, research]
---

# Spike 005a: ocr-readers

## What This Validates
Pixel SR cannot make the lettering legible (003a-c). Can a local reader *read* it, the way Gemini did?
1. Which local reader (12 GB VRAM) reads the hand lettering best, raw or Lanczos 2-4x, page vs balloon crops vs tiles?
2. Does language-aware correction (Serbian/Croatian dictionary, local LLM) help without inventing words?
3. Which path is reachable from .NET, at what time per page and VRAM?
4. Research-only: what a 48 GB Apple Silicon Mac adds.

**Short answer: yes.** Local general VLMs via Ollama read these scans far better than PP-OCR:
**86-87% word recall and 63-71 of 84 diacritic words, against 53.0% and 12/84 for the PP-OCRv6m baseline.**
The best pipeline is a Qwen3.5-9B or Qwen3-VL-8B read plus a diacritic-only dictionary pass (+94 to +117 GT words, 0 broken).
Fusing three readers with an image-grounded pass gives the best diacritics (71/84) and the fewest invented words.
Free-form LLM correction makes things worse. Every winning path is plain HTTP to Ollama, so it is reachable from .NET.

## Research
Full ranked table, licenses, run paths, the Mac 48 GB section and sources: [RESEARCH.md](RESEARCH.md).
- Tested (Ollama 0.40.22 portable, models under the spike dir): `qwen3-vl:8b-instruct`, `qwen3.5:9b`, `gemma4:e4b`,
  `minicpm-v4.5:8b`, `glm-ocr`, `deepseek-ocr:3b`. Corrector LLM / fuser: `qwen3.5:9b`.
- Running when this was written (CPU+GPU offload, results pending, see Open items): `qwen3.6:35b`, `gemma4:26b`,
  `qwen3.6:27b`, `qwen3-vl:32b`, `qwen3.5:27b`, `qwen3-vl:8b` thinking.
- Downloaded, not yet run: PaddleOCR-VL-1.6, olmOCR-2-7B (8-bit), Chandra OCR 2 (`hf.py`). These are transformers-only, so they need a Python sidecar.
- Not tested: dots.ocr (gated on HF), Surya 2 / Chandra (OpenRAIL-M weights), Florence-2 / GOT-OCR2 / TrOCR / manga-ocr (no Croatian/Latin hand-lettering training).
- Language data: hunspell `sr-Latn` + `hr_HR` (LibreOffice, LGPL/MPL/GPL tri-licenses) and OpenSubtitles 2018 frequency lists sr/hr/bs (hermitdave/FrequencyWords, CC-BY-SA-4.0 data).
  The lettering is mostly **ekavian Serbian** (DESILO, VERNO, ZAUVEK), so `hr_HR` alone rejects correct words.
- Ollama zip `ollama-windows-amd64.zip` v0.40.22 sha256 `8c07d3b7cdc20d8d5a5e129b44f2001e1bd55a06623c448ddcfa91673103f0a8`. Model digests are in `C:\dev\tmp\comics\spikes\005a-ocr-readers\models\manifests`.

## How to Run
```bash
O=C:/dev/tmp/comics/spikes/005a-ocr-readers; PY=$O/venv/Scripts/python.exe   # venv: CUDA torch 2.11, transformers 5.27, spylls, rapidfuzz, opencv
# Ollama, localhost only, models kept in the spike dir
OLLAMA_MODELS=$O/models OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MAX_LOADED_MODELS=1 $O/ollama/ollama.exe serve &
cd .planning/spikes/005a-ocr-readers
$PY bake.py prep                                        # page variants raw/l2/l3/l4, balloon crops, tiles
$PY bake.py ollama qwen3.5:9b --name qwen35-9b --modes page,crops,tiles --vars raw,l2,l4
$PY correct.py dict qwen35-9b                           # diacritic-only dictionary pass -> reader "qwen35-9b+dict"
DERIVE_GLOB="*_raw_t*.json" $PY correct.py llm qwen3vl8b-instruct qwen3.5:9b   # LLM text correction (+llm raw, +llmg guarded)
$PY correct.py fuse qwen3.5:9b fuse-q35-9b-l4 l4 qwen3vl8b-instruct+dict:raw:tiles,gemma4-e4b:l4:tiles,qwen35-9b:l4:page
$PY bake.py score                                       # results.json + viewer.html; reads cached per image
$PY correct.py stats <base> <derived>...                # fixed / broken / new-wrong word counts
bash run_big.sh                                         # big offloaded models (resumes from cache)
```
- The GT is the shared SrJudge GT (6 HR pages, 540 words, 84 with Č Ć Ž Š Đ; git-ignored). HR_001 (350x500 cover) is read but has no GT.
- Metrics: recall = GT word multiset recall (same as SrJudge). Precision = matched / output words.
  Invented = distinct output words that appear nowhere in the page GT (immune to tile-overlap duplicates).
  CER = order-free character error: each GT word is greedily paired with its closest output word.
- Viewer: `C:\dev\tmp\comics\spikes\005a-ocr-readers\viewer.html`. It has a ranked summary, then per page the page image (click for 2x), the GT,
  every condition's text with GT words in green and non-GT words in orange, and per balloon crop the crop next to the top crop-mode readers.

## What to Expect
- `bake.py ollama` prints one line per image: time, VRAM peak, and the first 90 characters read.
- `bake.py score` prints one line per reader/var/mode, ranked by recall, then CER.

## Investigation Trail
1. **Ollama install:** the portable zip (1.7 GB, CUDA 13 runtime) runs with `OLLAMA_MODELS` pointed at the spike dir, with no installer and no service.
2. **`qwen3-vl:8b` is the thinking variant.** It ignores `think:false` and spends `num_predict` thinking, so the content comes back empty. Use `qwen3-vl:8b-instruct`.
   The first run also sat at "decoding image batch" for minutes at 16k context while a game held about 3.5 GB of VRAM. Once the right tag was in use, calls took 1-3 s.
3. **Balloon crops:** one PP-OCRv6m detector run misses whole balloons (NEEE!, NE... NE..., SIBIL?). The crops therefore use the union of the 8 cached PP-OCR line-box sets from 003a, clustered by vertical adjacency and horizontal overlap.
   A detector-free **tiles** mode was also added: an overlapping grid of 2 columns per page side x 3 rows, with 12% overlap.
4. **Tiles beat page and crops for most readers.** Crops lose words the detector missed, and their context. Tiles keep context and resolution.
   Tiles do repeat words in the overlap, so their precision is about 55%. The distinct invented-word count is the fair check.
5. **Input scale is model-specific.** Qwen3-VL-8B is best on **raw** tiles (84.1%), and upscaling hurts it (l4 tiles 79.4%). Qwen3.5-9B collapses on raw (49%) but is best at l2-l4 (82.6-84.4%).
   Gemma 4 is best at l4. The vision encoders resize internally, so a pre-upscale is not free.
6. **Dictionary pass:** first version used hunspell only. spylls' `sr-Latn` accepts junk compounds (`IŠPRICAO`), so candidates are now ranked by corpus frequency, and a known word changes only when the variant is 5x more frequent (STO → ŠTO).
7. **LLM correction** (qwen3.5:9b, text only, "fix only OCR errors"): it changed correct words. A guard was added: an LLM word is accepted only if it is a dictionary word within 2 edits of the OCR word at the same position.
8. **Fusion:** qwen3.5:9b is given the l4 page image plus 3 transcriptions (qwen3-vl raw tiles + dict, gemma4 l4 tiles, qwen3.5 l4 page) and writes one final transcription. A guarded version drops any word that is not in a candidate and not a dictionary word within 2 edits of one.
9. **Big models and LLM correction thrash Ollama** with `MAX_LOADED_MODELS=1`, because every alternating request reloads a 23 GB model. Run them strictly one after another.

## Results

### Best condition per reader (RTX 4080 Laptop 12 GB; time = mean per GT page, all crops/tiles included)
| Rank | Reader | Best var/mode | Recall (540) | Dia (84) | Precision | Invented | CER | s/page | VRAM peak* |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **qwen3.5:9b + dict** | l2 page | **86.9%** | 63 | 76.0% | 114 | **6.4%** | 6.9 + dict | 9.7 GB |
| 2 | **fusion (3 readers → qwen3.5:9b + image), guarded** | l4 page | 86.5% | **71** | **79.6%** | **92** | 7.9% | ~46 (sum of the three reads plus 8.3) | 8.5 GB |
| 3 | qwen3-vl:8b-instruct + dict | raw tiles | 86.1% | 67 | 56.0% | 171 | 6.3% | 22.1 + dict | 11.7 GB |
| 4 | gemma4:e4b + dict | l4 tiles | 84.8% | 64 | 52.0% | 214 | 6.8% | 7.6 + dict | 7.8 GB |
| 5 | qwen3.5:9b | l2 page | 84.4% | 52 | 73.9% | 128 | 6.8% | 6.9 | 9.7 GB |
| 6 | qwen3-vl:8b-instruct | raw tiles | 84.1% | 57 | 54.6% | 187 | 6.7% | 22.1 | 11.7 GB |
| 7 | gemma4:e4b | l4 tiles | 83.1% | 53 | 51.0% | 226 | 7.1% | 7.6 | 7.8 GB |
| 8 | minicpm-v4.5:8b | l2 tiles | 68.3% | 13 | 42.1% | 343 | 12.8% | 15.5 | 11.0 GB |
| 9 | glm-ocr (0.9B) | l4 tiles | 68.1% | 17 | 49.0% | 264 | 12.5% | 7.2 | 6.5 GB |
| 10 | ppocrv6m + dict (baseline + dict) | raw page | 58.1% | 42 | 58.8% | 206 | 21.2% | 6.5 CPU | 0 |
| 11 | **PP-OCRv6m (003a judge, baseline)** | raw page | 53.0% | 12 | 53.6% | 226 | 22.6% | 6.5 CPU | 0 |
| 12 | deepseek-ocr:3b | l4 tiles | 26.5% | 7 | 2.8% | 885 | 43.7% | 28.7 | 10.8 GB |

\* The VRAM peak is total GPU memory, including about 3.5 GB held by other apps (desktop and a game). The dict pass costs ~10-15 s/page in Python spylls. In .NET it is a hash lookup, so its cost there is negligible.

### Correction (Step 3): does it invent words?
| Correction | On | GT words fixed | GT words broken | New wrong words |
|---|---|---|---|---|
| **Dictionary, diacritic-only** (frequency-ranked) | qwen3-vl raw tiles / gemma4 / qwen3.5 / PP-OCRv6m | +117 / +100 / +94 / +28 | **0 / 0 / 0 / 0** | mostly misreads that gained a diacritic (e.g. a wrong word re-accented); distinct invented words fall (187 → 171) |
| LLM free text (qwen3.5:9b) | qwen3-vl raw tiles | +4 | **-8** | 56 |
| LLM guarded (dict + ≤2 edits) | qwen3-vl raw tiles | +5 | 0 | 21 |
| Fusion with image, guarded | 3 readers | recall 86.5%, dia 71/84 (best), invented 92 (lowest) | - | - |

- **The dictionary pass is the clear win.** It only swaps C/Č/Ć, S/Š, Z/Ž, D/Đ, so it cannot add a word, and it lifts diacritic recall by 10-15 words on every reader.
- **Free-form LLM correction is harmful:** it "normalises" correct words. Use it only behind the guard, where it adds about 1% and nothing more. It is not worth a second model.
- **Fusion with the image** is the most faithful output (best precision, fewest invented words, best diacritics), at about 6x the time of a single read.

### Surprises
- General VLMs beat dedicated document-OCR models by 15-60 points. GLM-OCR and DeepSeek-OCR are trained on clean documents: they drop diacritics and DeepSeek-OCR loops on tiles.
- Qwen3-VL reads the 350x500 cover (HR_001) almost perfectly, including »ZLATNE SERIJE«, from raw pixels. PP-OCR could not read the diacritics.
- Upscaling first *hurts* Qwen3-VL and helps Qwen3.5/Gemma: tune the input scale per model.
- The 84 GT diacritic words are no longer unreadable. Spike 002 called the ~1 px carons "the source limit". A language-model reader plus a dictionary recovers 63-71 of them, so the limit was the reader, not only the pixels.
- Remaining errors are mostly on 049 (heavy degradation, SFX) and on proper names / hyphenated splits.

### What this means for the product (.NET reachability)
- **Default reader:** Ollama `qwen3.5:9b` (or `qwen3-vl:8b-instruct` on raw tiles) through `HttpClient` → `/api/chat` with base64 PNG. Then a diacritic-only dictionary pass with `WeCantSpell.Hunspell` (MIT, pure .NET) plus the sr/hr/bs frequency list. No Python.
- **Quality mode:** run 2-3 readers plus image-grounded fusion with the guard (about 45-60 s/page on 12 GB). That is within the "minutes per page is fine" budget.
- Treat Ollama as an external local runtime with models under `ModelsDirectory` (via `OLLAMA_MODELS`). A remote Mac endpoint is the same API (RESEARCH.md); only private-network endpoints may be accepted.
- The PP-OCR judge (QA-05) stays useful as the cheap in-process check. The reader for re-lettering (005c) should be the VLM pipeline.

### Open items (not blocking)
- Big offloaded models (`run_big.sh`, still running): qwen3.6 35B-A3B, gemma4 26B, qwen3.6 27B, qwen3-vl 32B, qwen3.5 27B, and qwen3-vl 8B thinking. Re-run `bake.py score` when `run_big.log` shows `ALLDONE`, and add their rows. Prior from published benchmarks: +2-5 points recall from the bigger language prior, at about 5-20x the time.
- PaddleOCR-VL-1.6 / olmOCR-2 / Chandra-2 (`hf.py`, weights downloaded): sidecar-only paths, a lower priority after the doc-OCR models' showing.
- This is not a comparison with Gemini on the same pages: no cloud call is allowed. The user's Gemini result is anecdotal.
