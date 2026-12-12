---
spike: "005c"
idea: text-legibility
name: relettering
type: comparison
validates: "Given the 005a best reader (3-reader fusion + diacritic dictionary) per balloon, when balloons are cleaned with the 005b text mask (paper fill, or LaMa ONNX) and the read text is re-typeset at archival resolution in an OFL comic font matched to the original size, line breaks and centring, then the page is more legible (PP-OCRv6m AND qwen3.5:9b+dict recall) than Lanczos without carrying reader errors or breaking the layout"
verdict: PARTIAL
related: ["005a-ocr-readers", "005b-segment-enhance", "003a-sr-classical"]
tags: [text, typeset, inpaint, lama, ocr, vlm, font, translation]
---

# Spike 005c: relettering

## What This Validates
Can a Gemini-style pipeline (read the balloon, erase it, typeset the text again) make the 350-px HR scans more legible than Lanczos, while staying faithful to the words and the layout?

**Short answer: the machinery works end to end, locally, but on these scans the re-lettered pages read *worse* than plain Lanczos on the VLM judge and no better on PP-OCR.**
- Read-back (qwen3.5:9b + dict, 005b protocol): Lanczos 85.6%, full re-letter 77.2-80.2% depending on font, re-letter of low-confidence balloons only 81.3%, of confident balloons only 84.1%.
- PP-OCRv6m: Lanczos 51.3%, re-letter Comic Neue 52.0% (+3 words), Patrick Hand 50.2%, Shantell Sans 41.1%.
- The typeset text itself (the fused per-balloon read) scores 85.4% recall, 70/84 diacritics against the GT. So re-lettering can at best reproduce the reader. Its errors (75 non-GT words out of 538 typeset on GT pages) are printed *crisply*, and the layout step loses about 5 more points.
- **Key safety finding:** qwen3-vl-8b hallucinates whole fluent sentences on crops with no lettering (the same "ČAK I U NAJVEĆEM ZATVORU…" and "ZAŠTO NE MOŽEŠ DA SE OSJEĆAŠ BOLJE?" on several pages). 005a's fusion guard keeps them, because one reader produced them. Re-lettering would print invented dialogue onto the art. A gate is mandatory: a balloon needs a confirmed 005b text box, and at least half of its words must be backed by 2+ readers. It removed 22 of 70 balloons, including all the hallucinated ones.

## Research
- **Reader:** 005a crop reads, cached: `qwen3vl8b-instruct+dict` raw, `gemma4-e4b+dict` l4, `qwen35-9b+dict` l2. Plus one new image-grounded fusion call per balloon (qwen3.5:9b, l4 crop, prompt keeps line breaks, hyphens and punctuation). Then a token-wise version of 005a's guard (punctuation survives), then the diacritic dictionary. Agreement = mean number of readers backing each final word, divided by 3.
- **Clean:** 005b `text_boxes` (detector union, 2-run agreement, ≥50% paper). Erase area = boxes + 0.22 line heights.
  - Protected: dark blobs outside the tight boxes larger than a caron, solid black art (it survives an opening wider than a letter stroke), and outline ink entering a box, grown geodesically ~0.6 cap.
  - Also removed: multi-line detector boxes, and boxes split across two paper components (they span a gutter).
  - Fill: normalised blur of the surrounding paper plus matched grain.
- **LaMa:** `Carve/LaMa-ONNX` `lama_fp32.onnx` (big-lama, Apache-2.0), https://huggingface.co/Carve/LaMa-ONNX, sha256 `1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6`, 208 MB, 512x512 fixed input.
  - **It fails on DirectML** (ORT-DML 1.24.4: `MatMul … ffc/convg2g/fu/rttn` "The parameter is incorrect", even with graph optimisations off).
  - CPU works at 3.4 s per 512² tile.
- **Fonts** (all OFL, github.com/google/fonts; coverage checked with fontTools for Č Ć Ž Š Đ č ć ž š đ » « „ “ ” – …):

  | Font | Coverage | SHA-256 prefix | Use |
  |---|---|---|---|
  | Comic Neue | full | `a0ee5a37` (Regular) | default |
  | Shantell Sans (variable, wght 450) | full | `d98a7913` | tested |
  | Patrick Hand | full | `0f173b3e` | tested |
  | Kalam, Comic Relief, Caveat Brush, Mansalva | full | | not run |
  | Gochi Hand | no ČĆĐ | | excluded |
  | Architects Daughter | no Đ | | excluded |

  The lettering is condensed all-caps, mono-weight, with bold italic for emphasis. No OFL font matches it closely.
- **Typesetting:**
  - Line slots come from the PP-OCR line boxes: the median box per printed line, grouped by the enclosing paper component, which separates balloons. Caps = 0.62 × box height, and the baseline sits on the original line.
  - Line widths are matched with a horizontal scale clamped to 0.75-1.3, and stroke weight with Pillow's faux bold. Ink colour comes from the original.
  - If the reader's line breaks differ from the slots, the text is re-split to the original line widths (DP).
  - A greedy reflow into the balloon shape is the fallback, and it is the same routine translation needs.

## How to Run
```bash
O=C:/dev/tmp/comics/spikes/005c-relettering; PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe   # + fonttools, onnxruntime-directml
# Ollama as in 005a (OLLAMA_MODELS=<005a>/models), needed for read and vlm
cd .planning/spikes/005c-relettering
$PY reletter.py read            # per-balloon fusion -> $O/reads.json (prints balloon-read recall vs GT)
$PY reletter.py build           # -> $O/cand/<variant>/<Id>.png, $O/crops/, $O/layout.json  (ONLY=HR_010 for one page)
# SrJudge contract needs every target: copy 003a lanczos PNGs for IT/SY into each cand dir, then
J=C:/dev/tmp/comics/spikes/shared/build/bin/SrJudge/Release/net11.0/win-x64/SrJudge.exe
$J score --inputs C:/dev/tmp/comics/spikes/003a-sr-classical/inputs --out $O/score --model v6m lanczos=<003a>/cand/lanczos rl-comicneue=$O/cand/rl-comicneue ...
$PY reletter.py vlm             # 005b read-back protocol -> $O/vlm.json
$PY reletter.py summary; $PY reletter.py viewer   # -> $O/summary.json, $O/viewer.html
```
- Viewer: `C:\dev\tmp\comics\spikes\005c-relettering\viewer.html`. It has the summary, then per page a synced-scroll side by side of any two variants (original Lanczos vs re-letter by default, with zoom). Below that is the VLM read-back of the re-letter, then a per-balloon gallery: raw source pixels, Lanczos, cleaned, the three fonts, LaMa, the read text with non-GT words in orange, agreement and layout mode, the 3 reader inputs, and the reason when a balloon was not re-lettered.
- SrJudge synced viewer with PP-OCR text: `$O/score/viewer.html`. Logs: `build.log`, `score.log`.

## Investigation Trail
1. **Read step:** 70 balloon blocks from 005a `crops.json`, fusion 0.3-5.5 s per balloon. Balloon-read recall is 85.4% with 70/84 diacritics, equal to 005a's page fusion (86.5%, 71/84).
   The fuser sometimes drops all line breaks (caption HR_010_c05 came back as one line). It also "normalises" names (ŠKOT- / LAND JARDU became ŠKOTLANDIJI).
2. **Hallucinated balloons** (see top) led to the gate. Gate outcome on 70 blocks: 48 re-lettered; 12 "no confirmed text box" (art false positives, every qwen3-vl hallucination among them); 8 single-reader reads (real but garbled text such as `DOĐI, LOUBAVI!`, page numbers); 2 empty.
3. **Cleaning took five iterations.** These balloons are packed: lines 8 source px apart, letters 1-3 source px from the outline, faint outlines that break into fragments at any threshold.
   - Enclosed holes alone missed grey Lanczos-blurred letters (ghosts).
   - Whole padded boxes erased hair and outlines.
   - Multi-line and cross-gutter detector boxes erased gutters.
   - The final mix of protections works on most balloons. Some top or side outlines are still lost where text touches them (HR_010_c07, visible in the viewer).
4. **Line geometry:** ink-profile cap heights were unusable on grey lettering, because horizontal bars dominate the row profile. Detector-box geometry is robust.
   Grouping slots by geometry interleaved neighbouring balloons. Grouping by the enclosing paper component fixed it.
   Final layout modes on 48 balloons: 35 band (reader line breaks = printed lines), 10 band-split (re-split to printed widths), 2 reflow, 1 failed (original kept).
5. **LaMa vs paper fill:** on white balloons LaMa is visibly worse. It smears the neighbouring ink into the hole at 512-px working resolution, and both readers lose about 3-4 points against the paper fill. Paper fill is the right default for balloons. LaMa only makes sense for text over art, and the 005b mask does not select any (it requires ≥50% paper).

## Results

### Readability (HR = 6 GT pages, 540 words, 84 diacritic words)
| Variant | Balloons re-lettered | PP-OCRv6m HR | PP dia | PP pages < raw | VLM | **VLM + dict** | VLM+dict dia | VLM invented |
|---|---|---|---|---|---|---|---|---|
| raw | - | 53.0% | 12 | - | - | - | - | - |
| **lanczos (original pixels)** | 0 | 51.3% | 9 | 3 | 83.7% | **85.6%** | 62 | 112 |
| rl-comicneue (full) | 48 | **52.0%** | 10 | 2 | 75.9% | 78.3% | 57 | 128 |
| rl-shantell (full) | 48 | 41.1% | 2 | 4 | 74.3% | 77.2% | 56 | 134 |
| rl-patrick (full) | 48 | 50.2% | 9 | 3 | 77.6% | 80.2% | 60 | 134 |
| rl-comicneue-low (agree < 0.85 only) | 21 | 51.9% | **12** | 2 | 78.7% | 81.3% | 60 | 103 |
| rl-comicneue-conf (agree ≥ 0.85 only) | 27 | 48.3% | 6 | 4 | 82.8% | 84.1% | 61 | 103 |
| rl-comicneue-lama (full, LaMa fill) | 48 | 48.3% | 6 | 3 | 72.4% | 75.4% | 52 | 110 |
| clean (erased, nothing typeset: mask check) | 48 | 2.2% | 0 | 5 | - | - | - | - |

- The `clean` row confirms the mask removes almost all lettering in the 48 balloons (PP-OCR recall drops to 2.2%).
- **Ceiling:** the typeset text is the fused read, 85.4% recall and 70/84 diacritics. A perfect typesetter would make PP-OCR read about that, not 52%. PP-OCR barely benefits because Comic Neue at 50-60 px cap is not easier for it than the soft original. Shantell's informal shapes hurt it a lot (2/84 diacritics: its carons are small strokes).
- **The VLM reads the original better than our typesetting of its own reading.** Lost words come from the compromises in layout fidelity: 99 of 186 line scales hit the 0.75/1.3 clamp, so lines are squeezed or stretched. Band-split puts words on the wrong line when the reader's text has a different word count than the print. A few balloons are fused to their outline. HR_010 holds up best (189-208/227), and HR_012 / HR_049 are worst, where the reads are weakest.
- Time per page (clean + LaMa + 3 fonts, Python CPU): 11-70 s, plus the per-balloon fusion (~1.5 s/balloon on GPU). Cost only.

### Errors carried from the reader
- On GT pages, 75 of 538 typeset words (14%) are not in the page GT, and they are now printed in clean type. Examples per balloon are in the viewer, in orange.
  - Misreads: `DESLO`, `MISLJE`, `REŠLJE`, `KUĆKUJA`, `BILISAM`, `OPASN`, `PRETENI`, `50M`
  - Normalisations: `ŠKOTLANDIJI` for ŠKOTLAND JARDU, `DJON` for DŽON
  - Ijekavian slips: `ČOVJEK`
  - Hyphen fragments split differently: `SKOT`, `JEM`
- The original pixels let a human re-read a doubtful word. Re-lettering removes that chance and replaces a soft *correct* glyph with a crisp *wrong* word. This is the same "invented glyph" failure the project rule forbids (restoration-priorities: fidelity wins over crispness), only at the word level.
- The `-low` / `-conf` split shows the tension directly. Low-agreement balloons are the hard-to-read ones, where re-lettering would help a human most. They are also the ones with the most reader errors. Re-lettering them reads 81.3% back, against 85.6% for their original pixels.

### Layout fidelity
- 45/48 balloons keep the printed line structure (35 exact, 10 re-split to printed widths). Mean bbox IoU of new vs original text ink is 0.73. Faux bold is used on about half the balloons to match the ~1 source px stroke.
- Look (viewer): Comic Neue and Patrick Hand at matched size and line breaks look like a clean reprint where cleaning succeeded. Failures are easy to spot:
  - squeezed lines
  - lost outline segments
  - flat-filled patches on grey, noisy paper
  - SFX (BANG!, AAARGH!) set in a dialogue font
  - the bold-italic emphasis (`NE!`, `MORAŠ ME UBITI!`) not reproduced, because no style detection was built

### Surprises
- The re-lettered page loses to the original on the very reader that produced the text. A 9B VLM reads the soft 1987 hand lettering in context better than it reads our crisp re-typeset version of its own output.
- LaMa (the default inpainter in manga-translation tools) is worse than a trivial paper fill on white balloons, and it does not run on DirectML.
- The most valuable output of this spike is the hallucination gate, not the lettering.

### How the same machinery serves translation (Phase 6)
Translation needs this whole chain, and for translation the reader-error and fidelity objections mostly disappear, because the output is new text anyway:
- read per balloon (005a fusion)
- gate (no hallucinated balloons)
- erase (`clean_block`, paper fill)
- translate the guarded read with the local LLM
- set the result with `reflow()`: greedy breaking into the balloon interior, shrinking the cap until it fits

The band/slot geometry gives the target cap height, ink colour and stroke weight, so translated text matches the page's lettering scale.

Work still needed for Phase 6:
- a better balloon-interior estimate for reflow (fragile on open balloons)
- emphasis/SFX style detection
- a font closer to condensed comic caps
- a per-balloon review UI for gated or low-agreement balloons

The `.NET` path is all reachable:
- Ollama HTTP for reading and translating
- OpenCvSharp for masks and fill
- SkiaSharp or HarfBuzzSharp for text rendering, with OFL fonts shipped under `ModelsDirectory`
- LaMa only if needed, on the CPU EP

### What this means for the product
- **Do not re-letter by default in restoration (Mode A).** Readability drops (VLM 85.6% to 78-80%) and reader errors become printed words.
- Re-lettering is viable as an **opt-in "reprint look"** only with the gate, per-balloon review of low-agreement balloons, and the original kept alongside. It is also the **core of Phase 6 translation**, which should reuse `read → gate → clean → reflow`.
- For legibility in restoration, the better product is the 005a reading surfaced as text: a searchable overlay or sidecar transcript, plus the QA metric. It does not replace the pixels.
