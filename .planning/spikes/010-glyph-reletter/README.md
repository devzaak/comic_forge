---
spike: "010"
idea: text-legibility
name: glyph-reletter
type: comparison
validates: "Given the 007a fused read (verified = unanimous entropy-0 lexicon words, plus 007b 3-model-agreed corrections at H > 0.5), the 009 whole-issue glyph bank (6695 instances) and the 009 template-DP cells, when only the verified words are erased and re-lettered with the letterer's own fused prototypes at the original baseline/spacing (soft, unsharp, Richardson-Lucy, pen-line level set), and every other pixel stays the original Lanczos page, then the VLM+dict read-back of the page is >= the original pixels (85.6%), diacritics rise above 62-71/84, no wrong words are printed, and the look stays faithful"
verdict: PARTIAL
related: ["005a-ocr-readers", "005c-relettering", "007a-tta-consensus-read", "007b-grounded-correction", "008-glyph-bank", "009-synth-verify"]
tags: [text, typeset, glyph, relettering, deconvolution, diacritics, vlm]
---

# Spike 010: glyph-reletter

## What This Validates
005c re-lettered whole balloons in an OFL font. The pages read worse (78-81% vs 85.6%), and reader errors were printed in clean type. 010 changes three things:
1. **Only verified words** are re-lettered, and every other word keeps its original pixels.
2. **The letterer's own glyphs** (009 bank prototypes) replace the font.
3. **The original geometry** comes from the 009 template-DP cells, so baseline, spacing and line breaks are untouched.

Does the re-lettered page read at least as well as the original? Can the soft prototypes be sharpened toward a pen line without inventing shape?

**Short answer: the selection is safe and the glyphs are legible, but the whole page reads worse. Verdict: PARTIAL.**
- **Safe selection:** 249 words re-lettered (40% of the 630 output words on the 6 GT pages). Only **4 printed words are not in the page GT (1.6%)**, against 75/538 (14%) for 005c. 38 of the words carry diacritics.
- **Glyphs read as well as the original at balloon level.** Each balloon holding re-lettered words was cropped and read (qwen3.5:9b, 005a crop prompt, 2x raw, + dict):

  | Glyph style | Re-lettered GT words read | Diacritics |
  |---|---|---|
  | original | 221/245 (90.2%) | 29/37 |
  | JPEG-q90 noise control | 221/245 | 30/37 |
  | Richardson-Lucy | **222/245 (90.6%)** | **33/37** |
  | unsharp | 221/245 | 32/37 |
  | soft | 214/245 | 30/37 |
  | pen line | 194/245 | 29/37 |
- **Page read-back (the gate) fails for every variant:** 77.4-79.4% for soft, unsharp and pen, against 85.6% for the original. RL scores 65.2%, with malformed reads: a repetition loop on HR_012, and HR_010 broken into 65 short lines. Diacritics are 47-61/84 against 62/84.
  - The page judge is chaotic. An invisible JPEG-q90 re-encode moves single pages by ±7-9 words (total 84.8%), and 3 changed words on HR_012 sent RL into a loop.
  - Still, the -6 to -8 point drops are well beyond that floor. 23-33 of the broken GT words are re-lettered words that the crop read gets right.
  - So the whole-page reader is hurt by the *mix* of re-lettered and original words. The glyphs themselves are not the problem.
- **Cost:** 2.3 s/page on CPU for soft, unsharp and pen, 3.2 s/page for RL. This comes on top of the upstream 007a reads (~61 s/page), 007b (H > 0.5 words, 3 models: ~20 s/word on the large models) and the 009 bank (≈2.5 h CPU once per issue).

## Research
- No new external dependencies, no downloads, CPU OpenCV only for the build. Ollama (already running, not restarted) is used only for the read-back.
- **Reused inputs:**
  - 009 `verify.pkl`: 007a fused words with entropy and candidates, located on printed slots by PP-OCR text fuzzy-match, with template-DP cells
  - 009 `bank_1.pkl`: 27 letters, 6695 instances, from non-GT pages only
  - 007b `answers/`: the 3 models in forward order
  - 008 `letter_ink` and `init_map`; 009 `refine`, `clean_proto` and `fit_line`
  - 005b `cmd_vlm` read-back protocol; 005a `bake` / `correct` scoring and the `PROMPT_CROP` prompt
- **Sharpening options. Each is a monotone map of the fused prototype, or a deconvolution by the scan PSF the bank was fused under, so none adds a stroke:**

  | Style | Method | Result |
  |---|---|---|
  | soft | prototype as fused, ink units | faithful but pale and greyer than the original; crop read -7 words |
  | unsharp | P + (P − G(P, PSF)) | slightly crisper; ties the original |
  | **rl** | Richardson-Lucy, 20 iterations, Gaussian PSF 0.6 src px (009 per-page PSF 0.5-0.75) | crisp, closest to a pen line, M/N diagonals intact; best crop read and diacritics |
  | pen | anti-aliased level set whose area equals the prototype's ink mass / solid-ink density 1.2 | breaks thin diagonals (M reads as `\/\/`, `SA\/\/O`); -27 words |

## How to Run
```bash
cd .planning/spikes/010-glyph-reletter
sh run.sh        # selftest -> build (all variants, ~2 min CPU) -> vlm (page read-back, 9 variants x 6 pages) -> score -> viewer
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe
$PY reletter.py crops     # balloon-crop read-back, 6 variants x 70 blocks (~6 min, cached)
# noise control page set: see Investigation Trail step 6 (cand/jpeg90), then: $PY reletter.py vlm jpeg90; score; viewer
```
Outputs go to `C:\dev\tmp\comics\spikes\010-glyph-reletter\`:
- `cand/<variant>/HR_*.png`
- `build.json`: words, boxes and timings
- `vlm.json`, `crops.json`, `results.json`
- `viewer.html`: the tables, synced side-by-side crops of original vs all variants per page, and word cards (original | soft | pen) with printed-not-in-GT words in orange
- logs

The GT (shared SrJudge, git-ignored) is read only in `score`, `crops` (scoring only) and `viewer`.

## Investigation Trail
1. **Selection.**
   - `h0`: located 007a words with entropy 0 that are lexicon words.
   - `h0c`: `h0` plus the 007b safe corrections: 40 qualify (3 models agree, lexicon, H > 0.5), and 4 of them land on a located line with all letters in the bank.
   - `h03c`: entropy ≤ 0.3.
   - `all`: every located word, as a control.

   HR_012 (the two-page spread) has **0 unanimous words**, because 007a's votes split there. h0c re-letters nothing on it except the 3 corrections.
2. **First render:**
   - the erase box cut letters in half: slot bands are cap + margin and nearly touch (pitch ≈ 1.04 slot caps)
   - the normalised-blur paper fill went black or white where no paper was near
   - the outline was erased, because `letter_ink` was run on a window only as wide as the word, so the outline segment looked like a letter

   Fixes:
   - neighbour bands clip the erase box only at their own edge
   - the paper fill uses only paper pixels, falling back to the box median
   - `letter_ink` runs over the whole line ±1 cap
3. **Punctuation:** 007a words carry no punctuation, so the DP cells absorb `...` and commas. Erasing the cell box ate them.
   The erase is now restricted to old ink under the *refined glyph support*: the soft render > 0.08, grown 0.6 src px. Dots and commas survive.
4. **Mask check (`h0c-erase`, nothing drawn):** page read-back falls to 41.3% (HR_010 217 → 65). The erase removes the verified lettering, so the variants really test the new glyphs.
5. **Look** (viewer):
   - Spacing, baseline and line breaks match the print exactly, which is the 005c failure fixed.
   - Remaining defects:
     - the soft and unsharp glyphs are **lighter** than the surrounding original ink
     - a faint light **halo** comes from the paper fill around each word
     - lines that are half re-lettered look patchy
     - an occasional ghost of an accent where the neighbouring band clips the erase box (Ž in `MOŽEŠ`)
   - RL looks like a clean reprint in the letterer's hand.
6. **Judge noise.** h0-soft and h0c-soft differ by one word on HR_010, yet the read-back moved 205 → 188. An identical image gives the identical read (temperature 0). A JPEG-q90 copy of the original pages (cand `jpeg90`) gives 84.8%, with pages moving -9 to +7.
   The page read-back is therefore a chaotic per-page judge with about ±1-2 points of noise in total. A balloon-crop read-back (`crops`) was added to measure the glyphs locally.

## Results

### Page read-back (005b protocol: qwen3.5:9b, page at 2x raw, + dict; 6 GT pages, 540 words, 84 diacritic words)
| Variant | VLM+dict | Dia /84 | Invented | Re-lettered | Corrected | Printed not in GT | GT words broken / gained (in re-lettered words) | s/page |
|---|---|---|---|---|---|---|---|---|
| **original (Lanczos)** | **85.6%** | **62** | 112 | 0 | - | - | - | - |
| jpeg90 (noise control) | 84.8% | 62 | 109 | 0 | - | - | - | - |
| h0-soft | 79.4% | 56 | 139 | 245 | 0 | 3 | 36 (23) / 5 (0) | 2.3 |
| h0c-soft | 77.6% | 56 | 154 | 249 | 4 | 4 | 56 (32) / 14 (2) | 2.3 |
| h0c-unsharp | 78.7% | 58 | 144 | 249 | 4 | 4 | 43 (23) / 8 (1) | 2.3 |
| h0c-rl | 65.2%* | 47 | 118 | 249 | 4 | 4 | 106 (48) / 10 (1) | 3.2 |
| h0c-pen | 77.4% | 53 | 160 | 249 | 4 | 4 | 52 (31) / 10 (1) | 2.3 |
| h03c-rl | 79.4% | 61 | 143 | 349 | 4 | 22 | 47 (33) / 17 (4) | 4.2 |
| all-rl (control) | 75.4% | 56 | 142 | 466 | 4 | 49 | 61 (50) / 18 (15) | 5.3 |
| h0c-erase (mask check) | 41.3% | 25 | 114 | 249 erased | | | 184 / 19 | 2.3 |

\* The RL page reads are malformed:
- HR_012 fell into a repetition loop (37/100 against 73/100), with only 3 words changed on that page.
- On HR_010 the reader broke the page into 65 short lines instead of 22 and returned fewer words (166/227 against 217).

Without HR_012, RL still scores 71.6% (315/440), against 77.0% for h0c-soft. Crisp glyphs mixed into soft originals disturb the page reader the most.

### Balloon-crop read-back (70 blocks holding h0c words; 245 re-lettered GT words, 37 with diacritics)
| Variant | Read | Dia |
|---|---|---|
| original | 221 (90.2%) | 29 |
| jpeg90 | 221 | 30 |
| soft | 214 (87.3%) | 30 |
| unsharp | 221 (90.2%) | 32 |
| **rl** | **222 (90.6%)** | **33** |
| pen | 194 (79.2%) | 29 |

Per page, RL minus original: HR_002 0, HR_003 0, HR_010 +3, HR_012 +1, HR_025 −3, HR_049 +3. The noise control moves single pages by ±1 at crop level.

### Surprises
- **The glyphs pass locally and fail globally.** In balloon context, RL-sharpened prototypes read as well as the original pixels and resolve more diacritics (+4/37, which matches 008's accent SNR finding). On the whole page, the same words lose 23-48 GT hits. The likely cause is that a page-level VLM reads a page of mixed lettering worse: a lighter, cleaner word next to a soft original one.
  - This is an inference: the page judge was not probed further, for example on a page with every word re-lettered at matched darkness.
- **Pen-line thresholding invents nothing but destroys:** a mass-preserving level set breaks the thin diagonals that fusion blurred most.
- **Verified words are what the reader already reads.** Re-lettering them cannot raise read-back much, because the gain is limited to diacritics. The words that need help (high entropy) are exactly the ones that cannot be verified, which is 005c's tension, now quantified: `all-rl` prints 49 wrong words.
- **007b's safe corrections barely reach the page.** Of 40, only 4 land on a located printed line with all letters in the bank.

## What this means
- **Do not ship glyph re-lettering as a restoration default.** It fails the read-back gate (-6 to -8 points vs the original), even though it prints almost no wrong words (1.6%).
- **The ingredients are sound and reusable:**
  - verified-word selection (98% precise)
  - template-DP geometry (spacing and baseline faithful)
  - RL-deconvolved bank prototypes, the best sharpening: crop read ≥ original, diacritics 33 vs 29/37, no invented strokes

  These fit an opt-in "clean reprint" preview, or Phase 6 translation lettering in the letterer's own hand.
- **Next, if re-lettering is retried:**
  1. match ink darkness and stroke weight per word (gain-fit the render to the observed ink) and add paper grain to the fill, to remove the halo
  2. re-letter whole lines or whole balloons rather than single words, so no line mixes two styles
  3. judge with a less chaotic protocol (crop read-back, or several page reads)
  4. widen location coverage (75% of words) so that the 007b corrections land
