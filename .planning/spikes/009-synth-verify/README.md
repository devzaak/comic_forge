---
spike: "009"
idea: text-legibility
name: synth-verify
type: comparison
validates: "Given the 007a fused read with its 8 TTA readings plus 005a diacritic dictionary variants as per-word candidates, and a glyph bank rebuilt from whole-issue entropy-0 labels (GT pages excluded), when each candidate is re-fitted by template DP, rendered from bank prototypes at the fitted pose, blurred by an estimated PSF and scored against the crop, then picking the best-scoring candidate lowers the wrong-word rate (005c 75/538, 007a 157/630) without lowering recall (87.6%), raises diacritics above 71/84, and the synthesis score is a useful verifier (AUROC, alone and with 007a entropy)"
verdict: INVALIDATED
related: ["005a-ocr-readers", "005c-relettering", "006-lit-review", "007a-tta-consensus-read", "008-glyph-bank", "010-glyph-reletter"]
tags: [text, glyph, verify, analysis-by-synthesis, template-dp, opencv, diacritics]
---

# Spike 009: synth-verify

## What This Validates
006 lead 3 (analysis by synthesis): render each reader hypothesis with the letterer's own glyphs and keep the one that best explains the pixels.
1. Step 1: can the 008 glyph bank be rebuilt from whole-issue labels (007a `issue/reads.json`, entropy-0 words), with the GT pages excluded, and how many Č Ć Ž Š Đ does it get?
2. Step 2: does the synthesis score pick better candidates than 007a's vote, without losing recall, and is it a useful wrong-word detector?

**Short answer: the bank rebuild works (7-25x more diacritic instances than 008). The synthesis verifier does not. At this scan resolution, rendering the right word explains only about 30% of the crop variance, so the score cannot separate the candidates. Verdict: INVALIDATED (as a chooser and as a verifier).**
- **Bank (44 non-GT pages, 0 GT labels):** 6695 instances in 27 letters after the rank test. **Š 102, Č 55, Ć 52, Ž 43, C 26, Đ 10.** 008 had Š 14, Ć 7, Č 4, Ž 3, C 3, Đ 0 from 7 pages.
- **Chooser:** no setting beats 007a.
  - With tau = 0 (always take the best-fitting candidate), the wrong words go from **157/630 to 164/630**, recall drops from 87.6% to 86.3%, and diacritics stay at 63/84. Of 41 switches on words with entropy > 0, 7 fix a word (4 with diacritics) and 16 break one (6 with diacritics).
  - With tau 0.05-0.2, it changes nearly nothing: 157/630, recall 87.6%, diacritics 64/84 (+1).
  - It never approaches 005c's 75/538 (14%), nor 71/84 diacritics.
- **Verifier AUROC** (is the 007a word wrong? 472 located words, 79 wrong):
  - synthesis fit (MSE/variance) **0.549**
  - candidate margin 0.651
  - 007a entropy 0.791 on the same words
  - entropy + margin 0.791, entropy + fit + margin 0.759
  - Adding synthesis does not help entropy, and sometimes makes it worse.
- **Upper bound:** 95 of the 157 wrong 007a words have the GT word in their candidate set. A perfect chooser could therefore remove up to 95 errors. The candidates are good enough; the scorer is the failure.

## Research
- 006 RESEARCH lead 3: analysis by synthesis / render-and-compare verification. 008 README "What this means": rebuild the bank from whole-issue labels, replace the profile cuts with a template DP, keep the rank test.
- No downloads, no GPU and no Ollama: CPU OpenCV and the 005a venv only. The detector runs for the 44 new pages reuse SrJudge (RapidOcr PP-OCR v6m + v5 on raw + 3 upscales, the same 8-run union as 005b).

| Approach (line location) | Result | Status |
|---|---|---|
| Template-DP explained fraction of each reader line on each printed slot | wrong text still explains 0.3-0.57 of the ink, right text 0.4-0.7: not separable; 4/249 words placed on HR_010 | dropped |
| Same, as a block-level split DP (reader lines are whole balloons) | same separability problem, 208 s/page | dropped |
| **Fuzzy match of reader token spans to the PP-OCR detector's own slot text (diacritics folded), then template DP for the cells** | 208/249 words placed on HR_010 in 8 s; the rank test still gates the labels | **chosen** |

## How to Run
```bash
cd .planning/spikes/009-synth-verify
# once: 50 pages from the issue CBZ folder -> OUT/pages/HR_NNN.png (identical to 003a inputs for the 7 HR pages),
# then SrJudge score --model v6m|v5 on OUT/det/inputs + cand/{linear,cubic,lanczos} (~2 min/page/model, CPU)
sh run.sh     # selftest; lines 0 -> bank 0 -> lines 1 -> bank 1 -> verify 1 -> score -> viewer   (~2.5 h CPU)
```
All outputs go to `C:\dev\tmp\comics\spikes\009-synth-verify\`: `lines_*.pkl`, `bank_*.pkl`, `verify.pkl`, `results.json`, `viewer.html`, and the logs. The GT (shared SrJudge, git-ignored) is read only in `score` and `viewer`.

## What to Expect
- `lines_r.log`: one row per page with the slots, the reader lines, the words placed and the median fit.
- `bank_r.log`: the raw instance counts, the rank-test rounds (top-1/top-3 and the rejected lines), then the final N per letter.
- `verify.log`: per GT page, the words placed and the PSF chosen.
- `score.log`: the config table and the AUROCs.
- `viewer.html`:
  - the results and AUROC tables
  - bank N per round, and the diacritic prototypes
  - per GT page, one card for every word where the verifier disagrees with 007a or 007a is wrong: the observed crop, the render of the 007a word and the render of the best candidate, with GT hits in green

## Investigation Trail
1. **Data:** the 007a whole-issue reads are page-level, and HR_NNN is page NNN of the issue (pixel-identical). The GT pages (002 003 010 012 025 049) are excluded from every label. Only 44 non-GT pages feed the bank.
2. **Detector boxes for the 44 new pages:** SrJudge PP-OCR v6m + v5 on raw + 3 upscales. That took about 3 h of CPU, with two instances in parallel.
3. **Location: the first attempt failed.** Reader lines are balloon-level (the VLM joins the printed lines), and the template-DP explained fraction does not separate right text from wrong text on 8 px caps. Location now uses the detector's own recognised text per slot, fuzzy-matched with diacritics folded. This is location only, never a label.
4. **Template DP** (replaces 008's profile cuts):
   - Cells are fitted over the cap band at 16 px cap. Each cell holds its letter template centred and cropped to the cell width. The cost is the full-line SSD, with a soft width prior.
   - Per-strip caching of template rows makes one fit take about 7 ms.
   - Round 0 uses Comic Neue templates; round 1 uses bank_0. Round 1 raised the median fit from 0.51 to 0.66, and the first rank-test pass from top-1 0.54 to 0.67 (98 lines rejected instead of 206).
5. **Bank:** 008's ECC registration, robust mean and rank test, run for up to 3 rounds. Round 1: 7658 raw instances, then 6695 after the rank test.
6. **Verify v1:** relative MSE of the right word's render was 0.70-0.84. The crops showed correct registration, but:
   - the prototypes carried grey bands (neighbouring-line ink averaged into the canvas)
   - the region held the balloon outline and the line above
7. **Verify v2** (final):
   - the prototype background is removed outside the letter cell
   - the region runs from -0.45 to +1.15 cap
   - outline and art are masked with 008's letter_ink
   - the PSF is chosen per page from entropy-0 words (0.5-0.75 src px)
   - The relative MSE only fell to about 0.5-0.74, and the decisions barely moved.

## Results

### GT pages (6 pages, 540 GT words, 84 diacritic words)
| Config | Recall | Dia /84 | Wrong / output | Precision | Invented | CER |
|---|---|---|---|---|---|---|
| 005c re-lettered typeset text (reference) | 85.4% | 70 | 75/538 (14%) | - | - | - |
| **007a fused, keep ≥2/8 (baseline)** | **87.6%** | 63 | **157/630 (24.9%)** | 75.1% | 94 | 5.7% |
| synth-verify, entropy > 0 words, tau 0 | 86.3% | 63 | 164/630 | 74.0% | 102 | 5.9% |
| synth-verify, tau 0.05 / 0.1 / 0.2 | 87.6% | 64 | 157/630 | 75.1% | 94 | 5.6-5.7% |
| synth-verify, tau 0.3 / 0.5 | 87.4% | 63 | 158/630 | 74.9% | 95 | 5.8% |
| synth-verify, all words, tau 0.1 | 87.6% | 64 | 157/630 | 75.1% | 94 | 5.7% |
| no per-glyph pose refinement, tau 0.1 | 87.6% | 64 | 157/630 | 75.1% | 94 | 5.6% |

Coverage: 472 of 630 output words were located on a printed line (75%); the others stay as 007a.

### Verifier
| Signal (472 located words, 79 wrong) | AUROC | caught at top 20% | top 50% |
|---|---|---|---|
| 007a entropy | 0.791 | 41% | 91% |
| synthesis fit, MSE/var | 0.549 | 23% | 57% |
| synthesis margin, best alternative vs 007a word | 0.651 | | |
| entropy + fit (rank mean) | 0.717 | 38% | 75% |
| entropy + margin | 0.791 | | |
| entropy + fit + margin | 0.759 | | |

### Bank N (non-GT pages only)
| | A | E | S | Š | C | Č | Ć | Z | Ž | D | Đ | letters | instances |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 008 (7 pages) | 104 | 69 | 37 | 14 | 3 | 4 | 7 | 7 | 3 | - | 0 | 23 | 727 |
| 009 bank_0 (font cuts) | 777 | 536 | 318 | 79 | 17 | 39 | 41 | 84 | 34 | 281 | 8 | 27 | 5462 |
| **009 bank_1 (template-DP cuts)** | 944 | 665 | 386 | **102** | 26 | **55** | **52** | 101 | **43** | 345 | **10** | 27 | 6695 |

### Timing (CPU, cost only)
- Detector: about 2 min/page/model.
- Lines: about 3 s/page.
- Bank: about 45-50 min per round, mostly the rank test (7.6k instances × 27 ECC fits × 3 rounds).
- Verify: 5.5 min for the 6 GT pages.

### Surprises
- **Wrong text explains the ink almost as well as right text.** At about 8 px caps, blurred glyphs of the same width overlap heavily, so absolute fit is weak evidence. Even after cleaning, a correctly registered render of the right word leaves 50-74% of the crop variance unexplained: paper noise, JPEG artefacts, and the variation between instances of one letter.
- **Diacritics are about 1-2 source pixels of ink.** The residual noise is larger than the difference between, for example, C and Č, so diacritic switches broke as many words as they fixed (4 fixes vs 6 breaks).
- **Entropy-0 words are not safe from the verifier:** on 14 of 257, another candidate (usually a diacritic variant) fits better.
- The PP-OCR detector's own garbled text is an excellent *location* key once diacritics are folded. That is a useful by-product for 010.

## What this means
- **Do not build a pixel-likelihood chooser or verifier on raw 350-dpi-class scans.** Its evidence is too weak per word. Keep 007a entropy as the gate, and send flagged words to a stronger arbiter (007b: candidate-constrained VLM, or the Mac 35B).
- **The bank is ready for 010 (glyph-reletter):** 6695 instances, ≥ 43 per diacritic except C 26 and Đ 10. Use the template-DP cells and the OCR-text location from this spike.
- If synthesis is retried, it needs a discriminative score, not an absolute fit:
  - a per-letter classifier at each cell (008's S/Š prototype test reached 74.5%), restricted to the cells where the candidates differ
  - a likelihood that models the variation between instances of one letter (per-pixel variance from the bank), not plain MSE
- Do not repeat the plain-MSE render-and-compare.
