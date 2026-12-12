---
spike: "008"
idea: text-legibility
name: glyph-bank
type: standard
validates: "Given high-agreement reader words of one issue (005c 3-reader balloon reads) and the 005b text boxes, when glyph instances are segmented, labelled from the read text, clustered per letter, registered at sub-pixel and robust-fused at ~5x, then leave-one-out prototypes predict held-out instances better than a single other instance resampled with Lanczos (PSNR/IoU at source scale), and carons/accents are visibly resolved"
verdict: PARTIAL
related: ["005a-ocr-readers", "005b-segment-enhance", "005c-relettering", "006-lit-review", "009-synth-verify", "010-glyph-reletter"]
tags: [text, glyph, opencv, registration, ecc, super-resolution, diacritics]
---

# Spike 008: glyph-bank

## What This Validates
Can the letterer's own repeated glyphs act as an image-grounded prior? 006 idea 2 says yes in principle: one letterer writes each letter hundreds of times per issue, so registering and averaging the instances should recover detail such as the ~1 px carons, and it cannot invent a glyph that is not on the page.
1. Can glyph instances be segmented from the 350-px HR scans and labelled from the reader text, with no GT and no model?
2. Does a fused prototype predict a held-out instance better than one other instance does (leave-one-out, at source scale)?
3. Are the carons and acutes visibly resolved, and do the prototypes separate C/Č/Ć, S/Š, Z/Ž better than single instances?
4. Is it reachable from .NET with OpenCvSharp alone?

**Short answer: the fusion works. The bank built from 7 pages is too thin and too noisy for the diacritics, so the verdict is PARTIAL.**
- **Fusion, known truth (synthetic):** at the HR scans' scale (8 px cap, PSF 0.5 px, noise, JPEG 70), robust-mean fusion lifts PSNR against the recoverable target from **24.4 dB for a single Lanczos instance to 32.8 dB at N=10 and 36.4 dB at N=50**. Ink IoU goes from 0.74 to 0.91 at N=10 and 0.95 at N=50. The result holds for all 9 letters tested, Đ included.
- **Real held-out instances (strict leave-one-out, 721 instances, 23 letters):**
  - The prototype beats the *average* single other instance on **95%** of held-out instances: 13.73 vs 12.38 dB, ink IoU **0.311 vs 0.135**.
  - It does **not** beat the *best* single other instance. That baseline is an oracle chosen on the held-out instance itself: 14.21 dB, IoU 0.418, and the prototype wins only 33% of the time.
- **Accents:** Š and Ć are visibly resolved. Accent SNR is **3.8 vs 1.3** for single Š instances and **3.4 vs 1.7** for Ć. Č is weak (N=4, SNR 1.5 vs 0.8). Ž (N=3) and Đ (N=0 on these pages) cannot be judged.
- **Held-out S/Š classification** (each hypothesis gets its own pose fit): prototypes **74.5%** (balanced 69%) vs 1-NN on single instances **58.8%** (balanced 54%). The C/Č/Ć and Z/Ž groups are too small to separate the two methods; they tie.
- **The bottleneck is labelled data, not fusion.** Only 7 HR pages have cached reads. A prototype rank test, needed to catch reader lines assigned to the wrong printed line, keeps 727 of 1425 labelled instances. That leaves Č 4, Ž 3, C 3 and Đ 0. All of it is CPU-only Python OpenCV, and every op exists in OpenCvSharp5 5.1.

## Research
- 006 RESEARCH §5: multi-instance glyph super-resolution (repeated characters), the sub-pixel prototype patents US 7702182 and US 7519221, and internal-redundancy OCR (arXiv 2508.14557). No model, weights or downloads are needed.
- **Inputs, all cached, nothing re-read (the GPU was busy):**
  - 005c `reads.json`: 70 balloons, 3-reader fused text and per-word reader support.
  - 005b `text_boxes`: union of 8 PP-OCR detector runs, 2-run agreement, ≥50% paper.
  - 003a `inputs/HR_*.png`: the 7 raw HR pages, including the 350x500 cover.
- The GT (shared SrJudge, git-ignored) is used **only** to report label precision, never to make labels.

## How to Run
```bash
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe   # numpy, opencv 5.1, pillow
cd .planning/spikes/008-glyph-bank; export PYTHONIOENCODING=utf-8
$PY glyphbank.py segment; $PY glyphbank.py segment   # 2nd run uses the EM width estimates (widths.json)
$PY glyphbank.py bank     # registration + rank-test verification + final bank -> bank.pkl   (~5 min CPU)
$PY glyphbank.py loo      # strict leave-one-out, classification, accent SNR -> loo.json       (~7 min; STRICT=0 faster)
$PY glyphbank.py synth    # known-truth synthetic check -> synth.json                           (~4 min)
$PY glyphbank.py viewer   # -> C:\dev\tmp\comics\spikes\008-glyph-bank\viewer.html
```
All outputs go to `C:\dev\tmp\comics\spikes\008-glyph-bank\` (logs `bank.log`, `loo.log`, `synth.log`). The script does not use the GPU or Ollama.

## What to Expect
- `segment` prints the balloon use/skip counts, the instances per letter and the EM widths.
- `bank` prints each verification round (top-1/top-3 rank rate and rejected lines with their text), then the final N per letter.
- `loo` prints one line per letter: PSNR prototype / splat / mean single / best single, IoU, win rates. Then the classification confusions and accent SNRs.
- Viewer:
  - summary tables (LOO, classification, accent SNR, synthetic)
  - diacritic families side by side
  - 14 lines rendered from leave-one-out prototypes, under the raw and Lanczos versions
  - synthetic truth / target / prototype at each N
  - one card per letter: prototype, splat, 50% threshold and 10 registered instances

## Investigation Trail
1. **Lines and labels.**
   - Printed line slots come from the detector boxes: 005c's `bands()` logic in float, with baseline = Y1 − 0.17h and cap = 0.62h, giving cap ≈ 8 source px.
   - Reader lines map to slots only if the counts match, or after a DP re-split of the tokens to the printed widths (10 balloons).
   - Words count as labelled if ≥2 of 3 readers agree. 44/70 balloons are used: 22 fail the 005c gate, 3 have line counts that do not fit, 1 has side-by-side balloons.
2. **Glyph cuts (forced alignment).**
   - A DP places n+1 cuts on the 4x-oversampled column ink profile of the cap band.
   - Cost: width deviation from a per-letter advance prior, ink at the cuts, and ink inside spaces, searched over a global scale.
   - Balloon outlines and art (ink components taller than 1.5 cap or wider than 3 cap) are masked out of the profile first. Without that, extents ran into the outline.
   - Widths are re-estimated by EM, but only for letters with N ≥ 12; small-N medians drifted (C → 0.34 cap). Accented letters inherit the base letter's width.
   - Where the reader text matches the print, the cuts land on letter gaps by eye (`SPECIJALNO IZDANJE`, `NIJE MI POTREBAN DOKTOR`).
3. **Misassigned lines are the main label noise.** In HR_010_c05 the reader text is shifted by one printed line (`BOLJE DA VAM OBJASNIM SVE` sits on the printed `ALI, BOLJE DA VAM OB-`). The per-word support still says 3/3, because the *words* are right and only their line is wrong.
   - **First filter (abandoned):** a fixed per-line NCC threshold against the leave-one-out prototype. It cascaded: correct lines sit at a median of about 0.57, wrong ones at about 0.35-0.45, so each round ate more correct lines.
   - **Final filter: a rank test.** Each instance is ECC-fitted to every one of the ~25 letter prototypes, its own as a leave-one-out mean, and the rank of its own label is recorded. A line is rejected if fewer than 50% of its instances rank their label in the top 3.
     - Round 0: top-1 0.36 / top-3 0.52. 57 lines were rejected, including whole balloons (HR_010_c05, HR_012_c08, HR_025_c05) and the title lettering, which is a different style.
     - Round 1: top-1 0.59 / top-3 0.74, 9 more lines rejected.
   - Final bank: 727 instances. Label precision against GT: **91.7%** of instances come from a word that is in the page GT (664/724), and 26/28 for the diacritic-family letters.
   - The cost is that some correct lines are thrown away: round 0 judges against prototypes that are themselves contaminated.
4. **Registration.**
   - Each instance is resampled once from the source ink, with Lanczos, onto a 60x84 canvas: cap 40 px (~5x), cap top fixed, cell centre at the cut centre.
   - ECC runs in affine mode, falling back to translation, over the letter's cell mask. Affines that scale or shear more than ~20% are rejected.
   - 5 rounds of "prototype = robust mean; re-register everyone". Maps are composed, so there is never a second interpolation.
5. **Fusion: robust mean beats shift-and-add.** The robust mean is per-pixel IRLS with Cauchy weights and a MAD scale.
   - The splat version (each source sample at its registered sub-pixel position, normalised convolution, IRLS) was meant as the "true multi-frame SR" variant.
     - On synthetic data it loses at every N: −3.6 dB at N=10 with σ=0.2 px. A σ sweep put 0.15-0.25 src px best; 0.4 px over-smooths, by −8 dB.
     - On real held-out data it ties (13.66 vs 13.73 dB).
   - The Lanczos-then-robust-mean prototype is the default.
6. **Synthetic known-truth check** (Comic Neue Bold, 8 px cap, random ±0.5 px shift, ±5% scale, ±2° rotation, PSF σ 0.5 px, 5x5 area sampling, noise 0.08, JPEG 70; see the table). IoU against the *sharp* truth stays at 0.75-0.82 for any N. Fusion recovers the scan's blurred image (PSF plus pixel aperture), not the pen line. Sharper prototypes would need deconvolution, which was not tried.
7. **Words from prototypes** (viewer): each bank letter's cell is replaced by its leave-one-out prototype at the instance's registered pose, and the remaining glyphs stay Lanczos.
   - The result reads in the letterer's style, with Š/Ć carons clearer than the Lanczos original.
   - Remaining cut errors show at once: a widened cell eats a space (`VAS TO` → `VAASTO`) or a neighbour's stroke (`SAMO` → `SAMIO`).
   - Re-lettering (010) therefore needs pose and spacing from a template-DP re-alignment, not the round-1 profile cuts.

## Results

### Strict leave-one-out at source scale (bank: 7 HR pages, 727 instances, 23 letters with N ≥ 4)
Every predictor gets the same pose (the held-out instance ECC-fitted to the prototype built without it, which favours the single-instance baselines) and the same gain/offset fit. The others are re-registered to that prototype before fusing. Pixels: the instance's own cell including the accent zone. PSNR is on the 0-1 ink scale.

| Letter | N | PSNR proto | splat | single (mean) | best single (oracle) | IoU proto | single | best single | proto > single | proto > best |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 104 | **13.10** | 13.08 | 11.78 | 13.75 | **0.333** | 0.136 | 0.467 | 96% | 19% |
| E | 69 | **13.66** | 13.65 | 12.23 | 14.15 | **0.336** | 0.136 | 0.442 | 93% | 33% |
| O | 54 | **13.88** | 13.88 | 12.42 | 14.06 | **0.312** | 0.123 | 0.403 | 94% | 43% |
| I | 63 | **14.34** | 14.31 | 13.09 | 15.63 | **0.269** | 0.095 | 0.468 | 95% | 10% |
| N | 50 | **13.47** | 13.44 | 11.91 | 14.60 | **0.363** | 0.190 | 0.510 | 94% | 24% |
| Š | 14 | **13.41** | 13.07 | 12.10 | 13.05 | **0.375** | 0.174 | 0.400 | 100% | 64% |
| Ć | 7 | **15.52** | 15.01 | 14.40 | 15.66 | 0.246 | 0.132 | 0.260 | 100% | 71% |
| Č | 4 | **12.82** | 12.47 | 12.26 | 12.61 | 0.306 | 0.208 | 0.287 | 100% | 100% |
| Z | 7 | 14.06 | 13.84 | 13.20 | 14.02 | 0.191 | 0.088 | 0.195 | 100% | 43% |
| P | 15 | 14.58 | 14.39 | 12.96 | 15.07 | 0.379 | 0.202 | 0.471 | 100% | 27% |
| L | 21 | 14.03 | 13.96 | 12.69 | 14.28 | 0.275 | 0.120 | 0.403 | 90% | 29% |
| **All** | **721** | **13.73** | 13.66 | 12.38 | 14.21 | **0.311** | 0.135 | 0.418 | **95%** | 33% |

- The low absolute PSNR comes from the cell: it includes neighbour-letter edges, the line above's ink in the accent zone, and unclipped paper noise. Use the comparison, not the level.
- The oracle "best single" picks, for each held-out instance, the best of its N−1 peers *using that instance's own pixels*. It is a selection bias, not a usable predictor. The fair baseline is the mean single.

### Accents and diacritic classification (held out)
| | Prototype | Single instances |
|---|---|---|
| Accent SNR Š (N=14) | **3.8** | 1.3 (median) |
| Accent SNR Ć (N=7) | **3.4** | 1.7 |
| Accent SNR Č (N=4) | 1.5 | 0.8 |
| S/Š accuracy (37 S + 14 Š) | **74.5%** (balanced 69.1%) | 58.8% 1-NN (balanced 53.9%) |
| C/Č/Ć accuracy (3/4/7) | 78.6% | 78.6% (identical confusions; Ć always right, C/Č mixed) |
| Z/Ž accuracy (7/3) | 90.0% | 90.0% |
| D/Đ | not testable: Đ has 0 instances (GT has 4 Đ on these pages, but none in a ≥2-reader word) | |

In the S/Š confusions, 6 of 14 Š go to S and 7 of 37 S go to Š. Some of these may be reader label errors rather than classifier errors: 26/28 diacritic-family instances are GT-confirmed.

### Synthetic known truth (PSNR dB vs recoverable target, robust mean; N=1 = single instance, Lanczos)
| Letter | N=1 | 3 | 5 | 10 | 20 | 50 | 100 | IoU N=1 → 10 → 50 |
|---|---|---|---|---|---|---|---|---|
| Š | 24.4 | 27.9 | 30.0 | 33.0 | 34.4 | 36.3 | 37.4 | 0.76 → 0.92 → 0.96 |
| Č | 24.1 | 28.4 | 30.1 | 32.8 | 34.7 | 36.4 | 37.4 | 0.74 → 0.91 → 0.95 |
| Ć | 24.0 | 28.5 | 30.3 | 32.7 | 34.8 | 36.3 | 37.7 | 0.68 → 0.89 → 0.93 |
| Ž | 24.2 | 28.0 | 29.9 | 31.9 | 34.4 | 35.4 | 37.2 | 0.79 → 0.92 → 0.95 |
| Đ | 24.2 | 28.2 | 30.2 | 33.1 | 34.6 | 36.6 | 37.3 | 0.80 → 0.94 → 0.96 |
| A / E / M / S | 24.3-25.0 | 28.1-29.4 | 30.4-31.1 | 32.3-33.7 | 34.4-35.4 | 36.0-37.7 | 36.1-38.2 | 0.74-0.85 → 0.90-0.96 |

Splat at σ 0.2 px is 3-4 dB lower at every N ≥ 3 (for example Š 29.1 dB at N=10), converging only by N=100. Gains flatten after ~N=20, so ~20 clean instances per letter is the useful target.

### Timing (CPU, 16 threads, shared with the 005a background job; cost only)
- segment: 17 s for 7 pages
- bank: 283 s (two rank-test rounds ≈ 2 × 25 ECC fits per instance, plus 3 × 5 registration rounds)
- strict LOO: 432 s
- synthetic: ~4 min

Per issue (50 pages) this would be minutes of CPU, far inside the quality-over-speed budget.

### Surprises
- The reader's per-word support says nothing about *line* assignment. Wrong-line labels were the dominant noise, about 40% of the raw instances, and only an image-side check (the prototype rank test) caught them. This is 009's analysis-by-synthesis idea working one level up.
- Shift-and-add (the textbook multi-frame SR) loses to "Lanczos each instance, then robust mean" at the HR scans' sampling.
- Fusion converges to the scan's blurred image, not the pen line. Prototypes are clean but soft; crispness would need a deconvolution step (untested) or the 50% threshold shown in the viewer.

### .NET / OpenCvSharp reachability
Everything used has a direct OpenCvSharp5 5.1 equivalent, checked in the package XML docs:
- `Cv2.FindTransformECC(template, input, warp, MotionTypes.Affine|Translation, TermCriteria, inputMask, gaussFiltSize)`
- `Cv2.WarpAffine(..., InterpolationFlags.Lanczos4 | WarpInverseMap)`
- `Cv2.Remap`
- `Cv2.ConnectedComponentsWithStats`
- `Cv2.GaussianBlur`
- `Cv2.Resize`

The DP cuts, the IRLS robust mean and the rank test are plain loops over `float[]`. There is no model, ONNX or Python, and no GPU is needed.

## What this means
- **Prototype fusion is sound** (synthetic +8 dB at N=10; real LOO beats the mean single on 95%; Š/Ć accents at 2-3x the SNR). It is a valid, non-inventing source of glyph evidence for 009 (synth-verify) and 010 (glyph-reletter).
- **It is not yet usable for diacritics.** Č/Ž/C have 3-4 instances and Đ has none. The bank needs **whole-issue labels**: reads for all 50 pages (007a reader, ~7 s/page once the GPU is free) would give ~7x the instances (Č ~30, Ž ~20, Đ ~5-10), above the ~20 where the synthetic gains flatten.
- **Before 009/010:**
  1. run segmentation on the whole issue
  2. replace round-1 profile cuts with a template DP over the round-1 prototypes, to fix the space- and neighbour-eating cuts
  3. keep the rank test as the label gate
  4. optionally try a mild deconvolution of the prototypes, for 010's look only
