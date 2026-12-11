---
spike: "003a"
idea: fidelity-sr-dewarp
name: sr-classical
type: comparison
validates: "Given real Croatian scans upscaled classically (Lanczos, optionally plus mild unsharp/denoise) to the archival target with a per-page factor, when judged by PP-OCRv6 medium word recall against hand GT, then OCR is no worse than raw and timing is known"
verdict: PARTIAL
related: ["001-stack-smoke", "002-ocr-judge", "003b-sr-span", "003c-sr-realesrgan"]
tags: [sr, classical, opencv, ocr, baseline]
---

# Spike 003a: sr-classical

## What This Validates
This is the baseline that 003b (SPAN) and 003c (Real-ESRGAN) must beat. It asks:
1. Does a classical upscale (bilinear, bicubic, Lanczos4, optionally plus unsharp mask or non-local-means denoise) to the archival target keep the OCR at least as good as on the raw scan? This is the QA-05 rule.
2. Does a mild unsharp mask help or hurt?
3. How long does each method take per page?
4. Do classical methods produce invented glyphs, measured as false diacritics on synthetic text? None are expected. The number is the noise floor for 003b/c.

It also builds the reusable judge and viewer (`../shared/SrJudge`) and a fixed input set with targets, so 003b/c only have to write PNGs.

**Short answer:** plain Lanczos is OCR-neutral on the real Croatian pages. Recall is 51.3% against 53.0% raw, which is within noise. Unsharp masking makes the OCR worse, and stronger sharpening is worse still (47.8% at 0.5, 42.8% at 1.0). Bilinear scores best (56.1%), but the margin is inside the noise floor. On Italian pages degraded to Croatian size, every upscale helps: word F1 rises from 79% to 85-89%. No classical method invents diacritics. Classical upscale costs 7-120 ms per page, so it is free next to OCR.

## Research
- Archival target (INF-07): A4 at 300 dpi, 2480x3508 per page. The per-page factor (INF-06) fits the page into `(2480*pages) x 3508`, with `pages = 2` when `w > 1.1*h` (a spread). This gives factors of 5.94-7.02 on the HR scans. Spreads go to 4960x3336-3449, singles to 2303-2456x3508.
- OpenCV 5.1.0 `resize` (INTER_LINEAR / CUBIC / LANCZOS4) runs on 16 threads. `fastNlMeansDenoisingColored(h=5, 7, 21)` runs on the source-size image. The unsharp mask is `img*(1+a) - GaussianBlur(sigma)*a`, with sigma = 0.6 source px times the factor.
- Judge: PP-OCRv6 medium, `PythonCompat`, CPU, as spike 002 recommends. The models were reused from `C:\dev\tmp\comics\spikes\002-ocr-judge\mdl` (SHA-256 values are in 002's README). PP-OCRv5 latin was run as a quick second judge.
- No models were downloaded, and no third-party weights are used.

## How to Run
```bash
# judge (separate process: RapidOcrNet's CPU onnxruntime.dll clashes with DirectML, spikes 001/002)
cd .planning/spikes/shared/SrJudge && dotnet build -c Release
E=C:/dev/tmp/comics/spikes/shared/build/bin/SrJudge/Release/net11.0/win-x64/SrJudge.exe
O=C:/dev/tmp/comics/spikes/003a-sr-classical
# 1. fixed input set + targets.json (HR pages, IT pages degraded 0.33x + full-res refs, synthetic strips, GT)
$E prep --out $O/inputs --gt C:/dev/comic_forge/.planning/spikes/shared/SrJudge/gt
# 2. classical candidates
cd .planning/spikes/003a-sr-classical && dotnet build -c Release
X=$O/build/bin/SrClassical/Release/net11.0/win-x64/SrClassical.exe
$X --inputs $O/inputs --out $O/cand linear cubic lanczos lanczos+usm0.5 lanczos+usm1.0 nlm5+cubic nlm5+lanczos+usm0.5
# 3. score (raw is always added as baseline); writes $O/results.json and $O/viewer.html
C=$O/cand
$E score --inputs $O/inputs --out $O --model v6m linear=$C/linear cubic=$C/cubic lanczos=$C/lanczos \
  lanczos+usm0.5=$C/lanczos+usm0.5 lanczos+usm1.0=$C/lanczos+usm1.0 nlm5+cubic=$C/nlm5+cubic nlm5+lanczos+usm0.5=$C/nlm5+lanczos+usm0.5
```
- The GT files under `shared/SrJudge/gt/` are git-ignored, because they contain copyrighted text. They exist only on this machine.
- A cold v6m score of 8 methods x 18 pages takes about 30 min. OCR is cached as `<Id>.v6m.ocr.json` next to each PNG, so a re-score takes about 1.5 s.
- **For 003b/003c:** reuse `C:\dev\tmp\comics\spikes\003a-sr-classical\inputs` as is. For each entry in `targets.json`, read `<Id>.png` and write `<yourdir>/<Id>.png` at exactly `DstW x DstH`. Optionally write `timing.json` with `{"<Id>": ms}`. Then run `score` with `lanczos=$O/cand/lanczos linear=$O/cand/linear yours=<yourdir>`. The 003a OCR comes from the cache, so only your own pages are OCRed (about 3.5 min per method on v6m).

## What to Expect
- `prep` prints 18 targets: 7 HR (HR_001 has no GT and is the tiny 350x500 edge case), 3 IT and 8 SY.
- `SrClassical` prints one line per method and page with the median of 3 timed runs after a warm-up.
- `score` prints one line per page and method, then one `SUMMARY` line per method. The viewer is at `C:\dev\tmp\comics\spikes\003a-sr-classical\viewer.html`. The quick v5 judge's viewer is at `C:\dev\tmp\comics\spikes\003a-sr-classical\score_v5\viewer.html`.
- Viewer:
  - a summary table, then one section per page with a metrics table
  - a raw thumbnail: click it or shift-move over it to pan
  - one zoom pane per method, all showing the same normalised region at the same output scale. The global zoom runs 0.25-2 output px per screen px. The raw pane uses `image-rendering: pixelated`, so it shows the true source pixels.
  - expandable OCR text with per-line confidence, missed GT words and false-diacritic words.

## Investigation Trail
1. **GT extended from 1 to 6 HR pages (540 words, 84 with Č Ć Ž Š Đ).** The pages were transcribed by hand from 3.5x bicubic crops:
   - 002 (single title page, 388x591)
   - 003 (single, title lettering)
   - 010 (densest spread, 227 words)
   - 012 (from 002)
   - 025 (dense dialogue spread)
   - 049 (heavily degraded spread with SFX)
   - Hyphenated words are kept split as printed. Page numbers are left out.
   - Some words on 049 are uncertain (`UBILI`, `ME JE`). Every method is scored against the same GT, so a wrong GT word lowers all methods equally and does not change the ranking.
2. **Shared judge design.** One fixed input set with targets and one scoring CLI means every SR spike is measured on identical inputs. The judge has to be a separate exe, because any SR app on DirectML cannot load RapidOcrNet's CPU ORT (spike 001).
3. **First pass, v5 judge, 5 methods.** Cubic scored above Lanczos, which scored above Lanczos+USM. That suggested the OCR prefers smoother upscales, so `linear` and `nlm5+cubic` were added to test it.
4. **v6m judge, 8 methods** (see Results). The ordering holds for sharpening: every USM variant is worse than its unsharpened base on HR. The smoother-is-better trend among linear, cubic and Lanczos is inside the noise.
5. **Viewer checked in headless Edge.** It renders, and the panes stay aligned across methods. The default zoom was changed from 1 to 0.5, because at 1 the pane showed only parts of letters.

## Results

### Summary (PP-OCRv6 medium; HR = 6 GT pages / 540 words, SY = 8 strips / 280 words, IT = 3 pages)
| Method | HR recall | HR pages better / worse than raw | HR diacritic words | SY recall | SY diacritic | SY false diacritic | IT word F1 | Upscale ms / HR page |
|---|---|---|---|---|---|---|---|---|
| raw (no upscale) | **53.0%** (286) | - | 12/84 | 88.6% | 74/96 | 20 | 79.2% | 0 |
| linear | **56.1%** (303) | 3 / 2 | 15/84 | 89.3% | 75/96 | 17 | 85.3% | 7 |
| cubic | 51.9% (280) | 2 / 3 | 10/84 | 88.9% | 77/96 | 17 | 85.9% | 11 |
| **lanczos** | 51.3% (277) | 1 / 3 | 9/84 | 88.2% | 76/96 | 18 | **89.4%** | 57 |
| lanczos+usm0.5 | 47.8% (258) | 1 / 4 | 8/84 | 87.1% | 74/96 | 19 | 89.3% | 99 |
| lanczos+usm1.0 | 42.8% (231) | 1 / 4 | 6/84 | 86.1% | 71/96 | 16 | 89.2% | 96 |
| nlm5+cubic | 51.9% (280) | 2 / 3 | 11/84 | **90.7%** | 77/96 | 19 | 88.0% | 1073 |
| nlm5+lanczos+usm0.5 | 47.8% (258) | 2 / 3 | 9/84 | 88.2% | 76/96 | 18 | 88.0% | 1200 |

No method had a collapse (0 lines or confidence below 0.5), and every output had exactly the target size.

### Per-page HR recall, v6m (d = diacritic words hit)
| Page | Words | raw | linear | cubic | lanczos | lanczos+usm0.5 | lanczos+usm1.0 |
|---|---|---|---|---|---|---|---|
| 002 single | 10 | 70.0 | 70.0 | 70.0 | 70.0 | 70.0 | 70.0 |
| 003 single | 11 | 63.6 | 45.5 | 81.8 | 81.8 | 90.9 | 90.9 |
| 010 spread | 227 | 59.0 (d4) | **66.1 (d10)** | 59.5 (d7) | 57.7 (d5) | 55.5 | 50.2 |
| 012 spread | 100 | 47.0 | 46.0 | 46.0 | 47.0 | 40.0 | 30.0 |
| 025 spread | 127 | 59.1 (d5) | 60.6 | 55.1 | 54.3 | 50.4 | 50.4 |
| 049 spread | 65 | 24.6 | 27.7 | 20.0 | 21.5 | 16.9 | 9.2 |

On the tiny 350x500 cover (HR_001, no GT), raw found 6 lines and every upscale found 7.

### Quick judge PP-OCRv5 latin (HR recall / IT F1)
| raw | linear | cubic | lanczos | lanczos+usm0.5 | lanczos+usm1.0 | nlm5+cubic |
|---|---|---|---|---|---|---|
| 37.4% / 66.9% | **49.4%** / 85.8% | 45.9% / 86.9% | 41.7% / 85.6% | 36.5% / 81.3% | 34.4% / 80.1% | 46.7% / 85.9% |

v5 gains up to 12 points from any upscale, because its detector misses small text. v6m does not gain on HR, but it reads raw better than v5 reads any upscale. Both judges rank sharpening last.

### Timing and size (RTX 4080 Laptop host, CPU OpenCV 5.1.0, median of 3)
- Upscale per page:
  - linear: 7-9 ms
  - cubic: 8-15 ms
  - Lanczos4: 31-75 ms
  - with USM added: 55-128 ms
  - with NLM denoise added: 1.1-1.5 s. NLM costs about the same on a 350x500 page as on an 800x550 one.
- OCR judge per page with v6m:
  - raw: 6.0 s
  - at target: 11.1-11.4 s
- PNG output (compression 1): about 8.3 MB per HR page at the target. 7 HR pages take 58 MB for Lanczos and 69 MB for USM, against 5 MB of source JPEG decoded to PNG.

### Invented glyphs
- Synthetic false-diacritic words (OCR words carrying a diacritic that no GT word supports):
  - raw: 20
  - classical methods: 16-19
- These come from the judge's own misreads, which also appear on raw: `ĆE` read as `ČE`, and Polish `Ź`/`Ż`. They are not created by the upscale.
- **This 16-20 is the noise floor. A 003b/c candidate well above about 20 on SY is inventing glyphs.**

### Verdict: PARTIAL
- **"OCR no worse than raw" holds for plain Lanczos**, and only within noise: -1.7 points, with 1 page better and 3 worse. It holds clearly for bilinear: +3.1 points.
- **It fails for Lanczos + unsharp**, which the manifest named as the candidate: -5.2 points at amount 0.5 and -10.2 at 1.0, with 4 of 6 pages worse. NLM denoise does not rescue it.
- On clean degraded Italian pages, sharper is better: Lanczos beats linear on IT_25 by 86% to 75%. On real blurry JPEG scans, sharpening amplifies block and ringing noise, and the OCR reads that as strokes.

### Surprises
- Upscaling the real HR pages to the archival target does not improve the v6m OCR. Whatever 003b/c gain must come from restoring detail, not from adding pixels.
- The "mild unsharp" that every classical pipeline adds is the one thing that measurably hurts the OCR.
- With the v6m judge, the noise floor on a page is about ±5 points. HR_003 has 11 words, so one word is worth 9 points. Only a gap of 3 points or more on the 540-word total, plus a consistent per-page direction, separates methods.

### Baseline for 003b/003c
- Must beat **lanczos**:
  - HR recall 51.3%
  - IT F1 89.4%
  - SY false diacritics 18
- Should also beat the best classical per set:
  - HR: **linear**, 56.1%
  - IT: **lanczos**, 89.4%
  - SY: **nlm5+cubic**, 90.7%
- Must keep SY false diacritics at or below about 20, and must not regress below raw (53.0%) on more than 2 of 6 HR pages.
- Recommended classical default for the product: **Lanczos without sharpening**, chosen for visual quality. Bilinear reads the same within noise but looks soft. Do not add unsharp before OCR.
