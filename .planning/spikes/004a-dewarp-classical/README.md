---
spike: "004a"
idea: fidelity-sr-dewarp
name: dewarp-classical
type: comparison
validates: "Given real Croatian scans (singles and 2-page spreads), when panel borders are traced and a smooth displacement field (deskew + curvature) is fitted and applied with one cv::remap to the archival target, then borders get measurably straighter, OCR does not regress vs Lanczos, and time per page and failure cases are known"
verdict: PARTIAL
related: ["002-ocr-judge", "003a-sr-classical", "004b-dewarp-uvdoc"]
tags: [dewarp, deskew, crop, classical, opencv, baseline]
---

# Spike 004a: dewarp-classical

## What This Validates
This is the baseline that 004b (UVDoc) must beat. It asks:
1. Can classical OpenCV flatten the HR scans? It traces the panel borders, fits page curvature plus skew, and remaps.
2. Are borders measurably straighter afterwards? The score is skew and bow before vs after, held-out.
3. Is the OCR no worse? The judge is the shared SrJudge with v6m, comparing against Lanczos to archival.
4. What does it cost per page, and which pages get worse?
5. Does crop/centering work?

**Short answer:**
- **Per-page deskew works.** Each half of a spread is deskewed on its own. Border skew drops from 0.56° to 0.21° mean over 49 pages, which is about the hand-drawn border noise floor.
- **There is no curvature to remove.** Raw border bow is 0.18 px rms, and about 0.67 px max per border, at source scale. The cubic curvature field improves the border it was fitted on (0.176 px rms), but held-out it does nothing (0.188 px).
- **OCR is neutral.** Recall is within ±1.5 points of the identity-remap control, inside the judge's ±3-point noise.
- **Crop from the border box is unsafe.** It clips text when the outer border is not traced (HR_049), and it mangles synthetic strips that get mistaken for spreads.

## Research
- No models and no downloads. OpenCvSharp5 5.1.0 is the only dependency, as in 003a.
- Other classical options:
  - text-line dewarping (Leptonica/page_dewarp style cubic-sheet models). Rejected as the primary signal: the lettering is in short hand-drawn balloon lines, and the 002 OCR boxes are too noisy (see the text-skew result below).
  - The panel border is the one long, nominally straight structure on every comic page.
  - The explore session's note "panel-border dewarping suits comics better than text-line methods" is still unverified in the literature. This spike just measures it.
- Model, per page and per spread half:
  - forward field `dy = Σ c_ab u^a v^b` (a = 1..3, b = 0..2), with `dx` the same and the roles swapped
  - per-line free offsets `t_i`, a ridge term, and one robust refit
  - `a ≥ 1` anchors the page centre line, so the model cannot stretch the page
  - The linear terms are the deskew. The cubic covers one-sided gutter curl. A cylinder model is a special case of this field.
- The fit is followed by a fixed-point inverse at source scale, then **one** resample: warpAffine of the map to the target, then `cv::remap(LANCZOS4)` from the raw pixels. There is no double interpolation.

## How to Run
```bash
cd .planning/spikes/004a-dewarp-classical && dotnet build -c Release
E=C:/dev/tmp/comics/spikes/004a-dewarp-classical/build/bin/Dewarp/Release/net11.0/win-x64/Dewarp.exe
O=C:/dev/tmp/comics/spikes/004a-dewarp-classical
A=C:/dev/tmp/comics/spikes/003a-sr-classical
$E selftest     # synthetic warped grid: skew < 0.2 deg and half the bow rms, else exit 1
$E geom --src "C:/dev/tmp/comics/Dylan Dog Episode 1/Dylan Dog - ZS 1 - Doktor Ksabaras (1987)/01 Doktor Ksabaras" --out $O
$E cand --inputs $A/inputs --out $O/cand          # identity, deskew, dewarp, dewarp+crop at DstW x DstH + timing.json
J=C:/dev/tmp/comics/spikes/shared/build/bin/SrJudge/Release/net11.0/win-x64/SrJudge.exe
$J score --inputs $A/inputs --out $O/score --model v6m lanczos=$A/cand/lanczos identity=$O/cand/identity \
  deskew=$O/cand/deskew dewarp=$O/cand/dewarp dewarp+crop=$O/cand/dewarp+crop
$E textskew --out $O/textskew.json raw=$A/inputs lanczos=$A/cand/lanczos deskew=$O/cand/deskew dewarp=$O/cand/dewarp
```
- Viewer: `C:\dev\tmp\comics\spikes\004a-dewarp-classical\viewer.html`. It is an index that opens two views:
  - `geom.html`: all 50 HR pages with the traced borders and the deformation grid. Hover to flip between raw and flattened. It shows the metrics and timing per page.
  - `score/viewer.html`: the SrJudge side-by-side, with zoomed crops, OCR text and confidence, and time per page.
- Logs: `geom.log`, `cand.log`, `score.log`.
- **For 004b:** write `<dir>/<Id>.png` at DstW x DstH from the same inputs. Score against `identity=$O/cand/identity deskew=$O/cand/deskew`. Use the `Measure` approach for geometry: map the raw-traced borders through your forward field, or re-trace the output and compare against the 0.5 px-shift control.

## What to Expect
- `selftest`: skew 1.52° → 0.02°, bow rms 0.40 → 0.07 px, then `SELFTEST PASS`.
- `geom`: one line per page with the mode, angle, lines and curl per half, skew raw → deskew → dewarp, bow rms, worse lines, re-trace span against the control, timings and flag. It ends with a `SUMMARY` line.
- `cand`: 18 targets × 4 variants. Synthetic strips report `no-lines` (identity).

## Investigation Trail
1. **First detector (global Otsu, open with a long 1-px kernel, chain thin runs).** It ran, but 34 of 50 pages were flagged worse because fewer border lines were re-found after flattening.
2. **Controls isolated the cause.** An identity remap kept 100% of the traced length. A **pure 0.5 px shift** of the raw page kept only 43% (010: 3440 → 1491 px). Borders are 1-2 px wide, and any sub-pixel resample greys them below the global Otsu threshold. So the drop was detector fragility, not geometry.
3. **The fix is a directional black-hat > 40** (dark relative to the paper just above and below), with black-hat-weighted sub-pixel centroids. With it the 0.5 px shift keeps 50-80%. It also ignores wide black fills next to a border.
4. **Re-tracing the output is biased.** The headline metric therefore became **held-out straightness**: each raw-traced border is mapped by p' = p + d(p) through a field refit *without that border*. There is no resampling and no re-detection. In-sample numbers are reported only to show the overfit.
5. **Bugs fixed on the way:**
   - The curvature guard first counted plain rotation (a 1.5° tilt moves a corner about 7 px). It now limits only the non-rotational part, to 5% of the page.
   - The clamp range broke when leave-one-out removed a page's only line.
6. **Text-line skew from the OCR boxes was tried as an independent check, and it is not usable.** Mean |angle| is 0.41° on raw and 0.63° on Lanczos for the *same* geometry, so it is noise from DBNet min-area boxes on short hand lettering. Deskew does not move it (0.629°), and dewarp moves it to 0.590°.

## Results

### Geometry, all 50 HR pages (source px; ×6-7 at archival). 49 have borders; 001 is the colour cover
| Metric (span-weighted mean per page) | raw | deskew | dewarp held-out | dewarp in-sample |
|---|---|---|---|---|
| Border skew (deg) | 0.562 | **0.212** | 0.219 | 0.075 |
| Bow rms (px) | 0.181 | 0.181 | 0.188 | 0.176 |
| Bow max residual (px) | 0.668 | 0.668 | 0.679 | - |

- Per-half rotation varies by up to 1.7° between the two halves of one spread (004: left 0.14°, right 0.91°). One global deskew per image would be wrong for spreads, so the split at the gutter matters.
- The fitted curl (non-rotational |d|) has a median of 2.1 px and a max of 5.7 px. Held-out, it does not straighten anything: it fits border noise and print wobble, not page curl. The phone/flatbed scans of this issue are flat to within about 1 source px.
- Lines worse held-out (bow +0.5 px or tilt +0.2°): 97 of 1022.
- Flags: 48 ok, 1 no-lines (001 cover), 1 WORSE.
  - The WORSE page is 048. Its right half has a single traced vertical border (H0 V1). Leave-one-out leaves no constraint, and the held-out skew rises from 0.40° to 0.61°.

### OCR, SrJudge PP-OCRv6 medium (HR = 6 GT pages / 540 words)
| Method | HR recall | HR pages below raw | HR diacritic words | SY recall | SY false diacritics | IT F1 | ms / HR page |
|---|---|---|---|---|---|---|---|
| raw | 53.0% | - | 12/84 | 88.6% | 20 | 79.2% | 0 |
| lanczos (003a resize) | 51.3% | 3 | 9/84 | 88.2% | 18 | 89.4% | 57 |
| identity remap (control) | 52.4% | 3 | 8/84 | 88.6% | 17 | 90.0% | 279 |
| **deskew** | **52.0%** | **2** | 10/84 | 88.6% | 17 | 87.4% | 313 |
| dewarp | 50.9% | 3 | 10/84 | 88.6% | 17 | 88.1% | 314 |
| dewarp+crop | 49.3% | 4 | 8/84 | 85.7% | **26** | 90.3% | 315 |

Per-page HR recall:

| Page | raw | lanczos | identity | deskew | dewarp | +crop |
|---|---|---|---|---|---|---|
| 002 | 70.0 | 70.0 | 70.0 | 70.0 | 70.0 | 70.0 |
| 003 | 63.6 | 81.8 | 81.8 | 90.9 | 81.8 | 81.8 |
| 010 | 59.0 | 57.7 | 58.6 | 59.0 | 59.0 | 54.2 |
| 012 | 47.0 | 47.0 | 48.0 | 45.0 | 42.0 | 44.0 |
| 025 | 59.1 | 54.3 | 56.7 | 53.5 | 55.1 | 53.5 |
| 049 | 24.6 | 21.5 | 21.5 | 26.2 | 20.0 | 23.1 |

- **Resampler:** identity remap with LANCZOS4 reads the same as resize Lanczos (52.4% vs 51.3%; IT 90.0% vs 89.4%). The single-pass remap path is OCR-neutral.
- **Deskew:** 52.0%, within noise of identity, with the fewest pages below raw (2). No legibility gain, as expected at 0.2-1.3° of tilt: the OCR detector handles small rotations itself.
- **Dewarp:** -1.5 points against identity. HR_012 loses 6 points, which is about 2 lines' worth. That fits the held-out result: the curvature terms add risk and no benefit.
- **Crop:**
  - It clips real content on the **HR_049 left page**: the outer-left border is not traced, so the box starts at the inner border and cuts "...JA NISAM" and "DILANE".
  - The synthetic strips (w > 1.1h) are treated as spreads and split into two centred cells. That is the source of SY false diacritics rising to 26 and SY recall dropping to 85.7%.
  - Crop must not use border boxes alone.

### Timing (RTX 4080 Laptop host, CPU OpenCV 5.1.0, 16 threads)
- Trace, fit and inverse map at source scale: median **36 ms** per page (fit 8-60 ms, map 11-40 ms).
- Remap to archival with LANCZOS4 (4960x3443 spread): median **357 ms**.
  - That is about 5x slower than `resize` Lanczos (57 ms).
  - Most of the cost is remap's LANCZOS4 at 17 Mpx, not the field.
  - End to end it takes about 0.2 s for a single and about 0.4 s for a spread.
- The leave-one-out metric refits are not timed, because they are measurement only.

### Baseline for 004b (UVDoc)
- Geometry, source px, on the same 49 pages:
  - held-out border skew ≤ **0.21°**
  - bow rms ≤ **0.18 px**
  - max ≤ 0.67 px
  - no page flagged WORSE beyond 048
- OCR: HR recall ≥ **52.0%** (deskew), with no more than 2 pages below raw, and SY false diacritics ≤ 20.
- Time: ≤ 0.4 s per spread on CPU.
- UVDoc can only win on pages with real curl. **This issue has none**, so 004b should add or synthesise curled test pages: for example, a known cylinder warp applied to these pages, as in `selftest`. A real photographed page would also work.

### Surprises
- The scans are flat. "Pages not flat" (pain #3) in this issue is per-page **rotation**, which differs between the two halves of a spread, not curl.
- Global Otsu tracing of 1-2 px borders breaks after any sub-pixel resample. Every QA check that re-detects features on a resampled page needs a resample control.
- Fitting on the same borders flatters the curvature model by about 3x on skew (0.075° vs 0.219° held-out). Always score dewarp held-out.
- OCR box angles cannot measure text-line skew on hand lettering.

### Recommendation
- **v1 VIS-06:** per-page-half deskew from panel borders, with a rotation-only field and a single Lanczos remap combined with the upscale.
  - Keep the curvature terms off by default. Enable them only behind a held-out straightness gate, for pages with measured curl.
- **Crop/centering:** derive it from the content extent (an ink projection within the page half), unioned with the border box. Apply spread detection only to page-like aspect ratios. Tests must include the HR_049 left page.
- **Pages with fewer than 2 borders per direction** (covers, title pages, 048 right half) should be rotation-only or left alone, never polynomial.
