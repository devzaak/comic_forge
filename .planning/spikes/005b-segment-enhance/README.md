---
spike: "005b"
idea: text-legibility
name: segment-enhance
type: comparison
validates: "Given the HR scans with text regions segmented from art, when the text regions get a text-specific treatment (levels/contrast, CLAHE, Sauvola binarisation before or after upscale, text-SR, potrace vectorisation, OCR-before-upscale guard) and the art stays Lanczos, then the lettering is more legible than plain Lanczos (PP-OCRv6m recall AND qwen3.5:9b+dict recall) without invented glyphs"
verdict: INVALIDATED
related: ["003a-sr-classical", "003b-sr-span", "003c-sr-realesrgan", "005a-ocr-readers", "005c-relettering"]
tags: [text, sr, vector, binarisation, segmentation, potrace, swin2sr, guard]
---

# Spike 005b: segment-enhance

## What This Validates
Pixel SR on the whole page cannot recover the lettering (003a-c). Does it help to treat the **text regions** on their own, with text-specific processing, while the art stays Lanczos?
1. Can text regions be segmented from art classically, well enough to process them separately?
2. Does any text-region treatment make the lettering *pixels* more legible than Lanczos, judged by two different readers (PP-OCRv6m and the 005a best VLM, qwen3.5:9b + diacritic dictionary)?
3. Does it invent glyphs (synthetic false diacritics, VLM invented words, stroke topology changes)?
4. Can an OCR-before-upscale guard (read first, keep an enhancement only where it reads the same) make an aggressive treatment safe?

**Short answer: no.** No treatment beats plain Lanczos on either reader.
- The best treatment, a local **levels stretch** (paper to white, ink to black), is exactly neutral: PP-OCRv6m 51.3% = Lanczos, VLM+dict 86.1% vs 85.6% (inside the ±5-10 pt VLM page noise).
- Everything that changes stroke shape **hurts both readers**, the same way learned SR did in 003b/c:
  - binarisation: −21 to −34 pts PP-OCR, −17 to −42 pts VLM
  - potrace vectorisation: −34 pts PP-OCR, −34 to −41 pts VLM
  - text-SR (Swin2SR ×2, text fine-tune): −14 pts PP-OCR, −5 pts VLM, worse at ×4
- **Binarised text looks crisper to the eye** (see the viewer), but it is less legible. A hard threshold at ~1 source px per stroke merges strokes, drops carons and fuses neighbour letters. The ink-topology check shows this: −7% to −21% connected components in text regions (merged strokes), against +24% to +92% (fragmented strokes) for SR.
- **The OCR-before-upscale guard** (read each balloon first, keep the enhancement only if it reads the same) is a working safety net. It lifts binarisation from 30.0% back to 50.9% PP-OCR and from 69.1% to 84.6% VLM, but only back to Lanczos level. Levels + guard gives the best row (VLM+dict 86.9%, 64/84 diacritics, fewest invented words), still within noise of Lanczos.
- The legibility path is **reading, not pixels**: 005a (VLM + dictionary) and 005c (re-lettering). The pixel path for text stays Lanczos (optionally plus levels for looks).

## Research
- **Segmentation:** classical. The union of PP-OCR line boxes from 8 cached detector runs (003a: v5 + v6m on raw, linear, cubic, Lanczos; via 005a `bake.line_boxes`), filtered against art false positives:
  - a box must be confirmed by a second detector run (IoU > 0.5)
  - at least 50% of its pixels must be paper (> 0.75 × the page's 95th-percentile luminance)
  - padded by 0.35 × line height, Gaussian-feathered (σ = 0.25 × median line height), and alpha-composited over the Lanczos page.
  - The VLM readers of 005a return text, not boxes. Qwen VL grounding was not used: the detector union already finds the balloons, and the mask is checked by eye (`masks/`).
- **Text-specific SR, researched:**
  - TextZoom family (TSRN, TBSRN, TATT, LEMMA, PEAN, TIGER): trained on 16×64 → 32×128 English scene-text word crops at ×2. Weights are mostly on Google Drive / Baidu. The usable official one is PaddleOCR `sr_telescope` (TBSRN, Apache-2.0, also as GGUF in `cstr/text-super-resolution-gguf`), but it needs a Paddle→torch port of TBSRN plus STN. **Not run:** a 16 px-high English word model is a poor match for 10-14 px Croatian hand-lettered lines with ~1 px carons. TBSRN/TATT-style text priors would also *push* glyphs towards English letterforms, which is the invention risk.
  - Diffusion text SR (TiGeSR, CVPR 2026, Apache-2.0 on HF; TADiSR; DiffTSR): SD-3.5-based generative priors. Ruled out on fidelity grounds: generative glyph priors are exactly what invents letters.
  - Document restoration: DocRes (weights on OneDrive), Doc-SR (ESRGAN on grayscale documents). Not run: 003c already showed ESRGAN-type GAN SR invents strokes.
  - **Run:** `clark-labs/clark-swin2sr-lightweight-x2-textstudy` (Apache-2.0, Swin2SR-lightweight ×2 continued on 107k realistic dense-text/UI images with blur/JPEG/resample degradations). It is the only locally runnable, permissively licensed, text-trained SR found that is not generative. Its base model `caidas/swin2SR-lightweight-x2-64` (Apache-2.0) is run as a control for "does text training help".
    - textstudy `model.safetensors` sha256 `b724ac38bb257f3fdfa3eb78eae13440b9d6865dee5445aaf14e517760d2471f`
    - base `model.safetensors` sha256 `1b7a135af7de4287289c59939bf735de5afa9927a943bd946920acdcf4dd6365`
- **Vectorisation:** `potracer` 0.0.4 (pure-Python port of Potrace, GPL-2). Product note: Potrace and its .NET ports (CsPotrace) are GPL, so this would need a licence decision. It did not earn one.
- **Binarisation:** Sauvola (k = 0.2, R = 128, window = 2 × line height) via OpenCV box filters, with an anti-aliased ramp (±12 grey levels) for the upscale-then-binarise variant.

## How to Run
```bash
O=C:/dev/tmp/comics/spikes/005b-segment-enhance; A=C:/dev/tmp/comics/spikes/003a-sr-classical
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe   # 005a venv + potracer (uv pip install potracer)
# Ollama as in 005a (models under the 005a spike dir), needed for vlm/guard
cd .planning/spikes/005b-segment-enhance
$PY enhance.py cand                       # all seg-* candidates + vector-all -> $O/cand/<name>/<Id>.png (+timing.json), $O/masks
$PY enhance.py cand seg-vector4           # 4x-source potrace variant
$PY enhance.py vlm  linear cubic seg-levels ...   # qwen3.5:9b l2 page + dict; lanczos always first -> $O/vlm.json
$PY enhance.py ink  seg-levels ...        # added/removed ink + connected-component change vs Lanczos in text regions
$PY enhance.py guard seg-up-bin           # OCR-before-upscale guard -> $O/cand/seg-up-bin+guard
J=C:/dev/tmp/comics/spikes/shared/build/bin/SrJudge/Release/net11.0/win-x64/SrJudge.exe
$J score --inputs $A/inputs --out $O/score --model v6m lanczos=$A/cand/lanczos linear=$A/cand/linear seg-levels=$O/cand/seg-levels ...
$PY enhance.py viewer                     # $O/viewer.html
```
- Viewer: `C:\dev\tmp\comics\spikes\005b-segment-enhance\viewer.html`. It has the summary table (both judges, ink check, time), then per GT page the text mask overlay and up to 6 balloon crops at archival size for every method, next to the raw source pixels, plus each method's VLM text with missed words. It links the synced-zoom SrJudge viewer (`score/viewer.html`, with PP-OCR text and confidence per page).
- Logs: `cand.log`, `cand_v4.log`, `score.log`, `serve.log`.

## What to Expect
- `cand` prints one line per method and target with ms. Python, CPU OpenCV, GPU only for Swin2SR.
- `vlm` prints one line per method: plain and +dict recall, diacritic words, invented words, per-page hits.
- `guard` prints KEEP/FALLBACK per balloon with lost/new words, then `kept n/70`.

## Investigation Trail
1. **First mask** (all detector boxes) covered hatching on roofs and faces: PP-OCR's detector fires on dense art. Adding second-run agreement plus a paper-fraction test removed most of it (HR_049: 261 → 226 boxes). A few art leaks remain next to captions (visible in `masks/`). They are harmless for the neutral treatments, and every non-neutral treatment failed inside the lettering anyway.
2. **Swin2SR on a whole page** overflowed the 12 GB card (a game was also holding VRAM) and spilled into shared memory, so it crawled. Fixed by tiling at 96 px with 16 px overlap (fixed shape, as 001 recommends).
3. **potracer traces falsy pixels** and returns x = column, y = row. It was checked on an asymmetric test bitmap before use.
4. **The 2x-source vector trace merged letters.** A 4x-source trace (`seg-vector4`) follows the strokes more closely: components −7% vs −14%, VLM 51.9% vs 44.4%. It is still far below Lanczos, and slow in pure Python (39-76 s on a spread).
5. **VLM page-read noise is large.** The 003a `linear` page reads 76.1% because qwen3.5:9b dropped most of HR_012 (32/100), against 80/100 for `cubic`. Only a gap of more than about 5 points, plus a consistent per-page direction, separates methods on this judge.
6. **Viewer checked in headless Edge** (summary table, masks and balloon galleries render; `viewer_check.png`). The `cubic` row has no PP-OCR numbers in this run's table; its 003a score is 51.9%.
7. **Guard:** see Results. It uses 005a's cached qwen3.5:9b reads of the raw balloon crops (l2) as the "read first" text, and re-reads each enhanced balloon (archival crop, INTER_AREA to l2). A balloon keeps the enhancement only if no word is lost or added.

## Results

### Summary (HR = 6 GT pages / 540 words / 84 diacritic words; SY = 8 synthetic strips; IT = 3 degraded Italian pages)
| Method (text regions; art = Lanczos) | PP-OCRv6m HR recall | HR pages < raw | SY false dia | IT F1 | VLM recall | **VLM+dict recall** | VLM+dict dia | VLM invented | components Δ | s/HR page |
|---|---|---|---|---|---|---|---|---|---|---|
| raw (no upscale) | 53.0% | - | 20 | 79.2% | - | - | - | - | - | 0 |
| **lanczos (baseline)** | 51.3% | 3 | 18 | **89.4%** | 83.7% | **85.6%** | 62 | 112 | 0 | 0.06 |
| linear (control) | **56.1%** | 2 | 17 | 85.3% | 75.0% | 76.1% | 59 | 96 | −1.8% | 0.01 |
| cubic (control) | 51.9% | 3 | 17 | 85.9% | 82.0% | 83.9% | 62 | 112 | - | 0.01 |
| **seg-levels** (local paper/ink stretch) | 51.3% | 3 | 20 | 87.9% | **84.4%** | **86.1%** | 62 | 113 | −10.8% | 5.4 |
| seg-clahe | 47.6% | 4 | 19 | 88.3% | 83.1% | 85.6% | 59 | 123 | −3.9% | 1.6 |
| seg-bin-up (Sauvola at source, then upscale) | 17.2% | 5 | **40** | 42.3% | 42.6% | 43.1% | 17 | 212 | −14.6% | 1.6 |
| seg-up-bin (upscale, then soft Sauvola) | 30.0% | 5 | 20 | 75.8% | 67.8% | 69.1% | 48 | 157 | −9.6% | 2.1 |
| seg-vector (potrace, 2x-source binary) | 16.9% | 5 | 24 | 49.1% | 44.1% | 44.4% | 21 | 200 | −14.3% | 9.8 |
| seg-vector4 (potrace, 4x-source) | 24.4% | 5 | 18 | 67.3% | 50.9% | 51.9% | 29 | 162 | −7.0% | 30.6 |
| seg-gensr (Swin2SR ×2 generic) | 36.7% | 4 | 16 | 86.4% | 77.6% | 80.0% | 54 | 151 | +24.1% | 6.1 |
| seg-textsr (Swin2SR ×2 text fine-tune) | 37.0% | 5 | 14 | 85.2% | 78.7% | 80.6% | 56 | 146 | +26.7% | 7.8 |
| seg-textsr4 (text SR ×2 twice) | 30.9% | 5 | 13 | 87.5% | 70.7% | 73.1% | 50 | 153 | +91.5% | 25.6 |
| seg-textsr+up-bin | 32.2% | 5 | 20 | 82.7% | 72.8% | 75.4% | 49 | 152 | +43.7% | 6.9 |
| vector-all (side check: whole page potrace) | 15.6% | 5 | 23 | 41.4% | 44.4% | 45.6% | 21 | 218 | −20.8% | 35.7 |
| lanczos+guard (control) | 51.3% | 3 | 18 | 89.4% | 83.7% | 85.6% | 62 | 112 | 0 | +11.4 |
| **seg-up-bin+guard** | 50.9% | 5 | 20 | 75.8% | 82.8% | 84.6% | 61 | 119 | - | +15 |
| **seg-levels+guard** | 51.5% | 2 | 20 | 87.9% | 84.4% | **86.9%** | **64** | **106** | - | +12 |

- The VLM is qwen3.5:9b (005a best single reader), reading the archival page downscaled with INTER_AREA to 2x raw (005a's best input scale), plus the 005a diacritic-only dictionary pass. The Lanczos row reproduces 005a (86.9% on the direct l2 page) within noise.
- "components Δ" = mean per-page change in the connected-component count of ink (Sauvola) inside the text mask, against Lanczos. Negative = strokes merged, positive = strokes fragmented. Added/removed ink at a ½-source-px tolerance stayed small for every method (≤ 2.1% added, ≤ 0.5% removed). The damage is topology, not displaced ink.
- Time is the text treatment plus compositing per HR page (Python, 16-thread CPU OpenCV; Swin2SR on the RTX 4080 Laptop GPU, shared with a game and Ollama). Quality decides, not time.

### Per-page HR recall, PP-OCRv6m
| Page | raw | lanczos | linear | seg-levels | seg-clahe | seg-up-bin | seg-textsr | seg-vector |
|---|---|---|---|---|---|---|---|---|
| 002 (10 w) | 70.0 | 70.0 | 70.0 | 70.0 | 70.0 | 60.0 | 50.0 | 50.0 |
| 003 (11 w) | 63.6 | 81.8 | 45.5 | 81.8 | 81.8 | 90.9 | 81.8 | 81.8 |
| 010 (227 w) | 59.0 | 57.7 | 66.1 | 58.1 | 51.5 | 36.1 | 42.7 | 21.1 |
| 012 (100 w) | 47.0 | 47.0 | 46.0 | 48.0 | 44.0 | 16.0 | 25.0 | 2.0 |
| 025 (127 w) | 59.1 | 54.3 | 60.6 | 55.1 | 52.8 | 33.1 | 42.5 | 18.9 |
| 049 (65 w) | 24.6 | 21.5 | 27.7 | 16.9 | 20.0 | 9.2 | 15.4 | 4.6 |

The only gains are on the 11-word title page 003 (big title lettering, where binarisation helps by one word). On every dense page the stroke-changing methods lose 10-45 points.

### Invented glyphs
- **SY false diacritics:** source binarisation invents (40, against the 20 noise floor), and so does vectorisation (23-24). SR and the up-bin ramp stay at or under the floor (13-20). The low SR numbers are the 003b effect: SR erases letters, so fewer letters are left to misread.
- **VLM invented words** rise from 112 (Lanczos) to 146-218 for every stroke-changing method. Levels/CLAHE stay at 113-123.
- **Topology:** binarise/vector merge strokes (Š → S-blob, letters glued: `OBJASNIM` → `OB-JAGNIM`-like blobs in the crops); SR fragments strokes into texture (+24 to +92% components).
- **By eye** (viewer gallery): `seg-up-bin` is the crispest, "printed-looking" lettering. It reads well where the source is clean and badly where it is not. That is the trap: it *looks* more legible while the readers measure it as less legible. Carons that are 1 source px never survive any threshold.

### OCR-before-upscale guard
Each of the 70 HR balloon blocks (005a `crops.json`) is read first from the raw page: 005a's cached qwen3.5:9b read of the l2 crop. The enhanced balloon is re-read the same way. The enhancement is kept only if no word is lost or added; otherwise that balloon falls back to Lanczos (feathered).

| Guarded method | balloons kept | PP-OCRv6m HR | VLM+dict HR | vs unguarded |
|---|---|---|---|---|
| lanczos (control: nothing changed except the resample path) | 46/70 | 51.3% | 85.6% | - |
| seg-levels | 44/70 | 51.5% | 86.9% | +0.2 / +0.8 |
| seg-up-bin | 28/70 | 50.9% | 84.6% | **+20.9 / +15.5** |

- **The guard works as a safety net.** It turns the crisp-looking but damaging up-bin binarisation from −21 / −17 pts into −0.4 / −1.0 pts against Lanczos. That is within noise of Lanczos, so it is safe, but it is still no gain.
- **The guard is noisy.** On plain Lanczos it rejects 24/70 balloons (34%), because the VLM's crop read changes with tiny resample differences (archival → l2 INTER_AREA vs 005a's direct l2 Lanczos). Of the 46 balloons that are stable under that control, up-bin fails 19 (41%). That is the real damage signal. A product guard needs either agreement over 2+ reads/readers or a word-level tolerance, and it costs one VLM call per balloon (~11 s/page here).
- **levels+guard is the best row of the spike** (VLM+dict 86.9%, 64/84 diacritics, fewest invented words, 106), but the gain over Lanczos is +1.3 VLM / +0.2 PP-OCR. That is inside the noise, so it is not a validated improvement.

### Surprises
- The look/legibility gap: binarised and vectorised lettering looks clearly sharper to a human at a glance, yet both readers lose a third to a half of the words. Thresholding a ~1-px-stroke source commits to a guess at every ambiguous pixel, and the guess is wrong often enough to merge or split letters.
- The text fine-tune of Swin2SR is no better than the generic Swin2SR (80.6% vs 80.0% VLM; 37.0% vs 36.7% PP-OCR). Typeset UI text is not hand lettering.
- A levels stretch alone, which only whitens paper and darkens ink, is the one treatment that is not worse. It makes the balloons look cleaner for free, which may matter for the archival look and for 005c (balloon cleaning).
- Segmentation itself works: the paper-fraction + second-run-agreement filter gives a usable lettering mask from detector boxes we already compute for QA.

### What this means for the product
- **Do not build a text-pixel enhancement stage** (binarisation, vectorisation, text SR) into the restoration path. Text regions stay Lanczos, the same as art.
- **Optional, cosmetic:** levels-stretch inside the text mask (paper → white, de-yellowed) is OCR-neutral on both readers. It is a candidate for the "yellow paper" pain (#7), not for legibility.
- **Legibility comes from reading** (005a: VLM + dictionary, 86-87% recall) and, if the user wants crisp lettering, from **re-lettering** (005c): typeset the read text, rather than sharpening the scanned pixels.
- The text mask (detector-union + filter) is reusable for 005c balloon cleaning and for QA region scoring.
