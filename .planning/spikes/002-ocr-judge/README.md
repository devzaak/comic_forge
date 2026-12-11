---
spike: "002"
idea: fidelity-sr-dewarp
name: ocr-judge
type: standard
validates: "Given RapidOcrNet ONNX on net11, when reading a raw scan crop, then it returns text + confidence for Č Ć Ž Š Đ"
verdict: PARTIAL
related: ["001-stack-smoke", "003a-sr-classical", "003b-sr-span", "003c-sr-realesrgan"]
tags: [ocr, qa, onnx, rapidocr, paddleocr]
---

# Spike 002: ocr-judge

## What This Validates
Whether a local OCR in a net11.0 console app can act as the judge for the SR spikes 003a-c. The questions were:
1. Does RapidOcrNet (PaddleOCR ONNX det + cls + rec) run on net11 and return per-line text and confidence?
2. Does it read real Croatian/Serbian scans at ~350-390 x 500-591 px per page, and the Italian pages at ~1100 x 1600 px?
3. Does it handle Č Ć Ž Š Đ? Is a different Latin or multilingual recognition model needed?
4. How fast is it?
5. When the input is upscaled (Lanczos 2x/4x), does the OCR score move in a way that can rank upscalers?

**Short answer:** RapidOcrNet works and is deterministic. On the real Croatian scans it reads almost no diacritics, whatever the model or upscale. Its confidence score does not track accuracy, so it cannot rank upscalers. Score 003a-c with word recall against reference text, not with confidence.

## Research
- NuGet (2026-12-11): `RapidOcrNet` **4.2.0** (BobLd, Apache-2.0) targets net8.0 and net10.0 and runs on net11 without changes. It depends on `Microsoft.ML.OnnxRuntime` **1.29.0** (the CPU package), `SkiaSharp` 3.119.1 and `Clipper2` 2.0.0. There is no OpenCV dependency.
- Bundled models (PP-OCRv5, Apache-2.0, from PaddleOCR via RapidAI). They are copied to `models/v5/` next to the exe:
  | File | Bytes | SHA-256 |
  |---|---|---|
  | `ch_PP-OCRv5_mobile_det.onnx` | 4,819,576 | `4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae` |
  | `ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx` | 1,018,508 | `54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7` |
  | `latin_PP-OCRv5_rec_mobile_infer.onnx` | 7,904,513 | `b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a` |
  | `ppocrv5_latin_dict.txt` (502 chars, includes Č č Ć ć Ž ž Š š Đ đ and Italian À È É Ì Ò Ù) | 2,136 | `7629ffd77277fd4093b556769752ee9f7c881754a8544c79a7c438cd9a93d1e6` |
- **The bundled recognizer is already the Latin one**, so no extra Latin model is needed to get the dictionary coverage.
- PP-OCRv6 multilingual models (Apache-2.0). Downloaded from RapidAI's ModelScope repo, as listed in `RapidOCR/python/rapidocr/default_models.yaml`, tag v3.10.0. The SHA-256 values match the yaml. They are stored under `C:\dev\tmp\comics\spikes\002-ocr-judge\mdl\models\v6\`:
  | File | Bytes | SHA-256 |
  |---|---|---|
  | `PP-OCRv6_det_small.onnx` | 9,929,594 | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` |
  | `PP-OCRv6_rec_small.onnx` | 21,234,383 | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` |
  | `PP-OCRv6_det_medium.onnx` | 62,119,454 | `92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2` |
  | `PP-OCRv6_rec_medium.onnx` | 76,629,984 | `eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b` |
  | `ppocrv6_dict.txt` (18,708 entries; small and medium are identical) | 74,947 | from `.../paddle/PP-OCRv6/rec/PP-OCRv6_rec_small/ppocrv6_dict.txt` |
  - URL pattern: `https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/{det,rec}/<file>`
  - The RapidOcrNet README says the dictionary is `ppocrv6_small_dict.txt`. The library actually loads `models/v6/ppocrv6_dict.txt`.

## How to Run
```bash
cd .planning/spikes/002-ocr-judge
dotnet build -c Release        # bin/obj go to C:\dev\tmp\comics\spikes\002-ocr-judge\build
E=C:/dev/tmp/comics/spikes/002-ocr-judge/build/bin/OcrJudge/Release/net11.0/win-x64/OcrJudge.exe
O=C:/dev/tmp/comics/spikes/002-ocr-judge
C="C:/dev/tmp/comics/Dylan Dog Episode 1/Dylan Dog - ZS 1 - Doktor Ksabaras (1987)/01 Doktor Ksabaras"
I="C:/dev/tmp/comics/Dylan Dog Episode 1/001 - L.Alba.Dei.Morti.Viventi/Dylan.Dog.L.Alba.Dei.Morti.Viventi.L3G"
# real pages, hand-transcribed GT for HR 012 in gt/
$E --out $O/final_v5 --models $O/mdl --model v5 --preset python --gt gt --runs 3 --variants raw,l2,l4 "$C/001.jpg" "$C/012.jpg" "$C/049.jpg" "$I/10.jpg"
# synthetic Croatian lettering at cap height 5..24 px (exact GT)
$E --out $O/synth_py --synth 1 --preset python --runs 1 --variants raw,l2,l4
# Italian degraded to Croatian size, scored against full-res OCR
$E --out $O/it_v5 --models $O/mdl --model v5 --preset python --ref raw --variants raw,a0.33,a0.33+l3 "$I/10.jpg"
```
- `--model` takes `v5|v6t|v6s|v6m`. v6 needs `--models <dir>` that contains `models/v5` (for the classifier) and `models/v6`.
- `--preset` takes `default|python`.
- A variant is a chain of ops joined by `+`:
  - `a<f>`: INTER_AREA resize by factor f
  - `l<f>`: Lanczos4 resize by factor f
  - `c<f>`: cubic resize by factor f
  - `r<x>:<y>:<w>:<h>`: crop
  - `raw`: no op
- Output: `results.json` and `viewer.html` per run. Start from `C:\dev\tmp\comics\spikes\002-ocr-judge\viewer.html`, which indexes all runs.

## What to Expect
- `ORT providers: AzureExecutionProvider,CPUExecutionProvider  ORT=1.29.0.0`. Model init takes about 0.3-0.8 s.
- For each page and variant, one summary line with these fields:
  - time and detector time
  - number of lines and characters
  - char-weighted confidence
  - share of lines with confidence below 0.5
  - `det=True`: the repeated runs were bit-identical
  - GT word recall and diacritic-word count, when GT exists
  - word F1 against the reference variant
- Then one line per text line: mean confidence, minimum character confidence, and the text.

## Investigation Trail
1. **Model paths are relative to the CWD.** The `RapidOcrModelSet` presets use `models\v5\...` relative to the current directory, not the exe, so the first run threw `FileNotFoundException`. The spike pins them to absolute paths. The product must resolve them under `ModelsDirectory`.
2. **The `Default` preset finds almost no text on raw tiny pages.**
   - On HR 012 (791x550, two-page spread) it found **1 line ("00")**.
   - `Default` adds 50 px of padding and caps the long side at 1024, but it never upscales, so the DBNet detector sees letters about 6 px high and misses them.
   - The `PythonCompat` preset upsizes the short side to 736 for detection and finds **31 lines** on the same page.
   - Raising `LimitSideLen` to 1500 or 2200 finds more boxes (42-52) at 2-4x the detection time. It adds no clear accuracy.
   - Every later run uses `--preset python`.
3. **Ground truth.** HR 012 was transcribed by hand from 4x crops: 25 printed lines, 106 words, 16 of them with diacritics. The file is `gt/HR_012.txt`. Hyphenated words are kept split as printed, because the OCR reads line by line.
4. **Synthetic test, for exact GT.**
   - Seven lines rich in Croatian diacritics, plus one Italian control line, were rendered in Arial Bold.
   - They were INTER_AREA-downscaled to cap heights of 5, 6, 7, 8, 10, 12, 16 and 24 px, then saved as JPEG q60.
   - Calibration: the detector box height on the real HR pages is 14-16 px. On the synthetic images, cap 7-8 px gives the same box height. Italian lettering corresponds to about cap 15 px.
5. **Italian degrade test, for a reference without hand GT.**
   - The full-res Italian page's own OCR is the reference.
   - The page was INTER_AREA-downscaled to 1/2 and to 1/3; 1/3 is Croatian size. It was then Lanczos-upscaled back.
   - Score: word F1 against the reference.
6. **PP-OCRv6 small and medium** were tried as the multilingual alternative, with the `PythonCompat` preset. The README warns against `Default` with v6.
7. **DirectML probe** (in `C:\dev\tmp\comics\spikes\002-ocr-judge\dmlprobe`, not in the repo). See Results.
8. **Determinism:** every run did 1 warm-up and then N timed runs. The text and every character score were identical in all runs: 0 mismatches across all logs.

## Results

### Real Croatian page HR 012 against hand GT (106 words, 16 with diacritics), `PythonCompat`
| Model | Variant | Size | ms | Lines | Char conf | GT word recall | Diacritic words |
|---|---|---|---|---|---|---|---|
| v5 latin mobile | raw | 791x550 | 1527 | 31 | 0.843 | 29% | 0/16 |
| v5 | Lanczos 2x | 1582x1100 | 1680 | 26 | 0.813 | 27% | 0/16 |
| v5 | Lanczos 3x | 2373x1650 | 2252 | 39 | 0.808 | 34% | 0/16 |
| v5 | Lanczos 4x | 3164x2200 | 2002 | 38 | 0.808 | 38% | 0/16 |
| v5 | blur control (0.5x then Lanczos 2x) | 792x550 | 325 | **0** | - | 0% | 0/16 |
| v5, `Default` preset | raw | 791x550 | 603 | 1 | 0.592 | 0% | 0/16 |
| v6 small | raw / 2x / 4x | | 1552 / 2253 / 2777 | 16 / 28 / 24 | 0.80 / 0.79 / 0.80 | 19% / 26% / 18% | 0/16 |
| **v6 medium** | raw / 2x / 4x | | 10382 / 14210 / 19077 | 40 / 39 / 42 | 0.80 / 0.80 / 0.78 | **47% / 48% / 47%** | 2/16, 1/16, 2/16 |

Typical v5 output on raw text:
- `ONO STU SE ZATIM DESLO,VEC DE DOSTA` for `...ONO ŠTO SE ZATIM DESILO, VEĆ JE DOSTA` (J is read as D, Ć as C, Š as S).
- `SASUM DOBR-STO-` at confidence 0.79.
- Even the bold cover text loses its caron: `NISRO -DNEVNIK- 1987.` for `NIŠRO »DNEVNIK« 1987.` at 0.984.

### Synthetic Croatian lettering (exact GT, 12 diacritic words): word recall / diacritic words
| Cap px | v5 raw | v5 2x | v5 4x | v6s raw | v6s 2x | v6s 4x | v6m raw | v6m 2x | v6m 4x |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 54% / 1 | 63% / 1 | 60% / 3 | 74% / 6 | 86% / 9 | 74% / 7 | 83% / 7 | 86% / 8 | 77% / 7 |
| 6 | 54% / 1 | 80% / 6 | 69% / 7 | 54% / 7 | 86% / 8 | 86% / 8 | 66% / 6 | 77% / 7 | 71% / 7 |
| 7 | 83% / 6 | 89% / 9 | 89% / 9 | 69% / 7 | 83% / 9 | 89% / 9 | 83% / 9 | 91% / 10 | 91% / 10 |
| 8 | 91% / 9 | 91% / 9 | 91% / 9 | 91% / 9 | 91% / 9 | 91% / 9 | 91% / 9 | 89% / 10 | 89% / 10 |
| 10 | 91% / 9 | 91% / 9 | 91% / 9 | 91% / 9 | 94% / 11 | 91% / 10 | 94% / 10 | 91% / 9 | 86% / 9 |
| 12 | 83% / 7 | 89% / 8 | 91% / 9 | 89% / 11 | 94% / 11 | 94% / 11 | 97% / 11 | 97% / 11 | 97% / 11 |
| 16 | 91% / 9 | 89% / 8 | 89% / 8 | 94% / 10 | 91% / 10 | 97% / 11 | 97% / 11 | 97% / 11 | 97% / 11 |
| 24 | 89% / 8 | 91% / 9 | 89% / 8 | 97% / 11 | 94% / 10 | 100% / 12 | 97% / 11 | 97% / 11 | 97% / 11 |

Char-weighted confidence over all 72 synthetic runs stayed between **0.947 and 0.992**, while word recall ranged from 54% to 100%.

### Č Ć Ž Š Đ handling
- **v5 latin mobile (bundled):**
  - It **never outputs Đ**, at any size up to 24 px: `ĐAVO` becomes `DAVO`, `ČAĐ` becomes `ČAD`.
  - It reads `ĆE` as `ČE`, so it confuses Ć with Č.
  - From 16 px up it reads `MRŽNJA` as `MRŠNJA`.
  - Its ceiling is 9 of 12 diacritic words. Š and Ž are fine at 8 px or more. All diacritics drop out at 5-6 px.
- **v6 small and medium (multilingual):**
  - From 12 px up they read Đ and Ć: 11-12 of 12 diacritic words.
  - The remaining miss is mostly `ČAĐ` read as `ČAD`.
  - They sometimes emit Polish lookalikes, for example `MRŹNJA` and `MRŻNJA`.
- **Real HR scans:** every model reads **0-2 of 16** diacritic words. The caron is about 1 px on a blurry JPEG, so the source resolution sets the limit, not the dictionary.
- **Conclusion:** no different Latin rec model is needed for dictionary coverage. v6 medium is the better judge for Đ and Ć. No model reads the diacritics in the raw Croatian scans, so diacritic recovery cannot be the success metric for 003a-c on the HR pages.

### Italian page IT 10 degraded to Croatian size (word F1 against full-res OCR of the same model)
| Variant | v5 conf | v5 F1 | v6m conf | v6m F1 |
|---|---|---|---|---|
| raw 1095x1615 (reference) | 0.969 | - | 0.983 | - |
| 0.5x | 0.961 | 91% | 0.976 | 95% |
| 0.5x then Lanczos 2x | 0.973 | 94% | 0.984 | 98% |
| 0.33x (361x533) | 0.938 | 72% | 0.945 | 87% |
| 0.33x then Lanczos 3x | 0.960 | 84% | 0.967 | 89% |

Lanczos upscaling of degraded Italian pages recovers words: +12 points for v5 and +2 for v6m.

### Is the confidence trustworthy enough to rank upscalers? **No.**
Spearman rank correlation between char-weighted confidence and accuracy, across the variants of each set:
| Set | n | rho | Confidence range | Accuracy range |
|---|---|---|---|---|
| synth v5 | 24 | 0.69 | 0.947-0.986 | 54-91% |
| synth v6s / v6m | 24 / 24 | 0.61 / 0.57 | 0.95-0.99 | 54-100% |
| IT degrade v5 / v6m | 15 / 15 | 0.93 / 0.37 | 0-0.97 | 0-100% |
| HR 012 v5 (python) | 5 | 0.10 | 0-0.843 | 0-38% |
| HR 012 v6m | 3 | 0.00 | 0.783-0.802 | 47-48% |

- The correlation comes almost entirely from catastrophic cases: zero lines detected, or confidence collapsing. Inside the useful range, confidence is compressed into a 0.78-0.84 band on real HR pages and a 0.95-0.99 band on clean text. It often moves the wrong way:
  - Synthetic cap 6: raw scores 0.966 with 54% recall; Lanczos 2x scores 0.958 with 80% recall.
  - HR 012: raw scores 0.843 with 29% recall; 4x scores 0.808 with 38% recall.
- PP-OCR's CTC confidence is high even on wrong text. Diacritic-stripped words are read at about 0.97 (`COVJEK` 0.973), and garbled lines sit around 0.8.
- **What does work as a judge:**
  1. **Word recall against reference text.** Use hand GT on HR pages, which needs more pages than the one here. Use full-res OCR as the reference on Italian pages degraded to Croatian size. The metric clearly separates the conditions: 54% vs 80% on synthetic cap 6, 72% vs 84% on Italian at 0.33x, 29% vs 38% on HR 012.
  2. **Confidence or line count only as a catastrophe flag.** In the blur control, detection collapsed to 0 lines, and every metric caught that.
- **Noise floor:** on a single HR page, recall moved 27-38% between Lanczos 2x, 3x and 4x, and 18-26% for v6s, with no consistent trend. Differences under about 10 points on one page are noise. 003a-c need 5 or more GT pages, or several Italian pages, to separate upscalers.

### Timing (CPU, RTX 4080 Laptop host, ORT 1.29 CPU EP, deterministic)
| Model | Init | HR page raw (350-800 px wide) | HR 4x (≈3200x2200) | IT page 1100x1600 |
|---|---|---|---|---|
| v5 latin mobile (13.7 MB) | 0.77 s | 1.0-1.6 s (detection 0.35-0.73 s) | 1.6-2.1 s | 1.5 s |
| v6 small (31 MB) | 0.31 s | 1.5 s | 2.8 s | - |
| v6 medium (139 MB) | 0.51 s | 4.4-10.4 s (detection 3.0-3.5 s) | 10.8-19.1 s | 8.8-14.4 s |

- Recognition runs one crop at a time (`RecMaxDegreeOfParallelism=1`). Detection dominates on v6m.
- **DirectML does not help OCR.** Referencing RapidOcrNet next to `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 builds with no warning, but the CPU package's `onnxruntime.dll` silently wins (the same clash as in 001), and `AppendExecutionProvider_DML` throws `EntryPointNotFoundException`.
- Forcing the DML native with `<PackageReference Include="Microsoft.ML.OnnxRuntime" Version="1.29.0" ExcludeAssets="all" />` loads Managed 1.29 over native DML 1.24.4. That mix is unsupported. DML attaches and the output is identical (31 lines), but it is **slower**: 2.9-3.4 s per page on DML vs 1.5 s on CPU. The first run took 11 s, because every recognition crop has a new width and each new shape pays the DML first-run cost.
- **Keep OCR on CPU.**

### Surprises
- The `Default` preset (the library default) silently returns almost nothing on tiny pages. Always use short-side-adaptive detection (`PythonCompat`, LimitSideLen 736) for the HR scans.
- Synthetic text at the same pixel size as the HR lettering reads at 83-91%; the real HR page reads at 29-47%. Blur, JPEG damage and hand lettering cost more than the pixel count. A synthetic or degraded test set flatters the upscalers, so 003a-c must include real HR GT.
- v6 medium is the most accurate on real HR pages (47% vs 38%) but 6-10x slower. It suits batch QA, not interactive preview.
- RapidOcrNet's model paths are relative to the CWD, and its README names the wrong v6 dictionary file.

### Recommendation for 003a-c
- Judge with **PP-OCRv6 medium**, `PythonCompat`, CPU. Use v5 latin for quick iterations.
- Metric: **word recall against GT**.
  - Extend `gt/` to 5 or more HR pages, including a spread and dense dialogue such as 025.
  - Add a word-F1 check on 3 or more Italian pages degraded to 0.33x, scored against their full-res OCR.
- Report confidence only as a catastrophe flag, never as the ranking metric.
- Report diacritic-word counts on the synthetic set as the "no invented glyphs" signal. A candidate that turns `DAVO` into `ĐAVO` would be visible there.
