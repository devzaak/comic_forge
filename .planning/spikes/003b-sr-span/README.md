---
spike: "003b"
idea: fidelity-sr-dewarp
name: sr-span
type: comparison
validates: "Given SPAN (Apache-2.0) exported to ONNX and run tiled at a fixed tile shape on ORT DirectML, then resized in OpenCV to the archival target, when judged by the shared SrJudge (PP-OCRv6 medium) against the 003a baseline, then OCR is no worse than raw, no glyphs are invented, and it beats Lanczos"
verdict: INVALIDATED
related: ["001-stack-smoke", "002-ocr-judge", "003a-sr-classical", "003c-sr-realesrgan"]
tags: [sr, onnx, directml, span]
---

# Spike 003b: sr-span

## What This Validates
Can SPAN, a PSNR-trained (non-GAN) efficient SR net, beat the 003a classical baseline on the real Croatian scans without inventing glyphs? The 003a gates:
- HR recall above Lanczos 51.3% (ideally above linear 56.1%)
- IT word F1 above Lanczos 89.4%
- SY false diacritics at or below about 20
- regress below raw (53.0%) on no more than 2 of 6 HR pages

It also checks the runtime side: a fixed-shape ONNX on DirectML with every node on the GPU, seamless tiling, and time per page.

**Short answer: no.** The DirectML pipeline works perfectly: every node runs on DML, DML vs CPU differs by 7e-6, tile seams stay below half an 8-bit level, and a page takes 0.2-0.45 s. But SPAN wrecks the OCR on real scans. HR recall falls to 29.8% for x4 and 39.8% for x2, against 51.3% for Lanczos. Diacritic hits fall from 9 to 2-4 of 84, and 5 of 6 HR pages regress below raw. A non-local-means pre-denoise does not rescue it (28.5% / 37.8%). On out-of-distribution input the model is numerically unstable: it outputs values from -13 to +24 on a 0-1 scale, and blob artifacts swallow whole glyphs. The same blobs appear in the reference PyTorch model, so they are not caused by the export or by DML.

## Research
- **Source and license.** Code: github.com/hongyuanyu/SPAN, Apache-2.0 (`LICENSE.txt`, cloned 2026-12-11).
  - Weights: the official checkpoint zip linked from the repo README, `https://drive.google.com/file/d/1iYUA2TzKuxI0vzmA-UXr_nB43XgPOXUg` (`span.zip`, 1,326,754,357 B, SHA-256 `675b653c5e730e149bb75864e04e4f3440fe8eb46e1c6f44d21b973fb5f747dc`). The zip holds `spanx{2,4}_ch{48,52}.pth` plus test visualisations.
  - The repo states no separate weight license. A third-party Hugging Face card (fastforks/span) calls the weights research-use. That claim is unverified; settle it before shipping SPAN weights.
- **No pre-converted ONNX of the official weights was found.** OpenModelDB has only community SPAN fine-tunes with mixed licenses (CC-BY-4.0, CC-BY-SA, CC-BY-NC-SA), and ncnn or `.hbm` ports. I converted the official weights myself in the throwaway venv (`C:\dev\tmp\comics\_venv`, torch 2.15.0+cpu, onnx 1.23.2, opset 17).
- **Models used** (ch48 = the NTIRE-winning size, about 0.4 M params):

| File | SHA-256 |
|---|---|
| `spanx2_ch48.pth` | `561fd5cf419a23d4de1231ce258180f61aee4aa8caa1aaaa783769c7301847bc` |
| `spanx4_ch48.pth` | `28fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402` |
| `spanx2_ch48_t256.onnx` (1x3x256x256 to 512x512) | `506087f8460e20b23559015abdb6f28d1f2f91ff0b5342e1185bc8e210b21718` |
| `spanx4_ch48_t256.onnx` (to 1024x1024) | `2efeb0b706a4cdfee2c9cc47fd86358331a0a2fc7819686a1e32a338a6372d86` |
| `spanx2_ch48_t128.onnx` | `af4acdb74f51d6462473f01c20c7955bb4cf2298ff198063a364cb5018110b57` |
| `spanx4_ch48_t128.onnx` | `06b9fa245b7b8cbb7ff5f536016b25bbf062b1ffc5609ea6286b1586c0db95fa` |

- **Training degradation.** SPAN is trained on DIV2K/LSDIR with plain bicubic downsampling: clean input, no JPEG, no blur, no noise. The Croatian scans are blurry, JPEG-blocked and paper-textured, so they are far outside what the model has seen.
- **Pipeline.**
  - `SrSpan` reflect-pads the page by 16 px and runs fixed 256x256 tiles at a step of 224, keeping only each tile's interior.
  - It applies the x2 or x4 model (or x2 twice), clamps to 0..1, then resizes in OpenCV to the exact `DstW x DstH` from `targets.json` with Lanczos4 or linear. The remaining factor is about 1.5-1.75x after x4 and 3-3.5x after x2.
  - Resampling stays in OpenCV, outside the graph, per spike 001.

## How to Run
```bash
D=C:/dev/tmp/comics/spikes/003b-sr-span; P=C:/dev/tmp/comics/_venv/Scripts/python
# 1. weights: download span.zip (link above) to $D/dl/gdrive (gdown 1iYUA2TzKuxI0vzmA-UXr_nB43XgPOXUg), extract spanx{2,4}_ch48.pth to $D/dl,
#    and git clone https://github.com/hongyuanyu/SPAN $D/dl/span_repo
# 2. export (venv needs torch cpu, onnx, onnxruntime); prints torch-vs-ORT parity on a smooth input
for s in 2 4; do $P -I export_span.py $D/dl/span_repo $D/dl/spanx${s}_ch48.pth $s 256 $D/mdl/spanx${s}_ch48_t256.onnx; done
# 3. build + checks (EP attribution, DML vs CPU parity, seam test margin 16 vs 32)
cd .planning/spikes/003b-sr-span && dotnet build -c Release
E=$D/build/bin/SrSpan/Release/net11.0/win-x64/SrSpan.exe; I=C:/dev/tmp/comics/spikes/003a-sr-classical/inputs
$E --models $D/mdl --check $I/HR_049.png
# 4. candidates
$E --inputs $I --out $D/cand --models $D/mdl span4+lanczos span4+linear span2+lanczos span2x2+lanczos nlm5+span4+lanczos nlm5+span2+lanczos
# 5. score (003a outputs come from the OCR cache)
J=C:/dev/tmp/comics/spikes/shared/build/bin/SrJudge/Release/net11.0/win-x64/SrJudge.exe; A=C:/dev/tmp/comics/spikes/003a-sr-classical; C=$D/cand
$J score --inputs $I --out $D --model v6m lanczos=$A/cand/lanczos linear=$A/cand/linear nlm5+cubic=$A/cand/nlm5+cubic \
  span4+lanczos=$C/span4+lanczos span4+linear=$C/span4+linear span2+lanczos=$C/span2+lanczos span2x2+lanczos=$C/span2x2+lanczos \
  nlm5+span4+lanczos=$C/nlm5+span4+lanczos nlm5+span2+lanczos=$C/nlm5+span2+lanczos
```
- Logs: `check.log`, `run.log`, `run_nlm.log`, `score.log` and `score2.log` under `C:\dev\tmp\comics\spikes\003b-sr-span\`.
- Viewer: `C:\dev\tmp\comics\spikes\003b-sr-span\viewer.html`.
- `--cpu` runs the same methods on the CPU EP, and `--tile 128` uses the 128 models.

## What to Expect
- `--check` prints `x2/x4 nodes by EP: DmlExecutionProvider[DmlFusedNode_0_0] x4`, with no CPU nodes. It then prints the seam and parity lines; see Results.
- The candidate run prints one line per method and page, with the median of 3 timed runs after a warm-up. The timing covers SR plus the final resize, not decode or encode.
- `score` prints per-page lines and a `SUMMARY` per method. The viewer is the shared SrJudge layout: a summary table, then per-page metrics and aligned zoom panes.

## Investigation Trail
1. **No ready ONNX.** The official weights exist only as a Google Drive zip. Community SPAN models on OpenModelDB are other people's fine-tunes, many non-commercial, so I exported the official `.pth` myself.
2. **First export: parity was wrong** (torch vs ORT max|diff| 2.3).
   - Root cause: `SPAB` uses `SiLU(inplace=True)`, which also rewrites the tensor `out1` that it returns. That tensor becomes `out_b5_2`, which feeds `conv_cat`. The tracer does not replicate this mutation.
   - Fix: `export_span.py` patches `SPAB.forward` with an inplace-free version that returns the activated `out1`. Patched vs original torch: exactly 0.0.
3. **The remaining "diff" (0.2-0.7) was the test input, not the export.** Uniform noise drives SPAN's outputs to ±500, where fp32 rounding dominates. On a smooth image-like input, torch vs ORT is 1.4e-6 to 1.6e-6 for all 4 ONNX files. This was the first hint of the instability found later.
4. **DML checks on HR_049 (789x535 spread).**
   - The whole graph fuses into one `DmlFusedNode`, with 0 CPU nodes.
   - DML vs CPU: 2.6e-6 (x2), 7.4e-6 (x4).
   - Seams, margin 16 vs 32: 1.7e-3 max (x2, t128) and 4.7e-4 (x4, t256). Both are below half an 8-bit level (1.96e-3), so margin 16 is invisible. SPAN's receptive field is 21 3x3 convs, about 21 px of radius; margin 16 is enough in practice.
5. **First score: SPAN loses badly on HR** (see Results). A visual check on HR_010 showed SPAN turning JPEG blocks and paper grain into hatching and stroke-like edges. In `VAM REKL`, the L gains a bar.
6. **Hypothesis: input noise drives it. Test: `nlm5` pre-denoise** (the 003a NLM, h=5, at source size). It made no difference: HR 28.5% for x4 and 37.8% for x2. The artifacts are not only JPEG noise. They are SPAN's bicubic-trained prior misreading blurred real-world text.
7. **SY catastrophe.** `span2x2` on SY_cap05 (the smallest strip) returned 0 OCR lines. The output is covered in coloured-speckle blobs that erase whole words, and plain x2 and x4 show the same blobs on single letters.
   - Reproduced in the reference PyTorch model on the full image: output range **-13.4 to +23.9**, with 38% of pixels outside 0..1. HR_010 stays at -0.20 to 1.10.
   - So this is model instability on sharp, tiny, JPEG-compressed text, not a DML, tiling or export bug. The attention `(out3 + x) * (sigmoid(out3) - 0.5)` chained 6 times can blow up, and clamping cannot undo it, because the blob has already replaced the glyph.

## Results

### Summary (PP-OCRv6 medium; HR = 6 GT pages / 540 words, SY = 8 strips / 280 words, IT = 3 pages)
| Method | HR recall | HR pages below raw | HR diacritic words | SY recall | SY diacritic | SY false diacritic | IT word F1 | SR+resize ms / HR page | Collapses |
|---|---|---|---|---|---|---|---|---|---|
| raw | 53.0% | - | 12/84 | 88.6% | 74/96 | 20 | 79.2% | 0 | 0 |
| lanczos (003a) | 51.3% | 3 | 9/84 | 88.2% | 76/96 | 18 | **89.4%** | 57 | 0 |
| linear (003a) | **56.1%** | 2 | 15/84 | 89.3% | 75/96 | 17 | 85.3% | 7 | 0 |
| nlm5+cubic (003a) | 51.9% | 3 | 11/84 | **90.7%** | 77/96 | 19 | 88.0% | 1073 | 0 |
| span4+lanczos | 29.8% | 5 | 2/84 | 83.6% | 66/96 | 14 | 87.1% | 346 | 0 |
| span4+linear | 30.9% | 5 | 3/84 | 82.9% | 63/96 | 16 | 88.4% | 346 | 0 |
| span2+lanczos | 39.8% | 5 | 4/84 | 66.8% | 51/96 | 18 | 85.0% | 181 | 0 |
| span2x2+lanczos | 30.7% | 5 | 2/84 | 60.0% | 47/96 | 13 | 81.6% | 538 | **1** (SY_cap05) |
| nlm5+span4+lanczos | 28.5% | 5 | 3/84 | 83.2% | 65/96 | 13 | 87.4% | 1404 | 0 |
| nlm5+span2+lanczos | 37.8% | 5 | 5/84 | 68.9% | 52/96 | 18 | 82.8% | 1229 | 0 |

The gates against 003a: HR recall fails, every variant is 11-23 points below Lanczos. IT F1 fails narrowly (87.1-88.4 vs 89.4). The regression rule fails, with 5 of 6 pages below raw against an allowed 2. Only SY false diacritics passes (13-18). It passes because SPAN destroys letters rather than adding accents: diacritic hits also fall, from 76 to 47-66 of 96.

### Per-page HR recall (%)
| Page | Words | raw | lanczos | span4+lanczos | span4+linear | span2+lanczos | nlm5+span2+lanczos |
|---|---|---|---|---|---|---|---|
| 002 single | 10 | 70.0 | 70.0 | 40.0 | 50.0 | 50.0 | 50.0 |
| 003 single (title lettering) | 11 | 63.6 | 81.8 | 81.8 | **90.9** | **90.9** | **90.9** |
| 010 spread | 227 | 59.0 | 57.7 | 35.2 | 35.7 | 45.8 | 42.7 |
| 012 spread | 100 | 47.0 | 47.0 | 14.0 | 20.0 | 32.0 | 29.0 |
| 025 spread | 127 | 59.1 | 54.3 | 35.4 | 33.9 | 44.9 | 44.1 |
| 049 spread (degraded, SFX) | 65 | 24.6 | 21.5 | 13.8 | 12.3 | 10.8 | 10.8 |

The only gain is HR_003: large, clean title lettering, where 1 word is 9 points. The dense small dialogue on spreads collapses. On the tiny 350x500 cover HR_001 (no GT), SPAN finds 7-9 lines against 6 for raw, with confidence 0.96-0.985, so there is no collapse there.

### IT (degraded Italian, word F1 vs full-res OCR)
| Page | raw | lanczos | span4+lanczos | span4+linear | span2+lanczos |
|---|---|---|---|---|---|
| IT_10 | 83.5 | 88.5 | 88.5 | 88.5 | 81.2 |
| IT_15 | 87.6 | 93.6 | **95.8** | **96.7** | 93.9 |
| IT_25 | 66.7 | **86.1** | 77.1 | 80.0 | 80.0 |

On the cleanest input (IT_15, a synthetic downscale of a good master) SPAN x4 beats Lanczos by 2-3 points. That is the in-distribution case SPAN was trained for. As soon as the input carries real blur, JPEG or texture, it loses.

### Timing (RTX 4080 Laptop, DML, ORT 1.24.4, tile 256, median of 3; SR + OpenCV resize)
- x4 + Lanczos: 198-241 ms on singles (350-388 px wide), 431-444 ms on spreads (about 790x550).
- x2 + Lanczos: 107-116 ms on singles, 230-239 ms on spreads.
- x2 twice: 327-372 ms on singles, 675-695 ms on spreads.
- With NLM pre-denoise: +1.0-1.2 s, all on the CPU.
- Tile 128 (step 96) vs 256 (step 224): 201 vs 198 ms on HR_001 and 501 vs 444 ms on HR_010. Use 256.
- Session creation: 725-925 ms for the first session including DML device init, 155-223 ms after that.
- Most of each page's time is CPU work: copying HWC to CHW per tile, `AsEnumerable().ToArray()`, and the Lanczos resize (31-75 ms). The DML kernels themselves were not timed separately. Even untuned, it is 3-6x cheaper than one OCR pass (11 s).
- ONNX size is about 1.7 MB per model. Output PNG sizes match 003a (target-sized).

### Surprises
- **"PSNR-oriented, so it won't hallucinate" is false on real scans.** SPAN does not invent diacritics, but it invents stroke texture and blobs, and that destroys letters. QA-05 must judge "no invented glyphs" by recall, not only by false diacritics. SPAN scored the best false-diacritic numbers (13-14) precisely because it erases text.
- **SPAN outputs can explode** on out-of-distribution input, to -13..+24 on a 0-1 scale. That would need a runtime guard (output range or OCR-collapse check) in any product SR stage, even for a "safe" model.
- **The inplace SiLU in the official arch silently breaks a naive ONNX export.** An off-the-shelf "SPAN ONNX" from a third party could carry this bug. Always check parity on a natural image, not on noise.
- **The DirectML side is a non-issue:** one fused node, no CPU fallback, deterministic seams. The 001 fixed-tile advice holds, and a 256 tile is the sweet spot.

### Verdict: INVALIDATED
SPAN (official ch48 x2/x4 weights, bicubic-trained) fails the 003a gates on real Croatian scans:
- HR recall 29.8-39.8% vs Lanczos 51.3%
- 5 of 6 HR pages below raw
- IT F1 87.1-88.4% vs 89.4%

Pre-denoising does not fix it. **Keep Lanczos (or linear) as the product default.** What this means for 003c: Real-ESRGAN anime_6B is trained with a real-world degradation pipeline (blur, noise, JPEG), so it may handle the inputs that broke SPAN. It is also a GAN, though, so invented strokes are the expected risk. Judge it by HR recall and per-page regressions, not by false diacritics alone. Any SR model in the product needs the OCR-regression gate (QA-05) per page, with a fallback to Lanczos.
