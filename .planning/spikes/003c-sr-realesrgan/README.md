---
spike: "003c"
idea: fidelity-sr-dewarp
name: sr-realesrgan
type: comparison
validates: "Given Real-ESRGAN (BSD-3-Clause) x4plus_anime_6B (and x4plus) exported to ONNX and run tiled at a fixed 256 tile on ORT DirectML with an output range guard, then resized in OpenCV to the archival target, when judged by the shared SrJudge (PP-OCRv6 medium) against the 003a baseline, then OCR is no worse than raw, no glyphs are invented, and it beats Lanczos (also at a reduced-strength blend with Lanczos)"
verdict: INVALIDATED
related: ["001-stack-smoke", "002-ocr-judge", "003a-sr-classical", "003b-sr-span"]
tags: [sr, onnx, directml, gan, realesrgan]
---

# Spike 003c: sr-realesrgan

## What This Validates
Real-ESRGAN is trained on a real-world degradation pipeline (blur, noise, JPEG), unlike SPAN's clean bicubic pairs. The question was whether that lets it handle the Croatian scans that broke SPAN (003b) without the GAN inventing strokes. The 003a gates:
- HR recall above Lanczos 51.3% (ideally above linear 56.1%)
- IT word F1 above Lanczos 89.4%
- SY false diacritics at or below about 20
- no more than 2 of 6 HR pages below raw (53.0%)

Per 003b, invented glyphs are judged mainly by HR recall and per-page regressions, not only by false diacritics. It also checks the runtime: a fixed 256 tile on DirectML with every node on the GPU, seamless tiling, an output range guard, and time per page. A reduced-strength blend with Lanczos (alpha 0.3 and 0.5) is the fallback attempt.

**Short answer: no.** Both models fail every OCR gate except false diacritics. HR recall is 39.8% for anime_6B and 40.2% for x4plus, against Lanczos at 51.3%. Diacritic words hit drop from 9 to 1-2 of 84. 5 of 6 HR pages fall below raw, and IT F1 falls from 89.4% to 63-69%. Blending helps a little but does not pass: at alpha 0.3 HR is 44.4%, 4 pages fall below raw, and IT F1 is 77.9%. The output is crisp, and the OCR reads it with *higher* confidence than Lanczos while reading fewer of the right words. That is the GAN inventing letterforms: N becomes `11` or `H`, U becomes `L`, Ć becomes C. It also prints pseudo-text in the artwork (24 extra OCR lines on HR_012). The DirectML side works: 1 fused node, DML vs CPU 2.6e-5. But RRDB needs a tile margin of 64 (anime_6B) or 96 (x4plus) for seamless tiles, not the 16 that SPAN needed.

## Research
- **Source and license.**
  - Code: github.com/xinntao/Real-ESRGAN, BSD-3-Clause (`LICENSE`, "Copyright (c) 2021, Xintao Wang", shallow clone at `a4abfb2979a7bbff3f69f58f58ae324608821e27`, 2026-12-11).
  - Weights: from the repo's GitHub releases, under the same repo license. No separate weight license is stated.
  - Architecture: `RRDBNet` from github.com/XPixelGroup/BasicSR (Apache-2.0, `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a`), loaded verbatim with the registry and `arch_util` stubbed.
- **No official ONNX.** I converted it myself in the throwaway venv (`C:\dev\tmp\comics\_venv`: torch 2.15.0+cpu, onnx 1.23.2, onnxruntime 1.32.0; opset 17, legacy TorchScript exporter). `load_state_dict(strict=True)` passes for both models.

| File | URL / origin | Size | SHA-256 |
|---|---|---|---|
| `RealESRGAN_x4plus_anime_6B.pth` | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth | 17,938,799 B | `f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da` |
| `RealESRGAN_x4plus.pth` | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth | 67,040,989 B | `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1` |
| `esr6b_t256.onnx` (1x3x256x256 to 1024x1024) | export_esrgan.py | 17.9 MB | `dfe9396648e3b719ad15951c42d029988007cea9850a0905dd7c0de809f4a797` |
| `esr23_t256.onnx` | export_esrgan.py | 67.1 MB | `debf3d03db6598bd97d8813be02e71491d281b2432244f50261ead0a7ac7d1f3` |
| `esr6b_t256_dyn.onnx` (dynamic H/W, seam reference only) | export_esrgan.py | | `10266d952061069fa3646b98ce74ff022246c6d3f9a0257cac7a27029228b43e` |
| `esr23_t256_dyn.onnx` | export_esrgan.py | | `f91edc0782e75a3cb7ed95b8ebf9f771869054b55185c781b0654c98f149da49` |

- **Export parity** was checked on a natural image (a 256x256 crop of HR_010), not on noise, per 003b. Torch vs ORT CPU max|diff| is 1.7e-5 (6B) and 1.1e-5 (x4plus). RRDBNet has no inplace trap like SPAN's SiLU: its `LeakyReLU(inplace=True)` only rewrites tensors that nothing else reads.
- **Pipeline (`SrEsrgan`).**
  - Reflect-pad the page by the margin, then run fixed 256x256 tiles, keeping only each tile's interior.
  - Run x4 RRDBNet on DML.
  - Apply the range guard to the raw output, then clamp to 0..1.
  - Resize in OpenCV to the exact `DstW x DstH`. The remaining factor is about 1.5-1.75x, done with Lanczos4 or linear.
  - Optionally blend `alpha*SR + (1-alpha)*Lanczos4(source)` at the target.
- **Output range guard.**
  - Rule: if more than 0.1% of raw outputs fall outside [-0.5, 1.5], the page falls back to plain Lanczos4. Each fallback is logged in `guard.json`.
  - Calibration: the first band was [-0.1, 1.1] at 0.5%. That band tripped on SY_cap05 (0.78% outside). Its range was only [-0.47, 1.42], which is normal GAN edge overshoot, so I widened the band.
  - Measured ranges: every page stays within [-0.47, 1.46]. Out-of-band share at [-0.1, 1.1] is 0.003-0.04% on HR pages and 0.78% on the smallest strip. SPAN blew up to -13..+24 (003b).
  - Result: no page trips the final guard. Real-ESRGAN is numerically stable on these inputs. Its failure is plausible-looking wrong letters, which a range guard cannot see.

## How to Run
```bash
D=C:/dev/tmp/comics/spikes/003c-sr-realesrgan; P=C:/dev/tmp/comics/_venv/Scripts/python; I=C:/dev/tmp/comics/spikes/003a-sr-classical/inputs
# 1. weights + arch source (URLs above)
curl -L -o $D/dl/RealESRGAN_x4plus_anime_6B.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth
curl -L -o $D/dl/RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
git clone --depth 1 https://github.com/XPixelGroup/BasicSR $D/dl/basicsr_repo
# 2. export (venv: torch cpu, onnx, onnxruntime, pillow); prints torch-vs-ORT parity on a natural crop; also writes *_dyn.onnx
$P -I export_esrgan.py $D/dl/basicsr_repo $D/dl/RealESRGAN_x4plus_anime_6B.pth 6 256 $D/mdl/esr6b_t256.onnx $I/HR_010.png
$P -I export_esrgan.py $D/dl/basicsr_repo $D/dl/RealESRGAN_x4plus.pth 23 256 $D/mdl/esr23_t256.onnx $I/HR_010.png
# 3. build + checks (EP attribution, seam margins vs whole-image CPU reference, DML vs CPU)
cd .planning/spikes/003c-sr-realesrgan && dotnet build -c Release
E=$D/build/bin/SrEsrgan/Release/net11.0/win-x64/SrEsrgan.exe
$E --models $D/mdl --check $I/HR_049.png
# 4. candidates (margin per model, from the seam check)
$E --inputs $I --out $D/cand --models $D/mdl --margin 64 esr6b+lanczos esr6b+linear esr6b+lanczos@0.5 esr6b+lanczos@0.3
$E --inputs $I --out $D/cand --models $D/mdl --margin 96 esr23+lanczos esr23+lanczos@0.5
# 5. score (003a outputs come from the OCR cache)
J=C:/dev/tmp/comics/spikes/shared/build/bin/SrJudge/Release/net11.0/win-x64/SrJudge.exe; A=C:/dev/tmp/comics/spikes/003a-sr-classical; C=$D/cand
$J score --inputs $I --out $D --model v6m lanczos=$A/cand/lanczos linear=$A/cand/linear nlm5+cubic=$A/cand/nlm5+cubic \
  esr6b+lanczos=$C/esr6b+lanczos esr6b+linear=$C/esr6b+linear "esr6b+lanczos@0.5=$C/esr6b+lanczos@0.5" "esr6b+lanczos@0.3=$C/esr6b+lanczos@0.3" \
  esr23+lanczos=$C/esr23+lanczos "esr23+lanczos@0.5=$C/esr23+lanczos@0.5"
```
- Logs are under `C:\dev\tmp\comics\spikes\003c-sr-realesrgan\`:
  - `check.log`
  - `run_guard_tight.log` (first guard band)
  - `run.log`
  - `run23.log`
  - `score.log`
- Viewer: `C:\dev\tmp\comics\spikes\003c-sr-realesrgan\viewer.html`. Crop strip: `crop_HR_012_naravno.png` in the same directory. From top to bottom it shows Lanczos, esr6b, esr6b@0.3 and esr23.
- `--cpu` runs the same methods on the CPU EP. `--guard <frac>` changes the guard threshold.

## What to Expect
- `--check` prints:
  - `esr6b nodes by EP: DmlExecutionProvider[DmlFusedNode_0_0] x4`, and the same for esr23, with no CPU nodes
  - one seam line per margin against the whole-image reference
  - the raw range and DML-vs-CPU parity
- The candidate run prints one line per method and page, with the median of 3 timed runs after a warm-up (SR + resize + blend), the raw output range, and `GUARD->lanczos` when the guard trips.
- `score` prints per-page lines and a `SUMMARY` per method. The viewer uses the shared SrJudge layout.

## Investigation Trail
1. **The export was clean on the first try.** Loading BasicSR's own `rrdbnet_arch.py` with 3 stubbed helpers avoids installing basicsr, which breaks on new torchvision. Strict load passes, and parity is at 1e-5.
2. **Seam check: margin 16 is far too small.** The first check compared margin 16 with margin 32 and gave max|diff| 0.73. I then added a whole-image reference: the dynamic-shape twin, run on CPU over the full reflect-padded page.

   | margin (src px) | esr6b max\|diff\| | esr6b px >1/255 | esr23 max\|diff\| | esr23 px >1/255 |
   |---|---|---|---|---|
   | 10 (Real-ESRGAN `tile_pad` default) | 0.63 | 13.2% | 0.70 | 28.0% |
   | 16 | 0.73 | 8.3% | 0.58 | 21.8% |
   | 32 | 0.14 | 1.4% | 0.19 | 7.8% |
   | 48 | 0.030 | 0.03% | 0.18 | 4.9% |
   | **64** | **9.4e-4** | 0% | 0.068 | 0.88% |
   | **96** | 1.7e-4 | 0% | **6.6e-3** | 0% |

   RRDB's effective receptive field (6 or 23 blocks x 15 dense convs) is far wider than SPAN's. Upstream `inference_realesrgan.py --tile N` with the default `tile_pad 10` therefore leaves visible tile seams. Without `--tile` it runs the whole image and has no seams. At a fixed 256 tile, esr6b needs margin 64 (step 128, about 4x the compute) and x4plus needs margin 96 (step 64, about 16x).
3. **Range guard calibrated.** See Research. It is kept as a cheap safety net, but it never trips at the final band.
4. **Score:** every variant fails on HR and IT (Results).
5. **What the failure looks like.** On HR_012, Lanczos reads `NARAVNO, KAD NISAM P`. esr6b reads `HARAUNO, ICAD JISAM PA` at conf 0.84. The crop shows clean, sharp strokes that are the wrong letters:
   - the N diagonal breaks into `11`
   - A becomes Λ
   - x4plus turns `VN` into `/\/\`

   The OCR also finds 66 lines where Lanczos finds 42. The extra lines are pseudo-text in hatching and artwork: `02.1651`, `自4a`, `TO器`, `POI0005`. Diacritics are smoothed away: `VEĆ` becomes `VEC`.
6. **Reduced strength.** Blends at alpha 0.5 and 0.3 recover part of the loss, and SY even improves slightly. HR stays 7 points below Lanczos and IT stays 11 points below. The invented strokes are high-contrast, so even 30% of them still steer the OCR. Lower alphas would converge on Lanczos and add nothing, so I did not go below 0.3.

## Results

### Summary (PP-OCRv6 medium; HR = 6 GT pages / 540 words, SY = 8 strips / 280 words, IT = 3 pages)
| Method | HR recall | HR pages below raw | HR diacritic words | SY recall | SY diacritic | SY false diacritic | IT word F1 | SR+resize ms / HR page | Guard trips |
|---|---|---|---|---|---|---|---|---|---|
| raw | 53.0% | - | 12/84 | 88.6% | 74/96 | 20 | 79.2% | 0 | - |
| lanczos (003a) | 51.3% | 3 | 9/84 | 88.2% | 76/96 | 18 | **89.4%** | 57 | - |
| linear (003a) | **56.1%** | 2 | 15/84 | 89.3% | 75/96 | 17 | 85.3% | 7 | - |
| nlm5+cubic (003a) | 51.9% | 3 | 11/84 | 90.7% | 77/96 | 19 | 88.0% | 1073 | - |
| esr6b+lanczos | 39.8% | 5 | 2/84 | 90.7% | 77/96 | 18 | 67.6% | 2021 | 0 |
| esr6b+linear | 39.8% | 5 | 2/84 | 90.4% | 76/96 | 21 | 68.7% | 2022 | 0 |
| esr6b+lanczos@0.5 | 42.4% | 4 | 3/84 | **92.5%** | 78/96 | 17 | 73.9% | 2087 | 0 |
| esr6b+lanczos@0.3 | 44.4% | 4 | 4/84 | 91.8% | 78/96 | 17 | 77.9% | 2082 | 0 |
| esr23+lanczos (x4plus) | 40.2% | 5 | 1/84 | 88.6% | 72/96 | 22 | 62.8% | 18178 | 0 |
| esr23+lanczos@0.5 | 44.4% | 4 | 3/84 | 90.0% | 75/96 | 17 | 68.9% | 18272 | 0 |

No variant collapsed, and every output had the target size. Gates against 003a:
- HR recall fails for every variant: 7-11.5 points below Lanczos.
- IT F1 fails by 11-27 points.
- The regression rule fails: 4-5 pages fall below raw, against an allowed 2.
- Only SY false diacritics passes (17-22), and SY recall is slightly up. The synthetic strips are clean rendered text, where Real-ESRGAN's line-art prior fits. The failure appears on real low-res lettering, which is the product's actual input.

### Per-page HR recall (%)
| Page | Words | raw | lanczos | esr6b+lanczos | esr6b@0.5 | esr6b@0.3 | esr23+lanczos | esr23@0.5 |
|---|---|---|---|---|---|---|---|---|
| 002 single | 10 | 70.0 | 70.0 | 50.0 | 70.0 | 70.0 | 60.0 | **80.0** |
| 003 single (title lettering) | 11 | 63.6 | 81.8 | **90.9** | 81.8 | **90.9** | 72.7 | **90.9** |
| 010 spread | 227 | 59.0 | 57.7 | 45.8 | 53.7 | 54.6 | 48.5 | 49.3 |
| 012 spread | 100 | 47.0 | 47.0 | 33.0 | 31.0 | 38.0 | 32.0 | 40.0 |
| 025 spread | 127 | 59.1 | 54.3 | 42.5 | 38.6 | 39.4 | 39.4 | 44.9 |
| 049 spread (degraded, SFX) | 65 | 24.6 | 21.5 | 13.8 | 16.9 | 16.9 | 16.9 | 20.0 |

The pattern matches SPAN (003b). The only gains are on large title lettering (HR_002/003, where 1 word is 9-10 points). The dense small dialogue on spreads, which is the bulk of the text, loses 10-15 points. Mean OCR confidence on HR_010 *rises*: 0.877 for esr6b against 0.825 for Lanczos. Confidently wrong reads are the signature of invented glyphs. A confidence-based QA gate would wave them through, which confirms 002's finding that the judge must use GT recall.

On the tiny 350x500 cover HR_001 (no GT), every variant finds 7-8 lines against 6 for raw, at confidence 0.95-0.98. There is no collapse there.

### IT (degraded Italian, word F1 vs full-res OCR)
| Page | raw | lanczos | esr6b+lanczos | esr6b@0.3 | esr23+lanczos |
|---|---|---|---|---|---|
| IT_10 | 83.5 | 88.5 | 62.1 | 81.6 | 61.5 |
| IT_15 | 87.6 | 93.6 | 81.5 | 85.6 | 72.6 |
| IT_25 | 66.7 | 86.1 | 59.2 | 66.7 | 54.3 |

Unlike SPAN, Real-ESRGAN loses even on the cleanest synthetic downscale (IT_15). Full-strength esr6b and x4plus score *below raw* on IT_10 and IT_15.

### Timing (RTX 4080 Laptop, DML, ORT 1.24.4, tile 256, median of 3; SR + OpenCV resize [+ blend])
- esr6b, margin 64: 0.97-1.52 s on singles (350-388 px wide), 2.60-2.66 s on spreads (about 790x550), 0.16-2.1 s on SY strips. The blend adds about 0.1 s.
- esr23 (x4plus), margin 96: 9.5-13.9 s on singles and 23.2-23.3 s on spreads. That is about 9x esr6b: 4x deeper, and 4x more tiles because of the larger margin.
- Session creation: 1.5-1.6 s (esr6b) and 1.5-2.4 s (esr23), including DML init.
- Against one v6m OCR pass (11-19 s): esr6b costs about 0.2x, x4plus about 1.5x.
- ONNX size: 17.9 MB (6B) and 67.1 MB (x4plus). Output PNGs are target-sized, as in 003a; `cand/` is 803 MB for 6 methods.

### Surprises
- **The GAN does not blow up, it lies fluently.** Raw outputs stay within [-0.47, 1.46] and the range guard never trips. The pages look clean and sharp, and the OCR is *more* confident. Yet recall drops 11 points, because the letters it draws are the wrong ones. Only a GT-recall or per-page OCR-agreement gate catches this. Neither a range guard nor OCR confidence does.
- **The real-world degradation training did not help.** Real-ESRGAN scores 39.8-40.2% on HR, the same as SPAN x2 (39.8%) and above SPAN x4 (29.8%), but far below Lanczos. Across 003b and 003c, every learned SR model tried so far turns low-res lettering into confident misreads.
- **Upstream's default `tile_pad 10` is unsafe for RRDB.** It changes 13-28% of output pixels by more than 1/255 against an untiled run. Any product tiler for RRDB-class models needs a margin of 64-96 source px, or a seam check per model.
- **The diacritic gate is useless for GANs too.** SY false diacritics (17-22) sit on the noise floor, while real-page diacritic hits fall to 1-4 of 84. GANs smooth accents away instead of adding them.

### Verdict: INVALIDATED
Real-ESRGAN anime_6B and x4plus (official weights, self-exported ONNX, seam-free tiling on DML) fail the 003a gates on real Croatian scans, at full strength and blended down to alpha 0.3:
- HR recall: 39.8-44.4% against Lanczos at 51.3%
- HR pages below raw: 4-5 of 6
- IT F1: 62.8-77.9% against Lanczos at 89.4%

**Keep Lanczos (or linear) as the product SR default.** Combined with 003b: no off-the-shelf learned SR model tried so far is fit for lettering. Any future SR model must pass the per-page GT/OCR-recall gate (QA-05) with a Lanczos fallback. A range guard is still worth keeping as a cheap safety net (it catches SPAN-style explosions), but it is not a fidelity check. Remaining ideas, untested: apply SR only to the art with lettering masked to Lanczos, or use a text-aware SR model. Both belong in a later phase, not in v1.
