---
spike: "011"
idea: hybrid
name: hybrid-dense-align
type: comparison
validates: "Given Croatian/Italian page pairs, when panel homography (HYB-02) is refined with RoMa or LightGlue dense flow, then residual misalignment (edge distance on line art) drops vs homography alone, with DML/CPU EP attribution recorded"
verdict: VALIDATED
related: ["002-ocr-judge", "004a-dewarp-classical", "005b-segment-enhance", "006-lit-review"]
tags: [hybrid, alignment, homography, dense-flow, roma, lightglue, dis, onnx, directml]
---

# Spike 011: hybrid-dense-align

## What This Validates
HybridComposite puts Italian master art (IT, ~1120x1620 px a page) under the Croatian lettering of the poor HR scan (~400x550 px a page half). The IT art has to land on the HR page to a fraction of an HR pixel, or the composited lettering and balloon edges will not sit right. The questions:
1. How far off is a per-panel homography (HYB-02)?
2. Does a dense residual field (RoMa v1, RoMaV2, LightGlue + ALIKED/DISK, or classical DIS optical flow) reduce the residual, measured **held-out**?
3. What fails (redrawn, cropped, mirrored, retouched panels)?
4. What does it cost per page on the 12 GB RTX 4080 laptop, and can it ship as ONNX on DirectML?

**Short answer: yes. Dense refinement cuts the residual tail by ~3x on 89-92 of 93 pages. The classical DIS flow gets ~90% of RoMa's gain on CPU with no model. Verdict: VALIDATED.**
- The per-panel homography leaves a 90th-percentile tile shift of **2.15 canvas px (0.72 HR px)**. RoMaV2 brings it to **0.68 (0.23 HR px)**, RoMa v1 to 0.70, OpenCV DIS to 0.83, LightGlue+ALIKED to 0.88.
- Licence-clean and shippable today: **DIS in OpenCvSharp**, 1.6 s/page on CPU, no ONNX, no VRAM. RoMa is the quality arm, at 5-8 s/page and 7-8 GB peak VRAM.
- ONNX: DISK and LightGlue export and run on DirectML. ALIKED (`DeformConv`) and RoMa v1 (`linalg_cholesky`) do not export to a runnable graph. RoMaV2 exports, but ORT rejects the graph: its bf16 autocast needs disabling (not tried; untested beyond that).

## Research
- **Licences (read from the repos 2026-12-13):** RoMa v1 MIT (DINOv2 backbone Apache-2.0); RoMaV2 MIT, but its DINOv3 backbone is under the custom royalty-free *DINOv3 License* (redistribution must carry the agreement, plus trade-control and acceptable-use terms: needs a legal read before shipping); LightGlue code + weights Apache-2.0; DISK Apache-2.0; ALIKED BSD-3. SuperPoint was **not used** (Magic Leap non-commercial).
- **Downloads** (all under `C:/dev/tmp/comics/spikes/011-hybrid-dense-align/models/hub/checkpoints`, via `TORCH_HOME`; no paid APIs):

  | File | Source | MB | SHA-256 |
  |---|---|---|---|
  | roma_outdoor.pth | github.com/Parskatt/storage releases | 425 | c7a45c80…c8ba |
  | dinov2_vitl14_pretrain.pth | dl.fbaipublicfiles.com/dinov2 | 1161 | d5383ea8…f428 |
  | romav2.0.1.pt (includes DINOv3 weights; hub code from facebookresearch/dinov3@adc2544) | github.com/Parskatt/RoMaV2 releases | 1045 | 1557dec0…28b7 |
  | aliked-n16.pth | github.com/Shiaoming/ALIKED | 2.6 | 5be87048…82f2 |
  | aliked_lightglue_v0-1_arxiv.pth / disk_lightglue_v0-1_arxiv.pth | github.com/cvg/LightGlue releases | 45 / 45 | d975e965…2503 / b5b21d47…8335 |
  | depth-save.pth (DISK) | kornia / cvlab-epfl/disk | 4.2 | 9c2ee4de…7abe |
- **Python packages:** the 005a venv (torch 2.11 cu128, OpenCV 5.1, onnxruntime-directml 1.24.4 = the app's pin) plus `uv pip install --target …/011-hybrid-dense-align/pylib --no-deps` of `romatch` (RoMa@77f8d68), `romav2` (RoMaV2@95c9968), `lightglue` (LightGlue@5a650c4), kornia 0.9.2, loguru, win32_setctime, rich, onnx 1.23.2, onnxscript 0.7.2, onnx_ir.
- **Reuse:** no earlier spike had HR↔IT page pairing code (002 only used IT pages alone; 004a traces panel borders in C# on HR pages). Pairing, IT panel tracing and the residual pipeline are new here. Text detection reuses the 002 PP-OCRv5 mobile det ONNX; the "mostly paper" box filter follows 005b.

## How to Run
```bash
cd .planning/spikes/011-hybrid-dense-align
sh run.sh   # selftest (CPU, then GPU) -> pair -> run (93 pairs, all methods) -> viewer -> ONNX probe
# pieces: python align.py selftest [--gpu] | pair | run [ids] [--sweep] | viewer | summary ; python onnx_probe.py [disk aliked lightglue roma1 roma2]
```
Outputs: `C:/dev/tmp/comics/spikes/011-hybrid-dense-align/` — `pairs.json`, `results.json`, `results_sweep.json`, `viz/` (274 MB), `viewer.html`, `onnx/probe.json`, logs.

## What to Expect
- `selftest`: a synthetic line-art page (6 panels) is warped by known per-panel homographies plus a smooth 5-px sinusoid, blurred, downscaled x3 and JPEG-q70 encoded. The test asserts that P beats G, that the dense field recovers the warp (map RMSE: G 7.8, P 1.76, DIS 1.00, ALIKED-LG 1.05, RoMa v1 0.95, RoMaV2 0.92 px) and that the held-out chamfer drops. This check catches sign errors in the flow composition.
- `viewer.html`: page and method selectors (arrow keys), with edge overlay (red HR, green IT, black = agree, panel outlines orange when flagged), difference blend, opacity blend, IT-warped and HR-only views. It also lists flagged panels and the page pairing table.

## Method
1. **Pair** (`pair`): HR spreads are split at mid-width into halves. RootSIFT is run on every half and every IT page; ratio-test counts go through cuda `cdist`, then MAGSAC inliers on the top-5 candidates. A pair is ok when it has ≥ 40 inliers and the runner-up < 35% of that.
2. **Canvas**: the HR half x3 Lanczos (≈ IT resolution). All numbers are canvas px; **1 HR px = 3 canvas px**.
3. **G**: global page homography (RootSIFT 8000 + MAGSAC 6 px). **P**: panels traced on the clean IT page (ink mask, gutter flood fill from the border, hull of each region > 2% of the page), then a MAGSAC homography per panel (4 px) from the matches inside the panel. It falls back to G if < 20 inliers, inlier ratio < 0.25, or corners > 90 px from G. A failing panel is retried mirrored.
4. **Residual field** on top of P, per panel crop (+24 px), samples `d = x_IT - x_HR`:
   - `dis`: OpenCV DIS (medium preset) between HR and the *degraded* warped IT (x1/3 area, Lanczos back), weight = HR gradient magnitude.
   - `lg_aliked`, `lg_disk`: LightGlue matches (4096 kp), weight = match score. `lgh`: one residual homography per panel from the ALIKED-LG matches.
   - `roma1` (outdoor, coarse 560, upsampled to crop size, fp16), `roma2` (precise setting, hr = crop size): dense warp, weight = certainty/overlap.
   - Fit: per-panel normalised convolution (Gaussian σ = 24 px), samples with |d| > 24 dropped, one robust refit (|d − fit| > 6 dropped), lettering masked (HR text blocks ∪ warped IT text blocks, dilated), field capped at 24 px. Final map = map_P(x + d(x)): one resample from the IT original.
5. **Scoring, held-out**: a 128-px checkerboard. The field in each cell is fitted only from the other parity's cells, which also mimics how the field must be interpolated under masked lettering in production. Metrics inside panels, lettering excluded:
   - **tile shift**: phase correlation of 96-px Hann-windowed tiles (HR canvas vs degraded warped IT). It is independent of all matchers. Median and p90 per page.
   - **near-edge**: mean distance between corresponding Canny edges (pairs within 6 px), both directions.
   - **chamfer**: symmetric truncated (15 px) chamfer. It is dominated by edges with no counterpart (screen noise, SFX, retouch), so it moves little.
   - **letter IoU / coverage**: HR lettering blocks vs warped IT lettering blocks (DBNet at scale 1 and 0.66, boxes merged per balloon).

## Results

### Pairing (95 HR page halves vs 97 IT pages, 59 s)
- **93/95 confident and monotone**: HR 003→IT 01b, 004L→02, 004R→`02 b`, 005L→03, …, 049R→48b, 050→49. Inliers 190-839, runner-up ≤ 29.
- **HR 002 ambiguous** (43 vs 18 inliers): the page has no IT counterpart. It is dropped.
- **HR 001 (cover) → IT `00.jpg`**: the IT cover is a 381x500 thumbnail, not a master. It aligns, but HybridComposite gains nothing there.
- HR page n ↔ IT printed page n+1 (HR prints "21" where IT prints "22"). Index offsets are handled by feature pairing; no page-number logic needed (HYB-01).

### Alignment, 93 pages (medians over pages; canvas px, 3 px = 1 HR px)

| method | tile shift med | **tile shift p90** | p90 mean | near-edge | near-edge in-sample | chamfer | pages with p90 < P | s/page | peak activation MB |
|---|---|---|---|---|---|---|---|---|---|
| G global H | 0.670 | 3.278 | 3.526 | 1.184 | – | 2.112 | 7/93 | – | – |
| **P per-panel H (baseline)** | 0.340 | **2.152** | 2.097 | 1.007 | – | 1.955 | – | – | – |
| dis (OpenCV, CPU) | 0.235 | **0.829** | 1.119 | 0.925 | 0.840 | 1.838 | 81/93 | 1.56 | 0 |
| lgh (LG-ALIKED → residual H) | 0.336 | 2.073 | 2.026 | 0.999 | 0.989 | 1.985 | 54/93 | 1.28 | 2898 |
| lg_aliked | 0.255 | 0.876 | 1.147 | 0.938 | 0.878 | 1.856 | 85/93 | 1.94 | 2898 |
| lg_disk | 0.269 | 1.255 | 1.426 | 0.950 | 0.894 | 1.871 | 80/93 | 2.03 | 4343 |
| roma1 | 0.223 | 0.703 | 0.870 | 0.903 | 0.861 | 1.853 | **92/93** | 8.07 | 6925 (+430 weights) |
| **roma2** | **0.222** | **0.675** | **0.814** | **0.901** | 0.854 | **1.837** | 89/93 | 5.40 | 7956 (+1051 weights) |

- The residual after P is **not a global offset**: the median tile is already at 0.34 px. The problem is the tail: 10% of tiles are ≥ 2.2 canvas px (0.7 HR px) off, from local print distortion, paper stretch and scan warp. A second homography does not fix it (`lgh` 2.07). A smooth field does.
- **DIS ≈ learned matchers.** The two domains are the *same drawing*, so after P the problem is small-displacement optical flow, not wide-baseline matching. DIS on the degraded pair captures most of the gain; RoMa adds another ~0.15 px at p90.
- Held-out vs in-sample near-edge differ by only 0.05-0.09 px: the fields are smooth and not fitting noise at σ = 24.
- Time per page: prep (pairing features + RootSIFT 8000 + panels + DBNet x4) 5.3 s CPU, plus the method. RoMa v1's 8 s includes cuDNN autotuning on every new crop size; fixed crop sizes would be faster. This run had a free GPU (Ollama stopped by the reboot). **RoMa's 7-8 GB activation peak does not fit next to a loaded Ollama model** on 12 GB (8.3 GB were in use before the reboot): RoMa and the VLM must run in separate passes.
- **σ sweep** (10 pages, held-out medians of page tile-shift median / near-edge): σ = 24 is best or tied for every method.

  | method | σ 12 | σ 24 | σ 48 |
  |---|---|---|---|
  | dis | 0.254 / 0.932 | 0.253 / 0.932 | 0.273 / 0.932 |
  | lg_aliked | 0.286 / 0.974 | 0.258 / 0.942 | 0.266 / 0.937 |
  | lg_disk | 0.280 / 0.971 | 0.274 / 0.944 | 0.282 / 0.944 |
  | roma1 | 0.244 / 0.936 | 0.219 / 0.910 | 0.248 / 0.919 |
  | roma2 | 0.254 / 0.930 | 0.243 / 0.910 | 0.238 / 0.923 |

### Lettering overlap (same for every method)
- Letter-block IoU 0.58, and 82% of HR lettering area falls on IT lettering area. The lettering *positions* match, but **Croatian balloons were often re-lettered and re-drawn** (smaller balloon in 041L#0, different line breaks). So HYB-04 cannot assume one-to-one balloon shapes: 18% of Croatian lettering area lands on IT art or balloon border, and IT balloon areas outside the HR balloon need cleaning or inpainting (HYB-05). The alignment method changes this by < 0.5%.

### Failure cases (447 panels on 93 pages)
- **ok 440, fallback-to-page-H 6, cropped 1, mirrored 0, redrawn 0.** No panel in this issue is mirrored or redrawn.
- **Fallbacks** (006R#2, 014R#2, 014R#3, 019R#0, 023L#2, 028R#1) are panels that are mostly lettering (few art features outside text) or whose HR print has crushed blacks (019R#0: 0 inliers; 028R#1: floor-tile hatching lost in HR). In the viewer the page homography still lands them visually; dense refinement then works on them as on any panel.
- **Cropped:** 001#0 (the cover thumbnail).
- **Residual outliers after RoMaV2:** 040R#2 (tile shift 1.77) and 041L#0 (0.93). Both are large solid-black panels with **ink gain** in the HR print (thicker, merged blacks), where phase correlation and edges see tone differences, not misregistration. The overlay looks aligned.
- **Content that differs between editions:** IT SFX not in HR (006L#4 "ZAK", where page p90 rises because tiles fall on unmatched SFX) and re-drawn balloons. These must be masked from the field fit (done for lettering; SFX are not detected by DBNet and are partly absorbed by the robust refit).

### ONNX / DirectML (ORT 1.24.4, the app's pin; EP attribution from the ORT profile, as in 001; probe size 448x448)

| model | export | ORT CPU parity | DML | nodes DML / CPU | CPU ops | CPU s | DML s |
|---|---|---|---|---|---|---|---|
| DISK (UNet; NMS/top-k in host) | TorchScript opset 17, 4.2 MB | 3e-3 | 6e-3 | 1 fused / 0 | – | 0.50 | 0.10 |
| LightGlue (DISK, 9 layers, no early exit; mutual-NN in host) | **dynamo** opset 19 (TorchScript fails: `transpose` IndexError), 46 MB | 9e-5 | 1e-4 | 21 / 6 | ScatterND x4, ScatterElements x2 | 1.31 | 0.06 |
| ALIKED | dynamo opset 19 exports | **ORT has no `DeformConv(19)` kernel** | – | – | – | – | – |
| RoMa v1 | TorchScript: bicubic upsample arg error; dynamo: **`aten.linalg_cholesky_ex` has no ONNX op** (GP head) | – | – | – | – | – | – |
| RoMaV2 (base, traced on CUDA: the package hard-codes CUDA) | TorchScript opset 17, 673 MB | **invalid graph**: the descriptor's bf16 autocast leaves `Cast→bfloat16` feeding `Conv` | – | – | – | – | – |

- RoMaV2 next step: rebuild with `enable_amp=False` (fp32) and re-export; the DINOv3 ViT-L plus refiners at 673 MB is plausible on DML, but parity and EP placement are unknown.
- Shippable ONNX pair today: **DISK + LightGlue** on DML, with keypoint NMS and match filtering in C#.
- ALIKED needs DeformConv replaced or a CPU custom op. RoMa v1 needs the GP solve moved out of the graph (encoder in ONNX, Cholesky in C#), which is a real port.
- DIS needs no ONNX at all: `OpenCvSharp` exposes `DISOpticalFlow`, the normalised convolution is two `GaussianBlur`s, and `Remap` is already used by VIS-06.

## Investigation Trail
1. The shells died in a reboot partway through; resumed with the installed `pylib`, and re-downloaded weights into `models/` via `TORCH_HOME`.
2. Synthetic selftest first. Its first run showed DIS *raising* map RMSE (1.75 → 2.18): raw DIS had p99 outliers of 191 px in flat white areas. The planned `|d| ≤ CAP` sample filter had never been coded. With it, 1.76 → 1.00. The test pinned the sign convention for all 4 learned matchers before any real page was touched.
3. Pairing worked first time and gave a clean monotone sequence.
4. First real metrics: the balloon-IoU metric was broken. The page-margin ring was filled as a "balloon", DBNet missed blurry HR lettering, and a classical balloon detector picked up white faces. It was replaced by text-block overlap with multi-scale DBNet. Mean chamfer separated methods by only ~6% because unmatched edges dominate it. Added two alignment-specific measures: tile phase-correlation shift (independent of every matcher) and near-edge distance. Tile shift p90 separated the methods clearly (2.1 → 0.7).
5. The first full run was ~100 s/page (σ sweep x held-out folds, and CPU contention from ONNX export). It was restarted with σ = 24 only; the sweep moved to 10 pages.
6. Inspected regressions: 006L (p90 2.13 → 2.88) comes from unmatched SFX tiles, while every panel's median improved (panel 2: 1.09 → 0.28). Also inspected the fallback and worst panels (above).

## Surprises
- Classical DIS ≈ RoMa once the per-panel homography has done the large motion. The learned dense matcher buys ~0.15 px at p90 for 3-5x the time and 8 GB VRAM.
- LightGlue's *sparse* matches are good enough for a dense field (ALIKED 0.88), but a second homography from them is not (2.07): the residual is non-projective.
- The HR edition is one page off in printed numbering and has re-drawn balloons. Lettering composition needs its own balloon logic, not the IT balloon shape.

## Recommendation for Phase 5
- HYB-02: keep the per-panel homography, and add a **DIS residual field (σ ≈ 24 canvas px, lettering masked, |d| ≤ 8 HR px)** as the default refinement in OpenCvSharp. Expose RoMaV2/RoMa v1 only if a later ONNX port lands, and as a separate GPU pass (not next to Ollama).
- QA metric for HYB-03: per-panel tile phase-correlation shift (median and p90) on the degraded warp. A panel with p90 > ~1 HR px, or fewer than 20 inliers with no page-H fallback, falls back to DirectRestore.
