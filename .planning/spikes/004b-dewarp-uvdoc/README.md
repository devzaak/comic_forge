---
spike: "004b"
idea: fidelity-sr-dewarp
name: dewarp-uvdoc
type: comparison
validates: "Given UVDoc exported to ONNX and run on ORT DirectML, with the grid upsample and one LANCZOS4 remap in OpenCV, when applied to the real (flat) Croatian HR pages and to synthetic curled versions of them, then borders and page geometry are straighter than the 004a baseline, OCR does not regress, no pixels are invented, and time per page is known"
verdict: PARTIAL
related: ["001-stack-smoke", "002-ocr-judge", "004a-dewarp-classical"]
tags: [dewarp, uvdoc, onnx, directml, geometry]
---

# Spike 004b: dewarp-uvdoc

## What This Validates
004a showed this issue is flat (rotation only) and set the baseline. This spike asks:
1. Can UVDoc run in the net11 stack? That means ONNX export, DirectML with every node on the GPU, and the resample done outside the graph.
2. Does it make the real flat pages worse? 004a's baseline is the gate.
3. On curled pages, does it beat 004a? The test pages are synthetic: a known cylinder warp of the same HR pages.
4. Does OCR change, and what does it cost per page?

**Short answer:**
- **The stack works.** The whole graph fuses into one DirectML node, with nothing on CPU. It takes 12.9 ms steady per page (CPU: 124 ms). DML vs CPU grid max diff is 6e-7.
- **It is clearly worse on the real flat pages.** It fails every 004a gate:
  - border skew is 0.62° (deskew 0.21°)
  - bow rms is 0.39 px (deskew 0.18 px)
  - 47/49 pages are flagged WORSE
  - it adds 2.2 px rms of non-affine distortion. On the near-blank covers (001, 002) this is 7.4 px, an invented keystone.
- **It only wins on strong curl.** Dense GT distortion goes 3.56 → **2.73 px** (004a dewarp: 3.47 px), better on 46/50 pages. On mild gutter curl it ties the input (1.50 → 1.53). On page bow it is worse (0.83 → 1.55; 004a: 1.00).
- **OCR is neutral to slightly worse:**
  - flat HR recall is 50.4% (deskew 52.0%) with 4 pages below raw
  - the synthetic strips drop 88.6 → 80.4%
  - on the curled set it is within noise of 004a (48.3% vs deskew 49.4%)
- **No pixel invention.** The output is a pure remap of raw pixels. But UVDoc's page crop stretches content, and it cuts content: 34% of the colour cover's ink.

## Research
- **Source:** github.com/tanguymagne/UVDoc, commit `4c9b82b5` (2024-05-27).
  - **Code: MIT** (© 2023 Tanguy Magne).
  - **Weights: `model/best_model.pkl`, in the same MIT repo**, with no separate licence. 32,158,393 B, SHA-256 `7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23`. Loaded with `torch.load(weights_only=True)`.
  - The project page (igl.ethz.ch/projects/uvdoc) states no terms for the dataset or weights.
  - Training data includes Doc3D. Its repo shows an MIT label, but it is unclear whether that covers the dataset. The README has no research-only wording.
  - Treat the weights as MIT, with a note to recheck Doc3D before shipping.
- **Export (`export.py`, throwaway venv, torch 2.15.0+cpu, opset 17):** only the 2D grid head.
  - Input `1x3x712x488` RGB in [0,1]. Output `1x2x45x31`: sampling positions in [-1,1], grid_sample `align_corners=True`.
  - Ops: Conv, PRelu, Relu, Pad (reflect), Concat, plus shape glue. **No grid_sample or Resize in the graph.**
  - 8.0 M params, 31,600,805 B, SHA-256 `a77cd229029265e763b67ebec247896b420b0538e8d72cbcbce326b5f4e08a81`. torch vs ORT CPU max diff 1.4e-6.
  - The file is under `C:\dev\tmp\comics\spikes\004b-dewarp-uvdoc\`, not in the repo.
- **C# path (`Program.cs`):**
  - Preprocess like UVDoc's demo: INTER_LINEAR resize to 488x712, RGB /255.
  - ORT 1.24.4 DirectML.
  - The grid is upsampled to the target **exactly** (bilinear, align_corners=True, as UVDoc's `F.interpolate`).
  - Then **one** `cv::remap(LANCZOS4)` from the raw pixels straight to the archival target.
  - Don't use `warpAffine`/`resize` on the 45x31 float map. OpenCV quantises the source position to 1/32 of a cell, about 2.5 archival px steps.
- **Geometry scoring:** the same 004a code. `Classical.cs` is a verbatim copy of 004a's `Program.cs` minus its entry point.
  - (a) **Traced borders:** 004a's gated border traces on the test image, mapped through each method's forward map. For UVDoc that is a Newton inverse of the grid, with residual ≤ 1e-4 px. UVDoc never sees borders, so this is held-out by construction. 004a dewarp uses its leave-one-line-out number.
  - (b) **Dense GT, synthetic only:** a point grid on the flat page, pushed through the known warp and then the method. The score is the non-affine residual per page half against the flat source, in source px. This was added because traced border segments rarely reach the gutter curl zone (HR_010: 1 of 26 does), so border straightness under-measures curl.
- **Synthetic warp (`Curl`):**
  - a cylinder gutter curl over the 30% of the page next to the gutter (singles: right edge; spreads: middle)
  - page bow, i.e. centre lift
  - pinhole projection with f = 2H
  - rotation
  - a 0.94 shrink into a grey-55 background, like a photographed page
  - Sets:

| Set | Gutter wrap | Bow | Rotation |
|---|---|---|---|
| `curl` | 0.7 rad | 0 | 0.8° |
| `bow` | 0 | 0.03H | -1.2° |
| `strong` | 1.2 rad | 0.03H | 1.5° |

## How to Run
```bash
cd .planning/spikes/004b-dewarp-uvdoc && dotnet build -c Release
O=C:/dev/tmp/comics/spikes/004b-dewarp-uvdoc; A=C:/dev/tmp/comics/spikes/003a-sr-classical; P=C:/dev/tmp/comics/spikes/004a-dewarp-classical
git clone https://github.com/tanguymagne/UVDoc $O/UVDoc
C:/dev/tmp/comics/_venv/Scripts/python -I export.py $O/UVDoc $O/uvdoc_grid2d.onnx
E=$O/build/bin/Uvdoc/Release/net11.0/win-x64/Uvdoc.exe
$E selftest                                   # curl inverse, exact grid upsample, grid inverse round-trips
$E ep --model $O/uvdoc_grid2d.onnx --img $A/inputs/HR_049.png --out $O/ep
$E geom --model $O/uvdoc_grid2d.onnx --src "C:/dev/tmp/comics/Dylan Dog Episode 1/Dylan Dog - ZS 1 - Doktor Ksabaras (1987)/01 Doktor Ksabaras" --out $O
$E cand --model $O/uvdoc_grid2d.onnx --inputs $A/inputs --out $O/cand-flat
$E curlset --inputs $A/inputs --out $O/inputs-strong --curl strong
$E cand --model $O/uvdoc_grid2d.onnx --inputs $O/inputs-strong --out $O/cand-strong
$P/build/bin/Dewarp/Release/net11.0/win-x64/Dewarp.exe cand --inputs $O/inputs-strong --out $O/cand-strong
J=C:/dev/tmp/comics/spikes/shared/build/bin/SrJudge/Release/net11.0/win-x64/SrJudge.exe
$J score --inputs $A/inputs --out $O/score-flat --model v6m lanczos=$A/cand/lanczos identity=$P/cand/identity deskew=$P/cand/deskew dewarp=$P/cand/dewarp uvdoc=$O/cand-flat/uvdoc
$J score --inputs $O/inputs-strong --out $O/score-curl --model v6m identity=$O/cand-strong/identity deskew=$O/cand-strong/deskew dewarp=$O/cand-strong/dewarp uvdoc=$O/cand-strong/uvdoc
```
- Viewer: `C:\dev\tmp\comics\spikes\004b-dewarp-uvdoc\viewer.html` is an index. It opens three views:
  - `geom.html`: 50 pages × 4 sets. Panes: input with the 004a traces and the UVDoc sampling grid | 004a dewarp | UVDoc, with the traced borders mapped through each method.
  - `score-flat/viewer.html` and `score-curl/viewer.html`: SrJudge crops, OCR text and confidence, and ms per page.
- Logs: `ep.log`, `geom.log`, `cand-*.log`, `score-*.log`.

## What to Expect
- `selftest`: curl round-trip ≤ 2e-5 px, grid node error 6e-6 px, grid inverse 9e-5 px, then `SELFTEST PASS`.
- `ep`: `DmlExecutionProvider[DmlFusedNode_0_0] x1`, with no CPU node in the DML session. DML vs CPU max diff about 6e-7.
- `geom`: one line per page × set, then 4 `SUMMARY` lines.

## Investigation Trail
1. **Export was clean on the first try.** The reflect pads export as Pad plus shape glue. DML fused the whole graph, so spike 001's grid_sample concern does not apply: the grid_sample stays out of the graph by design.
2. **Grid upsample:** I avoided `warpAffine` on the 45x31 map because of the 1/32-cell interpolation-table quantisation. A plain exact bilinear loop costs 50-110 ms at 17 Mpx.
3. **The first synthetic metric was border straightness, and it barely moved under strong curl** (GT rms 0.29 px). The debug showed the panel border segments are short and stop before the gutter curl zone. Only HR_010's top border crosses it, where rms goes 0.20 → 1.13 px and max 0.56 → 4.71 px. I added the dense non-affine GT metric. Per-half affine fits absorb UVDoc's page crop and scale, and the scan's own per-half tilt.
4. **lostInk first counted the synthetic dark background as "ink"** (25-30%). It now measures only flat-page ink whose curled position falls outside UVDoc's page outline.

## Results

### Stack (RTX 4080 Laptop, ORT DirectML 1.24.4, OpenCV 5.1.0 CPU, 16 threads)
- DML session creation takes 2.15 s, cold. The first run is 79 ms. **Steady state is 12.9 ms** including resize and tensor, against 124 ms on CPU.
- In the pipeline, the net takes 17-65 ms per page (median about 38 ms).
- One fixed input shape means DML compiles only once.
- Per HR page end to end (`cand`, median of 3 runs):

| Page type | Total | Net | Map | Remap |
|---|---|---|---|---|
| Single (2303x3508) | **250 ms** | 38 ms | 47 ms | 158 ms |
| Spread (4960x3443) | **465 ms** | 40 ms | 107 ms | 301 ms |

- **Spreads are 0.47 s per page, over 004a's 0.4 s budget.**

### Geometry, all 50 HR pages (source px; ×6-7 at archival). "dewarp" = 004a held-out
| Set | Metric | input | 004a deskew | 004a dewarp | **UVDoc** |
|---|---|---|---|---|---|
| flat (real) | border skew ° | 0.562 | **0.212** | 0.219 | 0.616 |
| | bow rms | 0.181 | 0.181 | 0.188 | 0.392 |
| | bow max | 0.668 | - | 0.679 | 1.070 |
| | non-affine added (rms / p95) | 0 | 0.42 / 0.41 | 0.44 / 0.73 | **2.18 / 4.08** |
| | flags | - | - | 1 WORSE (048) | **47 WORSE**, 2 ok |
| curl | GT non-affine rms / p95 | 1.50 / 3.39 | 1.75 / 3.56 | 1.67 / 3.35 | 1.53 / 2.96 (better than dewarp on 34/50) |
| bow | GT non-affine rms / p95 | 0.83 / 1.49 | 1.00 / 1.75 | 1.00 / 1.60 | 1.55 / 2.89 (3/50) |
| strong | GT non-affine rms / p95 | 3.56 / 7.97 | 3.58 / 7.93 | 3.47 / 7.52 | **2.73 / 5.34** (46/50) |
| strong | border skew ° | 1.709 | **0.334** | 0.402 | 0.782 |

- UVDoc removes about 25% of the strong curl's distortion and about 0% of the mild curl's. It leaves 0.6-0.8° of residual skew on every set, so it never deskews as well as 004a.
- It **crops to what it thinks is the page**. lostInk is the share of ink cut away:

| Set | Mean | Max | Max page |
|---|---|---|---|
| flat | 2.9% | **34%** | 001 (colour cover) |
| flat (others) | - | 5.2% | 028 |
| flat (others) | - | 4.1% | 002 (pencil mark) |
| synthetic sets | 0.3-0.5% | 7-12% | 001 |

- The output frame is always filled with the page (out-of-image sampling 0.0%), so margins are stretched away.
- On the near-blank covers (001, 002) it predicts a trapezoid: an invented keystone, 7.4 px rms of distortion. The page is textureless, so the grid has nothing to lock onto.

### OCR, SrJudge PP-OCRv6 medium (HR = 6 GT pages / 540 words)
| Set | Method | HR recall | HR pages below raw | HR dia | SY recall | SY false dia | IT F1 | ms / HR page |
|---|---|---|---|---|---|---|---|---|
| flat | raw | 53.0% | - | 12/84 | 88.6% | 20 | 79.2% | 0 |
| flat | identity (004a) | 52.4% | 3 | 8/84 | 88.6% | 17 | 90.0% | 279 |
| flat | deskew (004a) | **52.0%** | **2** | 10/84 | 88.6% | 17 | 87.4% | 313 |
| flat | dewarp (004a) | 50.9% | 3 | 10/84 | 88.6% | 17 | 88.1% | 314 |
| flat | **uvdoc** | 50.4% | 4 | 10/84 | **80.4%** | 15 | 88.6% | 398 |
| strong curl | raw | 45.7% | - | 4/84 | - | - | 59.3% | 0 |
| strong curl | identity | 47.4% | 1 | 8/84 | - | - | 76.0% | 275 |
| strong curl | deskew | **49.4%** | 1 | 6/84 | - | - | 76.5% | 314 |
| strong curl | dewarp | 47.8% | 2 | 7/84 | - | - | 77.9% | 315 |
| strong curl | **uvdoc** | 48.3% | 1 | 6/84 | - | - | 78.1% | 395 |

- **Flat:** per page, UVDoc ties or loses against deskew: 010 57.3 vs 59.0, 049 20.0 vs 26.2.
- **SY strips:** UVDoc treats the synthetic caption strips as warped documents. cap05 drops 82.9 → 65.7% and cap08 91.4 → 77.1%. That is a real regression on non-page input.
- **Curled set:** all methods are within ±1.5 points of each other, inside the ±3-point judge noise. Even at 25% less geometric distortion, OCR does not see the difference at this scale. Neither does 004a.

### Baseline for 004b, from 004a: pass/fail
| Gate (004a baseline) | Result |
|---|---|
| held-out skew ≤ 0.21° | **FAIL** (0.62°) |
| bow rms ≤ 0.18 px | **FAIL** (0.39 px) |
| max ≤ 0.67 px | **FAIL** (1.07 px) |
| no new WORSE pages | **FAIL** (47) |
| HR recall ≥ 52.0% | **FAIL** (50.4%) |
| ≤ 2 pages below raw | **FAIL** (4) |
| SY false diacritics ≤ 20 | pass (15) |
| ≤ 0.4 s per spread | **FAIL** (0.47 s; the net is only 40 ms, the rest is the shared remap) |

### Surprises
- **DirectML ran the whole UVDoc graph as one fused node.** The grid_sample risk from 001 disappears when the grid_sample stays out of the graph.
- UVDoc is a **page-crop model as much as a dewarper**. It maps the page outline it believes in to the full frame. On flat scans with margins, covers or strips, that crop is the main source of distortion and lost content.
- It never removes small rotations well: 0.6-0.8° residual on every set, against 004a's 0.2-0.3°.
- Border straightness is blind to gutter curl on comic pages, because panel segments stop before the curl zone. Curl needs a dense or GT metric, or full-length page edges.
- A 25% geometric gain on strong curl did not show up in OCR at all.

### Recommendation
- **v1 VIS-06 stays 004a:** per-half deskew. UVDoc must not be a default stage. It degrades flat scans (this issue), invents keystone on blank pages, crops content, and hurts non-page strips.
- **UVDoc stays a candidate, not a plan:** an opt-in "curled photo" path, gated by a measured-curl detector plus a no-regression check. Run it, then 004a deskew on its output, and keep the result only if dense or border geometry improves and lostInk is ≈ 0. It would need real curled photographs to justify it. This issue has none.
- Cost if adopted: the 31.6 MB model under `ModelsDirectory`, 13 ms GPU per page, and the remap shared with the upscale. Recheck Doc3D data terms before shipping the weights.
