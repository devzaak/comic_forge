---
spike: "006"
idea: text-legibility
name: lit-review
type: research
validates: "Given published work (arXiv/CVPR/ICDAR/ACM MM), open tools and practitioner workflows on restoring and reading text and line art in degraded, low-res, halftoned, JPEG-damaged scans, when each is mapped onto our measured failures (learned SR and binarisation hurt, VLM+dictionary reads at 87%, re-lettering prints reader errors), then at least one untested, local, license-clean pipeline idea is grounded well enough to spike next"
verdict: VALIDATED
related: ["003b-sr-span", "003c-sr-realesrgan", "005a-ocr-readers", "005b-segment-enhance", "005c-relettering"]
tags: [research, ocr, vlm, text-sr, binarisation, manga, translation, reference, glyph]
---

# Spike 006: lit-review

## What This Validates
Does the literature or the tool ecosystem hold a better route to readable lettering than what 003-005 measured, and which ideas deserve the next spikes?

**Short answer: yes, three leads are grounded and untested, and the rest of the field confirms our negative results.**
- **Our failures are the field's named open problem.** Text SR and document enhancement research now calls our F1 "text-image hallucination": TAIR/TeReDiff (ICLR 2026), and TGSR (2026) showing TeReDiff still hallucinates when visual cues are missing. Every text-SR method that gains legibility does it by injecting a text prior (recogniser, codebook, VLM read). That makes it re-lettering in disguise, capped by the reader, just as 005c found.
- **The binarisation finding is consistent with OCR literature.** Modern CRNN and VLM readers want the grey levels. Preprocessing only helps when trained against the reader (NAF-DPM, arXiv 2105.07983).
- **Free-text LLM post-correction hurts in historical OCR too** (no-free-lunches 2025, Levchenko 2025, 2026 pipeline comparison). **Image-grounded correction helps** (Greif et al. 2025). That matches 005a: the dictionary helps, free text breaks words.
- **The open translation tools** (manga-image-translator, BallonsTranslator, comic-translate, Koharu) all print OCR output unchecked. None uses agreement, a dictionary or pixel verification. Our 005c gate is ahead of them.
- **New leads:**
  1. Single-model test-time-augmentation reads fused by alignment, with a consensus-entropy gate (arXiv 2509.09722, CVPR 2026 CE-OCR).
  2. **A per-issue glyph bank:** sub-pixel fusion of the hundreds of repeated instances of each letter by the same letterer. It is an image-grounded prior that cannot invent a glyph, with prior art in patents (US 7702182, 7519221) and in internal-redundancy OCR (arXiv 2508.14557). It enables analysis-by-synthesis verification of reads and faithful re-lettering in the letterer's own hand.
  3. Dense-matcher alignment (RoMa, MIT) for HybridComposite, not learned RefSR.

## Research
Full tables, licenses, feasibility and every URL are in `RESEARCH.md`. The headline license facts below were read from the repos on 2026-12-12.

- **Usable licenses:**
  - DocDiff MIT, DocRes MIT, NAF-DPM MIT
  - DiffTSR Apache-2.0, TATT/TPGSR MIT (no weights)
  - comic-translate Apache-2.0, Koharu Apache-2.0 OR MIT
  - RoMa MIT (DINOv2 part Apache-2.0)
  - Manga Restoration custom: free, commercial use needs written notice
- **Blocked for shipping:**
  - MARCONet/++ (NTU S-Lab, non-commercial)
  - DocEnTr (CC BY-NC 4.0)
  - GDB (no license, academic)
  - DE-GAN (GPL label conflicts with an academic-only README)
  - Magi (academic only)
  - manga-image-translator, BallonsTranslator, comic-text-detector (GPL-3.0: study only)

## Ranked pipeline ideas
Ranked by expected quality gain on *our* lettering, per F1-F5. Quality comes first; cost is reported only.

| Rank | Idea | Why it should work here | Evidence | Risk / cost | Local fit |
|---|---|---|---|---|---|
| 1 | **TTA multi-read + alignment fusion + consensus gate** (one strong reader, N augmented crops: pad, blur, scale l2/l3/l4, ±1 px shift, mild grid warp; Needleman-Wunsch fusion; entropy per word) | Replaces 005a's weaker co-readers with more reads from the best one. Gives a calibrated per-word confidence, which is what the 005c gate and review queue need | +~4% over single shot on historical records (2509.09722); CE-OCR beats self-consistency, with only ~7% escalated | N× time (~7 s × 8 ≈ 1 min/page: fine under quality-over-speed). Augmentations may share the same bias | 12 GB qwen3.5:9b; Mac 35B as the escalation reader |
| 2 | **Per-issue glyph bank** (detect glyph instances on high-agreement words, cluster by read label, register at sub-pixel, robust-mean fuse at 4-6x) | Same letterer, hundreds of instances per letter per issue. √N noise reduction recovers the ~1-px carons from real pixels. **It cannot invent a glyph that never appears on the page** | Prior art: US 7702182 / 7519221 (prototype fusion, synthetic fonts), repeated-character text SR papers, internal-redundancy OCR (2508.14557) | Segmentation of touching hand lettering, and variation between instances. Needs a held-out check: leave-one-out prototype vs instance | Pure OpenCvSharp, no model, .NET-native |
| 3 | **Analysis-by-synthesis read verification** (render each reader hypothesis with glyph-bank prototypes, degrade with the measured PSF + downsample + JPEG, score against the observed crop; pick between hypotheses or flag) | The only check of the reader *against the pixels*. Targets 005c's 14% printed errors and C/Č-type ambiguity directly | Classical model-based OCR; the image-grounded correction win (2504.00414) | The PSF and degradation model must be estimated per issue. It depends on idea 2 | .NET-native |
| 4 | **Image-grounded, candidate-constrained correction** (the VLM picks among the dictionary's diacritic variants for flagged words, crop attached; never free text) | Keeps 005a's "breaks 0" property and extends it to non-diacritic errors where the dictionary has ≥2 candidates | Greif 2025 (image + text helps); no-free-lunches / Levchenko (free text hurts) | Small. Must keep the 0-break guarantee on the 005a GT | Ollama, 12 GB |
| 5 | **Faithful re-lettering with the glyph bank** (an opt-in "reprint look": typeset only gated words using the letterer's own prototypes, keep original pixels elsewhere) | Fixes 005c's two failures: a font that is not the letterer's, and errors printed in clean type. The gate (1+3) decides, and the look stays original | 005c machinery plus idea 2; scanlation practice (human-verified text only) | Kerning and baseline variation; review UX | .NET-native |
| 6 | **HybridComposite alignment with a dense matcher** (panel homography, then RoMa/LightGlue dense residual flow, art from the master, Croatian lettering composited) | The master is the *same drawing* at ~3x resolution: registration beats learned texture transfer. RefSR degrades sharply under scale misalignment | RoMa cross-domain matching; AMSA's critique of C2-Matching and MASA | ONNX/DML op coverage for RoMa; flow failure on re-lettered balloons (mask them) | 12 GB, ONNX |
| 7 | **Western-comic bubble detector** (comic-translate's RT-DETR-v2, Apache code) vs the 005b union mask | Better balloon masks for 005c cleaning, HYB-04 and Phase 6 | Trained on 11k pages including Western comics | Weight license unverified; Phase 6 relevance | ONNX |
| 8 | DocRes deshadow/appearance for yellow paper and show-through (pain #7) | Cosmetic. The task suits DocRes | CVPR 2024 | Text pixels untouched? It must pass the 005b neutrality test | 12 GB |
| — | **Do not spike:** document binarisers (DE-GAN, DocEnTr, GDB, DocDiff), text SR (TSRN/TATT/TPGSR, MARCONet), diffusion text SR (DiffTSR, TeReDiff) as restoration, MangaJaNai/waifu2x, FLUX-Text/AnyText2 re-lettering, Manga Restoration (screentone, not our art) | F1/F2 by construction, or license, or wrong domain | see RESEARCH.md | | |

## Proposed next spikes

| # | Name | Type | Validates |
|---|---|---|---|
| 007a | tta-consensus-read | comparison | Given qwen3.5:9b on 005a crops, when N=8 augmented reads are fused by alignment with per-word consensus entropy, then word recall beats 86.9% and diacritics beat 71/84 on the 6-page GT, and entropy ranks wrong words (AUROC reported) better than 005a's reader count; Mac 35B as the escalation arm for the top ~10% entropy |
| 007b | grounded-candidate-correction | comparison | Given 007a flagged words, when the VLM chooses among Hunspell candidates with the crop attached, then recall rises with 0 broken GT words |
| 008 | glyph-bank | standard | Given high-agreement words of one issue, when glyph instances are clustered and sub-pixel-fused, then leave-one-out prototypes match held-out instances better than Lanczos of a single instance (PSNR/IoU at source scale), and the caron/accent is visibly resolved; viewer of prototypes per letter |
| 009 | synth-verify | comparison | Given 008 prototypes and an estimated PSF, when each reader hypothesis is rendered, degraded and scored against the crop, then picking the best-scoring hypothesis lowers the wrong-word rate of the 005c typeset text (75/538) without lowering recall, and flags most of the rest |
| 010 | glyph-reletter | comparison | Given 008 + 009, when only verified words are re-lettered with the letterer's prototypes, then the VLM+dict read-back is at or above the original pixels (85.6%) and humans judge the look faithful in the viewer |
| 011 | hybrid-dense-align | comparison | Given Croatian/Italian page pairs, when panel homography (HYB-02) is refined with RoMa or LightGlue dense flow, then residual misalignment (edge distance on line art) drops vs homography alone, with DML/CPU EP attribution recorded |

Order: 007a, then 008 (independent; can run in parallel), then 009, 007b, 010, 011. 011 is Phase 5 prep and can wait for roadmap confirmation.

## How to Run
Research only; no code. Read `RESEARCH.md` (sections 1-8, then the feasibility summary and sources).

## What to Expect
A mapped literature table per area, with licenses and local feasibility, and the ranked ideas plus spike proposals above. No benchmark numbers were produced in this spike.

## Investigation Trail
1. Read the RUNBOOK, MANIFEST and FINDINGS (round 2 summary) and the 005a-c READMEs, and defined F1-F5 as the mapping axis.
2. Searched document enhancement and binarisation, text SR, historical OCR and post-correction, VLM fusion, manga restoration, translation tools, reference-based restoration, scanlation practice and descreening.
3. Read 17 repo pages and LICENSE files directly for licenses and pipelines. Several popular "open" models turned out to be non-commercial (MARCONet, DocEnTr, GDB, Magi).
4. **Surprise 1:** the newest text-restoration work (TAIR 2026, TGSR 2026, DiT-TAIR 2025) all moves to "read first, then condition the restorer on the text". That is our 005c pipeline with a generative renderer, and it has the same ceiling.
5. **Surprise 2:** CE-OCR measured word-level ROVER voting at −33.8% on open-ended VLM outputs. Our 005a guard works because it fuses reads of the *same crop*, which stay aligned. Fusion should stay crop-level.
6. **Surprise 3:** no comic or manga tool, and no learned text-SR paper, uses within-issue glyph repetition, although classical document coding (JBIG2/JB2) and old patents do. It is the clearest gap that matches our data: one letterer, a ~100-page issue, 1-px strokes.
7. Searched for a study of upscaling before VLM OCR on Qwen3-VL and found none. Only general evidence that resolution drives VLM OCR (VisualOverload). 005a's crop-level l2/l4 results remain our evidence.

## Results
- **Coverage:** 8 areas, ~45 works and tools, 17 repo licenses verified directly.
- **Confirmations of our results:**
  - F1, text hallucination by learned SR: TAIR/TeReDiff, TGSR, MangaJaNai's own README ("may appear to create dots").
  - F2, binarisation: CRNN line-OCR literature.
  - F3, free-text correction harmful, grounding helps: no-free-lunches, Levchenko, the 2026 pipeline study, Greif 2025.
  - F4, unchecked printing: every open translation tool.
- **Ranked leads:** TTA fusion with a consensus gate (+~4% reported elsewhere), glyph bank, analysis-by-synthesis verification, grounded candidate correction, glyph-bank re-lettering, dense HybridComposite alignment.
- **License blockers found:** MARCONet/++, DocEnTr, GDB, Magi, DE-GAN (conflict), GPL translators (study only).
- **Unverified:**
  - consensus-entropy code license
  - comic-translate HF detector weight license
  - LoFTR/XFeat licenses
  - FLUX-Text and AnyText2 licenses
  - MangaJaNai exact license
- **Data question (non-blocking):** idea 2 works within one issue. If several independent scans of the *same* Croatian issue exist, multi-scan fusion of the lettering would add more instances. Worth asking the user whether such duplicates exist.
