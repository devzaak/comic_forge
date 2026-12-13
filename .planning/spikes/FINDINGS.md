# Spike Findings: fidelity-sr-dewarp

Living summary for the user. Updated by the orchestrator after each spike is reviewed. Details per spike in `.planning/spikes/NNN-*/README.md`.

**Status (2026-12-11):** round 1 (001-004b) done. Round 2 `text-legibility`: 005a-c done; round 2 summary below. Order: 001 stack-smoke, 002 ocr-judge, 003a/b/c SR, 004a/b dewarp.

## Context
- Croatian/Serbian scan pages are tiny (~350-390 x 500-591 px); archival target ~3508 px tall needs ~6-7x upscale. Glyph invention is the main risk.
- Italian master pages are ~1100 x 1600 px.

## Results by spike
| # | Spike | Verdict | Key finding | Reviewed |
|---|-------|---------|-------------|----------|
| 001 | stack-smoke | VALIDATED | net11 + OpenCvSharp5 5.1 + ORT DirectML 1.24.4 work; DML 7-19x faster than CPU on conv; DML and CUDA ORT packages clash (one native flavour per build) | 2026-12-11 |
| 002 | ocr-judge | PARTIAL | RapidOcrNet 4.2 works on net11, but OCR *confidence* does not track accuracy (cannot rank upscalers); raw HR scans lose nearly all diacritics (0-2/16 words) | 2026-12-11 |
| 003a | sr-classical | PARTIAL | Lanczos to archival is OCR-neutral (51.3% vs raw 53.0%); unsharp mask *hurts* (-5 to -10 pts); adding pixels alone gives no legibility gain | 2026-12-11 |
| 003b | sr-span | INVALIDATED | Runs fully on DirectML (0.2-0.45 s/page) but HR recall drops to 29.8-39.8% (5/6 pages below raw): invents stroke texture that erases letters | 2026-12-11 |
| 003c | sr-realesrgan | INVALIDATED | anime_6B and x4plus draw crisp but wrong letters: HR recall 39.8-44.4%, IT F1 62.8-77.9%, 4-5/6 pages below raw, even blended at alpha 0.3 | 2026-12-11 |
| 004a | dewarp-classical | PARTIAL | Scans are flat (curl ≤ ~1 src px); real problem is per-half rotation. Per-half deskew from panel borders: skew 0.56°→0.21°, OCR neutral (52.0%), <0.4 s/spread. Curvature model fits noise held-out | 2026-12-11 |
| 004b | dewarp-uvdoc | PARTIAL | Runs as one fused DML node (13 ms/page net) but fails 7/8 004a gates on real flat pages: skew 0.62° vs 0.21°, 47/49 pages WORSE, crops content, HR recall 50.4%. Opt-in curled-photo path only | 2026-12-11 |

## Final summary

The spike stack is finished. The table above has each spike's verdict.

### What v1 should build on
1. **Stack (001):** net11, OpenCvSharp5 and ORT DirectML 1.24.4 work on Windows x64.
   - Ship one ORT native flavour per build. DirectML is the default, because the DML and CUDA packages overwrite each other's `onnxruntime.dll`.
   - Keep resampling such as `grid_sample` in OpenCV, outside the ONNX graphs. Done this way, both SR and UVDoc ran as fully fused DML graphs.
   - Tile to a fixed shape.
2. **Upscale (003a-c):** Lanczos (or linear) to the profile targets. Do not add unsharp masking.
   - SPAN and Real-ESRGAN both reduce lettering legibility on real scans (HR recall 30-44%, against 51% for Lanczos).
   - No learned SR belongs in v1's default path.
3. **Geometry (004a-b):** deskew each page half from its panel borders, with one Lanczos remap combined with the upscale.
   - Curl correction (polynomial or UVDoc) is off by default and opt-in only, behind a measured-curl detector and a no-regression gate.
   - Issue 1's scans are flat. "Not flat" really means per-half rotation.
4. **QA (002, QA-05):** OCR confidence cannot judge quality.
   - Use PP-OCRv6-medium word recall against git-ignored hand GT pages, plus a synthetic false-diacritic noise floor (about 20).
   - Run per-page regression checks with a fallback to the classical path.

### What this changes in planning (for your confirmation; see Decisions)
- **INF-06 re-scope:** "fidelity-first adaptive SR" becomes Lanczos, with learned SR as an optional, per-page-gated stage.
- **Expectations for poor scans:** pixel upscaling cannot recover legibility. The 350-px-wide HR scans stay soft whatever the upscaler. HybridComposite (Italian master art plus Croatian lettering) is the realistic quality path for them, so consider raising Phase 5's priority.
- **VIS-06:** per-half border deskew plus crop and centering. Dewarp is deferred to an opt-in path.
- **QA-05:** reworded around GT/OCR recall, not confidence.
- **FND-02 / INF-01:** one ORT native flavour per build.
- **Storage:** an archival PNG is about 8.3 MB per page, roughly 400 MB per issue. Choose the archival encoding during Phase 1/3 planning.

### Suggested next step
Confirm the decisions above, then apply them to REQUIREMENTS.md and ROADMAP.md. After that, run `/gsd-discuss-phase 1`.

## Decisions needed from you

**Resolved 2026-12-13:** all four accepted as proposed; locked as DEC-007..010 in `PROJECT.md` and applied to REQUIREMENTS/ROADMAP.

- **Reading stage and re-lettering (round 2, non-blocking):**
  - Move a VLM reading stage (transcript, QA metric, gate) into an earlier phase, around Phase 3/4.
  - Keep original lettering pixels by default.
  - Make re-lettering an opt-in reprint look and the Phase 6 core.
  - Confirm before the roadmap update.

- **INF-06 re-scope (non-blocking):** 003a-c show that learned SR hurts lettering on these scans. Proposal: v1 uses Lanczos, learned SR becomes an optional per-page gated stage, and HybridComposite gains priority. Confirm before Phase 3 planning.
- **QA-05 rework (non-blocking):** spike 002 shows OCR confidence cannot detect legibility loss. Proposal: QA-05 compares raw vs restored with a *disagreement* check (word diff between two OCR models / raw vs restored text), and the real metric becomes word recall against a small hand-transcribed local GT set (5+ pages, git-ignored). Confirm when you review.

## Orchestrator notes
- **001:**
  - **Build:** DirectML is the practical GPU default. CUDA needs a separate install of CUDA 12 plus cuDNN 9, several hundred MB.
  - **Packaging:** `Microsoft.ML.OnnxRuntime.DirectML` and `...Gpu.Windows` silently overwrite each other's `onnxruntime.dll`, and DML disappears. Ship one native flavour per build, so FND-02/INF-01 must change.
  - **Version pin:** the DirectML package is pinned at 1.24.4 while ORT core is 1.32.0. Track Windows ML as its successor.
  - **Models:** one unsupported op silently falls back to CPU. Keep resampling in OpenCV, and check EP attribution for every model; UVDoc `grid_sample` is at risk.
  - **Tiling:** every new input shape pays a 11-234 ms DML warm-up, so tile to a fixed shape.
- **002:**
  - **Judge:** PP-OCRv6 medium (multilingual, about 10 s/page on CPU) reads Đ and Ć from 12 px up. v5 latin never outputs Đ.
  - **Raw HR scans:** carons are about 1 px, so every model reads only 0-2 of 16 diacritic words. Source resolution is the limit, not the dictionary.
  - **Confidence:** Spearman rho between confidence and accuracy is about 0-0.6 in the useful range, so confidence only flags catastrophic failures.
  - **Lanczos alone:** it already lifts recall on degraded Italian pages (v5: +12 points).
  - **003 judging:** word recall against hand GT, plus synthetic diacritic counts as the invented-glyph check, plus your eyes in the viewer.
  - **GT transcript:** git-ignored, because it is copyrighted text (DEC-004).
- **003a:**
  - **Judge:** reusable judge and viewer now in `.planning/spikes/shared/SrJudge`. GT is 6 HR pages / 540 words, git-ignored.
  - **Baseline 003b/c must beat:**
    - Lanczos: HR 51.3%, IT 89.4%
    - best classical per set: HR linear 56.1%, IT Lanczos 89.4%, SY nlm5+cubic 90.7%
    - synthetic false diacritics at or below about 20 (the judge's noise floor)
  - **Sharpening:** drop unsharp mask from the pipeline. On blurry JPEGs it amplifies block and ringing noise, and the OCR reads that as strokes.
  - **Storage:** an archival PNG is about 8.3 MB per page, so an issue is about 400 MB. The archival format needs a decision later (e.g. high-quality JPEG/WebP).
- **003b:**
  - **Correction to the explore session:** "PSNR models don't hallucinate" is false on real scans. SPAN erases letters, so it scores the *best* false-diacritic numbers. The invented-glyph check must be recall-based.
  - **Runtime guard:** SPAN outputs can explode (-13..+24 on a 0-1 range), so any SR stage needs a range guard.
  - **ONNX export:** the official arch's inplace SiLU silently breaks a naive export. Always check parity on a natural image.
  - **Weights license:** the code is Apache-2.0, but a third-party card calls the weights research-use only. Treat it as unresolved.
  - **Product default for now:** Lanczos or linear, plus the QA-05 per-page OCR-regression gate with a Lanczos fallback for any SR model.
- **003c:**
  - **SR conclusion (003a-c):** no off-the-shelf learned SR model tested is fit for lettering.
    - v1 SR default: Lanczos or linear.
    - INF-06 "adaptive SR" should be re-scoped: the learned-SR stage is optional and gated per page by QA-05, with a Lanczos fallback.
  - **Later-phase ideas, untested:**
    - learned SR on the art only, with lettering masked to Lanczos
    - a text-aware SR model
    - HybridComposite (Italian art plus Croatian lettering) as the main quality path for poor scans
  - **Real-ESRGAN license:** BSD-3 (code). No separate weight license is stated.
- **004a:**
  - **Pain #3 ("not flat") in issue 1 is rotation, not curl.** The two halves of a spread differ by up to 1.7°, so v1 VIS-06 should deskew each page half from its panel borders, with one Lanczos remap combined with the upscale.
  - **Curvature terms are off by default.** Enable them only behind a held-out straightness gate.
  - **Pages with fewer than 2 borders per direction** (covers, title pages) get rotation-only treatment or none.
  - **Crop and centering:** use the content-ink extent unioned with the border box.
  - **Scoring rule:** always score dewarp held-out, because in-sample flatters it about 3x. QA re-detection on resampled pages needs a resample control.
  - **Next:** 004b UVDoc can only win on curled pages, so it must use synthetic curl or a photographed page.
- **004b:**
  - **DML:** UVDoc runs as one fused DML node once `grid_sample` is kept out of the graph, so 001's risk is resolved.
  - **Behaviour:** UVDoc acts largely as a page-crop model. On flat scans it distorts the page, crops content and leaves 0.6-0.8° of residual rotation.
  - **OCR:** a 25% geometric gain on strong synthetic curl did not show up in OCR.
  - **Keep only as an opt-in curled-photo path**, which needs real curled photos to justify it. Recheck the Doc3D data terms before shipping the weights.

## Round 2: text-legibility (005a-c)

The question for this round: pixel upscaling cannot recover the lettering, so can a local pipeline *read* the text and make it legible, the way Gemini did? 005a covers readers, 005b segment-wise enhancement, and 005c re-lettering.

| Spike | Verdict | Finding |
|---|---|---|
| 005c relettering | **PARTIAL** | Fully local read, gate, clean and re-typeset works (45/48 balloons keep the printed line structure, Croatian-complete fonts, paper fill beats LaMa). But re-lettered pages read *worse* than the original pixels (VLM+dict 78-81% vs 85.6%), and 14% of typeset words are reader errors now printed in clean type. |
| 005b segment-enhance | **INVALIDATED** | No text-pixel treatment beats Lanczos. A levels stretch is neutral (PP 51.3%, VLM+dict 86.1% vs 85.6%). Binarisation, potrace vectorisation and text SR (Swin2SR, incl. its text fine-tune) *look* crisper but lose 14-35 points on both readers. |
| 005a ocr-readers | **VALIDATED** | Local VLMs via Ollama read the HR lettering at **86-87% word recall, 63-71/84 diacritics**, against PP-OCRv6m at 53% / 12. Best: `qwen3.5:9b` + diacritic-only dictionary (86.9%, CER 6.4%, ~7 s/page). Most faithful: 3-reader fusion with image grounding (diacritics 71/84, fewest invented words, ~46 s/page). |

- **005a notes:**
  - **The diacritic "source limit" from 002 was the reader, not the pixels.** A language-aware VLM plus a dictionary recovers most carons.
  - **General VLMs beat document-OCR models** (GLM-OCR, DeepSeek-OCR, MiniCPM) by 15-60 points.
  - **Correction:**
    - A diacritic-only dictionary (Hunspell sr/hr/bs plus a frequency list) fixes +94 to +117 words and breaks **0**.
    - Free-text LLM correction breaks correct words, so it is harmful.
  - **Product path, no Python:**
    - Ollama over `HttpClient` `/api/chat`, with models under `ModelsDirectory` via `OLLAMA_MODELS`.
    - `WeCantSpell.Hunspell` (MIT) for the dictionary pass.
    - A quality mode that runs fusion.
    - The 48 GB Mac is the same API over the LAN (research in `005a-ocr-readers/RESEARCH.md`): Qwen3.6-35B-A3B fits at about 5-10 s/page. 72B does not fit with headroom.
  - **Open:** the big 27-35B offloaded runs are still running. Re-score them with `bake.py score` when `run_big.log` shows `ALLDONE`. The expected gain is +2-5 points.
  - **Planning impact:**
    - This reader pipeline is the input for re-lettering (005c) and for translation (Phase 6).
    - It suggests a reading/OCR stage much earlier than Phase 6.
    - The QA-05 judge stays PP-OCR (cheap) or moves to the VLM.
- **005b notes:**
  - **Look vs legibility:** thresholding a ~1-px-stroke source guesses at every ambiguous pixel, which merges and splits letters. Crisp-looking lettering is less readable.
  - **No text-pixel enhancement stage in restoration.** Text regions stay Lanczos, like the art.
  - **Optional cosmetic:** a levels stretch inside the text mask (paper to white, de-yellowed) is OCR-neutral. It is a candidate for pain #7 (yellow paper).
  - **Reusable:** the text-region mask (detector union plus paper-fraction filter) works, for 005c balloon cleaning and QA region scoring.
  - **Where legibility comes from:** reading (005a) and, for crisp lettering, re-lettering (005c). Not sharpening.
- **005c notes:**
  - **Re-lettering turns soft correct glyphs into crisp wrong words.** That is the invented-glyph failure at word level, so it is not a default in restoration.
  - **Gemini-style output** is only viable as an opt-in "reprint look". It needs the agreement gate, review of low-agreement balloons, and the original kept alongside.
  - **The read, gate, clean and reflow machinery is the core of Phase 6 translation,** and it transfers directly.
  - **Most valuable output:** the hallucination/agreement gate.

### Round 2 summary

**Question:** can a local pipeline read the lettering and make it legible, the way Gemini appeared to?

**Answer:**
1. **Reading: yes (005a).**
   - A local VLM via Ollama plus a diacritic-only dictionary reads the 1987 hand lettering at **86-87% word recall** and up to 71/84 diacritic words. PP-OCR manages 53% and 12.
   - It reaches .NET through Ollama HTTP and `WeCantSpell.Hunspell`, with no Python.
   - The 48 GB Mac can serve bigger models (Qwen3.6-35B-A3B) over the same API on the LAN.
2. **Making the pixels more legible: no (005b, plus 003a-c).**
   - Binarisation, vectorisation, text SR and learned SR all look crisper but read worse.
   - Text regions stay Lanczos. A levels stretch (paper to white) is the only safe cosmetic.
3. **Re-lettering: works, but not as a default (005c).** Reader errors become printed words, and readability falls below the original pixels. Gemini's "perfect" result on one example likely benefited from a much larger model.
   - Its errors are hidden for the same reason: clean type looks right even when a word is wrong.

**Product shape this suggests (for your confirmation, see Decisions):**
- **Restoration (Mode A) keeps the original lettering pixels.** The pipeline is Lanczos, per-half deskew and an optional levels stretch.
- **Add a reading stage earlier than Phase 6.** It provides:
  - a VLM plus dictionary transcript per page
  - a searchable text layer or sidecar
  - the QA legibility metric
  - the agreement gate
- **Re-lettering becomes an opt-in "reprint look" plus the Phase 6 translation core.** Read, gate, clean, reflow, with per-balloon review of low-agreement balloons.
- **HybridComposite remains the main route** to genuinely better art on poor scans.
- **005a big-model re-score (rerun 2026-12-12, after the first run lost Ollama when the worker tab closed):** no big model beats `qwen3.5:9b` + dictionary (86.9% recall, 63/84 diacritics, CER 6.4%, 18 s/page).
  - `qwen3.6:35b` with tiles: 84.3% recall, 64/84 diacritics, CER 8.0%, 28 s/page. That only matches the 9B's own tiles row (84.4%, 66/84), and it invents about 2x as many words.
  - `qwen3.6:27b` with tiles: 84.4% recall, 64/84 diacritics, at 287 s/page.
  - `gemma4:26b`: 81.1% recall, 54/84 diacritics.
  - `qwen3-vl:8b` in thinking mode: 32% of reads failed because thinking used up the token budget, so it is unreliable.
  - `qwen3-vl:32b` and `qwen3.5:27b` were skipped: they ran at more than 800 s/page under 12 GB offload. They are for the Mac.
  - Detail: `C:/dev/tmp/comics/spikes/005a-ocr-readers/BIG_MODELS.md`.
  - **Implication:** model size is not the bottleneck on this laptop. Keep the 9B reader and invest in consensus and verification (007a, 009).

## Round 3 planning: 006 literature review (VALIDATED)

About 45 papers and tools reviewed, with sources in `006-lit-review/RESEARCH.md`.

**The literature confirms every negative result so far:**
- learned and diffusion text SR hallucinate glyphs
- binarisation hurts line OCR
- free-text LLM correction hurts, while image-grounded correction helps
- open comic-translation tools print unchecked OCR

**New leads, ranked:**
1. **TTA multi-read consensus:** run the best reader N times on augmented crops, fuse the reads by alignment, and use per-word entropy as calibrated confidence. Reported gain elsewhere is about +4%.
2. **Per-issue glyph bank:** one letterer writes hundreds of instances of each letter, so sub-pixel fusion of instances recovers the carons from *real pixels*. It cannot invent a glyph that never appears on the page. Pure OpenCvSharp.
3. **Analysis-by-synthesis verification:** render each reader hypothesis with the glyph bank, degrade it like the scan, and compare it with the crop. This is the only check of the reader against the pixels.
4. **Image-grounded, candidate-constrained correction:** the VLM picks among dictionary variants only.
5. **Faithful re-lettering with the letterer's own glyphs,** for verified words only.
6. **HybridComposite dense alignment** (RoMa or LightGlue on top of the panel homography).

**Do not spike:** document binarisers, the TextZoom-family text SR, diffusion text SR, MangaJaNai/waifu2x, FLUX-Text/AnyText2, Manga Restoration.

**Proposed round 3:** 007a tta-consensus-read, 008 glyph-bank, then 009 synth-verify, 007b grounded-correction, 010 glyph-reletter, 011 hybrid-dense-align.

**Question for you:** do several independent scans of the *same* Croatian issue exist? Multi-scan fusion would feed the glyph bank more instances.

## Round 3 results

| Spike | Verdict | One line |
|---|---|---|
| 008 glyph-bank | PARTIAL | Fusion of the letterer's repeated glyphs works, but 7 pages of labels are too few for Č/Ž/Đ |
| 007a tta-consensus-read | PARTIAL | 8 augmented reads give a good per-word confidence (AUROC 0.83), but barely more accuracy (87.6% vs 86.9%) and no diacritic gain (63/84) |
| 009 synth-verify | INVALIDATED | Whole-issue glyph bank works (Š 102, Č 55, Ć 52, Ž 43, Đ 10), but render-and-compare cannot choose or verify words at 8 px cap height (AUROC 0.55) |
| 007b grounded-correction | PARTIAL | A VLM choosing among the 8 reads plus dictionary variants (crop attached) helps a little: 3 models agreeing gives 88.7% recall, 151 wrong, 0 broken; diacritics 66/84 stay below 71 |
| 010 glyph-reletter | PARTIAL | Re-lettering only verified words in the letterer's own (sharpened) glyphs prints almost no wrong words (1.6%) and reads as well as the original per balloon, but whole pages read worse (77-79% vs 85.6%): the read-back gate fails |
| 011 hybrid-dense-align | VALIDATED | A dense residual field on top of the per-panel homography cuts the worst-10% misalignment by about 3x (0.72 to 0.23 HR px with RoMaV2) on 93 HR/IT page pairs; classical OpenCV DIS gets about 90% of that on CPU in 1.6 s/page |

**008 notes (orchestrator review):**
- **Synthetic, known truth:** one Lanczos instance scores 24.4 dB. Fusing 10 instances scores 32.8 dB and 50 score 36.4 dB, for all diacritics including Đ. Gains flatten at about 20 instances.
- **Real leave-one-out (721 instances):** the fused prototype beats the average single instance on 95% of instances (ink IoU 0.31 vs 0.14).
- **Accents:** the Š and Ć accents come out at 2-3x the SNR of a single instance. S/Š classification rises from 59% to 75%.
- **Too few instances:** Č 4, Ž 3, Đ 0. Fixing this needs reads for the whole issue, which is cheap once 007a's reader runs on all 50 pages.
- **Surprise:** about 40% of the raw labels landed on the wrong printed line, although per-word reader support said 3/3. Only an image-side rank test caught them. This is early evidence for 009 (synth-verify).
- **Method:** textbook shift-and-add SR loses to "Lanczos each instance, then robust mean".
- **Prototype look:** prototypes are soft because they converge to the scan's blur, not to the pen line.
- **Before 010:** the glyph cuts need a template-DP re-alignment.
- **Cost and stack:** CPU only, minutes per issue. Every op has an OpenCvSharp5 equivalent.

**007a notes (orchestrator review):**
- **Confidence works.** Per-word disagreement across 8 augmented reads ranks wrong words at AUROC 0.833. The old 3-reader agreement reaches 0.71-0.79.
  - Flagging the top 20% of words catches 52% of the errors. Flagging the top 50% catches 89%.
  - Unanimous words are 48% of the output and are 96% correct. They can skip review.
- **Accuracy barely moves.** The best fusion reaches 87.6% recall vs 86.9%, which is within selection noise. Invented words fall from 114 to 94 and CER from 6.4% to 5.7%.
- **No diacritic gain:** 63-64/84 vs 71/84 for the 005a 3-reader fusion. Augmentations do not change the model's diacritic bias.
- **The right answers are in the reads.** The union of the 8 reads holds 91.5% of the GT words and 70/84 diacritic words. Voting cannot pick them out, but a grounded chooser could. That is 007b's job, and it raises 007b's ceiling.
- **Whole-issue reads are done:** 50 pages, 0 failures, 67 s/page, 5523 words with entropy. These are the labels 008's glyph bank needed. They stay outside the repo because they are copyrighted text.
- **Pipeline implication:** read with TTA x8. Use entropy as the review and verification gate. Hand flagged words to grounded candidate selection (007b) and pixel verification (009).

**009 notes (orchestrator review):**
- **The bank rebuild works.** 6695 instances from the 44 non-GT pages, with 7-25x more diacritics than 008. 007a's whole-issue reads were the right label source.
- **Render-and-compare fails at this resolution.** A rendered correct word explains only about 30% of the crop variance, so it cannot separate candidates.
  - As a chooser: wrong words 157 to 164 of 630, recall 87.6% to 86.3%.
  - As a verifier: AUROC 0.55, against 0.79 for 007a entropy.
- **The candidate sets are good.** 95 of the 157 wrong 007a words have the right word among their candidates. The scorer is what fails.
- **Implication:** drop pixel synthesis as the chooser. 007b (VLM picks among candidates, crop attached) is now the main route. The bank stays useful for 010's look, not for verification.

**007b notes (orchestrator review):**
- **Safe setting (0 broken):** flag words with entropy above 0.5 (about 10% of words). Ask qwen3.5:9b, gemma4:26b and qwen3.6:35b. Change a word only if all three pick the same candidate and it is a dictionary word.
  - Result: recall 87.6% to 88.7%, wrong words 157 to 151 of 630, diacritics 63 to 66 of 84, 0 broken.
- **Best single chooser:** qwen3.6:35b in reversed option order reaches 90.0% recall and 144 wrong, but breaks 5 correct words. Good as the suggested answer in the review screen, not for auto-apply.
- **Option order matters a lot.** At temperature 0, qwen3.5:9b picked the second of two options 106/126 times in one order and 57/126 in the other. Any chooser must ask in at least two orders and require agreement.
- **Bigger is not safer.** gemma4:26b fixes the most but is confidently wrong (p about 1.0) and adds diacritics regardless of order.
- **Probability thresholds do not help.** The constrained letter probability is either saturated (gemma) or flat (qwen).
- **Diacritics:** no safe setting beats 005a's 3-reader fusion (71/84). The VLMs cannot see a 1-2 px caron at this size.
- **Ceiling:** only 54 of the 157 wrong words have the right word in their candidate set within the flagged 39%. The rest need a better reading, not a better choice.
- **Cost:** about 7 min/page extra on the 12 GB laptop (about 11 flagged words x 3 models x 2 orders). Faster on the 48 GB Mac without offload.
- **Hygiene:** the worker committed its own folder (bee7457) against the prompt, but the commit holds only code and README; GT, crops and answers stay outside the repo.

**010 notes (orchestrator review):**
- **The gate fails.** Every variant drops whole-page read-back to 77.4-79.4% (Richardson-Lucy 65.2%, with reader loops), against 85.6% for the original pixels. Diacritics fall to 47-61/84 against 62/84.
- **The parts work.**
  - Verified-word selection is safe: 249 words re-lettered (40%), only 4 printed words not in the GT (1.6%), against 14% for 005c.
  - Per balloon crop, Richardson-Lucy-sharpened bank glyphs read as well as the original (222 vs 221 of 245) and resolve more diacritics (33 vs 29 of 37), with no invented strokes.
  - Pen-line thresholding breaks thin diagonals (M reads as `\/\/`). Drop it.
- **Likely cause (inference, not tested):** the page reader handles lines that mix clean re-lettered words and soft original words worse. The re-lettered words are also paler than the original ink and leave a paper-fill halo.
- **The core tension, now measured:** verified words are the ones the reader already gets right, so re-lettering them can only help diacritics. The uncertain words, which need help, cannot be verified. Only 4 of 007b's 40 safe corrections landed on a located printed line.
- **Product:** do not make re-lettering a restoration default. Keep the selection, the template-DP geometry and the RL prototypes for an opt-in "clean reprint" preview and for Phase 6 translation lettering in the letterer's own hand.
- **If retried:** match ink darkness per word, add paper grain to the fill, re-letter whole lines or balloons, and judge by crop read-back or several page reads (one page read is noisy: a JPEG-q90 re-encode moves single pages by 7-9 words).
- **Cost:** 2-3 s/page on CPU, on top of the 007a reads and the once-per-issue 009 bank.

**011 notes (orchestrator review):**
- **Alignment is solved well enough for HybridComposite.** Per-panel homography leaves a 90th-percentile tile shift of 0.72 HR px. A dense residual field brings it to 0.23 (RoMaV2), 0.23 (RoMa v1), 0.28 (OpenCV DIS) or 0.29 (LightGlue+ALIKED) HR px. It holds on 89-92 of 93 pages.
- **Ship DIS first.** DIS is in OpenCvSharp5, runs on CPU in 1.6 s/page, needs no model and no VRAM, and has no licence question. RoMa is the optional quality arm (5-8 s/page, 7-8 GB peak VRAM).
- **ONNX/DirectML:** DISK and LightGlue export and run on DirectML. ALIKED (`DeformConv`) and RoMa v1 (`linalg_cholesky`) do not export to a runnable graph. RoMaV2 exports, but ORT rejects the graph (bf16 autocast; disabling it was not tried).
- **Licences:** RoMa v1 MIT, LightGlue and DISK Apache-2.0, ALIKED BSD-3. RoMaV2's DINOv3 backbone is under the custom DINOv3 License and needs a legal read before shipping. SuperPoint was not used.
- **New code:** no earlier spike paired HR and IT pages. 011 adds page pairing and IT panel tracing (447 panels on 93 pages); the failure cases are listed in its README.
- **Roadmap:** this de-risks HYB-02 alignment for Phase 5. The HybridComposite priority decision is still yours.
- **Interruption:** the machine rebooted mid-spike (about 23:30); the worker resumed and re-downloaded its models.
