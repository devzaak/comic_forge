# 006 research: restoring and reading text and line art in degraded low-res scans (Dec 2026)

Web research on 2026-12-12. Repo licenses were read from each GitHub repo page or LICENSE file on that date. Everything else comes from paper abstracts, READMEs and search snippets.
- **Numbers:** benchmark figures are the authors' own unless noted.
- **Benchmarks:** none of the benchmarks below (DIBCO, TextZoom, SA-Text, Manga109, ECCO) contains ~1-px-stroke hand lettering in Serbo-Croatian. Our own spikes 003a-005c remain the only measurements on our data.
- **Marking:** an item marked *(unverified)* was seen in snippets only.

## Our measured failures, which every item is mapped against
- **F1, learned SR hurts lettering.** On the HR scans, SPAN reached 30-40% recall, Real-ESRGAN 40-44% and Swin2SR-text lost 14-35 points, against Lanczos at 51%. The models draw stroke texture, or crisp wrong letters (003b, 003c, 005b).
- **F2, binarisation and vectorisation hurt.** They look crisper and read 14-35 points worse (005b). A levels stretch is the only neutral treatment.
- **F3, reading works.** VLM plus a diacritic-only dictionary reaches 86-87% word recall and 63-71/84 diacritics. 3-reader fusion is the most faithful. Free-text LLM correction breaks correct words (005a).
- **F4, re-lettering prints reader errors.** 14% of typeset words are wrong, and the read-back falls to 78-81% against 85.6% for the original pixels. VLMs also hallucinate fluent sentences on crops with no text (005c).
- **F5, constraints.** 100% local, an RTX 4080 Laptop with 12 GB, a 48 GB Mac on the LAN for research, a .NET product path, and quality over speed.

---

## 1. Document image enhancement and binarisation

| Method | What it does | Evidence | License (code / weights) | Local feasibility | Maps to |
|---|---|---|---|---|---|
| **DocDiff** (Yang et al., ACM MM 2023) | Residual diffusion. A coarse predictor plus a diffusion residual restores high-frequency text strokes. Deblurring and binarisation. | SOTA claims on DIBCO-style and document deblur sets | MIT, weights in repo `checksave/` | Small model, fits 12 GB, needs a Python export | **F1/F2.** It is generative on strokes and trained on 300-dpi document text, so at 1 px strokes it will invent stroke detail, the same failure as F1. Not worth a spike. |
| **NAF-DPM** (Cicchetti & Comminiello 2024) | NAFNet predictor plus a fast-ODE diffusion refiner (≤20 steps). Fine-tuned with a CRNN-CTC loss so the output lowers OCR CER. | SOTA on DIBCO / deblur. Reported CER reduction on real documents | MIT, weights on Google Drive | Fits 12 GB | **The OCR-loss idea is the interesting part.** It optimises for the reader, not the look, which is exactly our judge. Retraining on our lettering needs paired HR/LR lettering we do not have, so it stays a later option. |
| **DocRes** (Zhang et al., CVPR 2024) | One generalist model for 5 tasks: dewarp, deshadow, appearance enhancement, deblur, binarisation, with task prompts | Near-SOTA on each task. The CVPR slides concede that GDB is still better at binarisation | MIT, weights on OneDrive | Fits 12 GB | **Deshadow / appearance** is the only plausible use, for pain #7 (yellow paper, show-through), as an alternative to the levels stretch. Binarisation is F2. Dewarp lost to deskew in 004b. |
| **DE-GAN** (Souibgui & Kessentini, TPAMI 2020) | cGAN for cleaning, binarisation, deblur and watermark removal | DIBCO results | GPL-3.0 label, but the README says academic only and commercial use by contacting the author (conflict) | Small | F2, plus the license conflict. Skip. |
| **DocEnTr** (Souibgui et al., ICPR 2022) | ViT encoder-decoder enhancement / binarisation | DIBCO SOTA at the time | CC BY-NC 4.0 | Small | F2, and non-commercial. Skip. |
| **GDB** (Yang et al., Pattern Recognition 2023) | Gated-conv binarisation | Top DIBCO binarisation | No LICENSE. Academic only. Weights not published | | F2, and unusable. Skip. |
| **DescanDiffusion** (AAAI 2024) | "Descanning": scanned print back to the digital original, colour plus artefacts (DESCAN-18K pairs) | Beats general restoration and commercial tools on its own set | Paper CC BY 4.0. Code and weights license unknown *(unverified)* | Diffusion, fits | Closest *task* to ours, but generative on fine detail (F1). Watch only. |

**Literature on whether binarisation helps modern OCR.** "On the Accuracy of CRNNs for Line-Based OCR" (arXiv 2008.02777) cites Holley and Yousefi et al.: binarisation gives little or no gain for CRNN/LSTM engines, and Transkribus HTR+ uses contrast normalisation without binarisation. Vendor reports of large gains come from older engines and receipts. **This matches F2: modern readers want the grey levels.** A gain from preprocessing is only reported when it is trained end to end against the reader (arXiv 2105.07983, NAF-DPM).

## 2. Text super-resolution (TextZoom family and successors)

| Method | What it does | Evidence | License | Feasibility | Maps to |
|---|---|---|---|---|---|
| **TSRN / TextZoom** (Wang et al., ECCV 2020) | First real LR/HR scene-text SR dataset, plus a sequential residual SR net | TextZoom benchmark | Repo public; license not checked | Tiny, single word crops 16x64 to 32x128 | Scene-text word crops at 2x. It is not page-scale hand lettering, so F1 risk. |
| **TPGSR** (Ma et al., 2021/TPAMI) / **TATT** (Ma et al., CVPR 2022) | A text prior (a recogniser's probability sequence) guides SR. TATT adds a transformer for deformed text | TextZoom recognition-accuracy gains | MIT. **No SR weights published**, external recogniser weights only | Small, but needs training | The prior comes from an English recogniser. We would need a Latin/Croatian recogniser plus paired training data. High effort, and still word-crop SR. |
| **MARCONet / MARCONet++** (Li, Zuo, Loy, CVPR 2023, plus extension) | A codebook of character structure priors drives a StyleGAN that generates HR glyph structure | Strong on blind Chinese text SR | NTU S-Lab License 1.0 (**non-commercial**) | ~100 M params, fits | **The worst F1 risk by design:** it generates glyph shapes from a prior. Chinese-character codebook. Non-commercial. Skip. |
| **DiffTSR** (Zhang et al., CVPR 2024) | Image diffusion (SD-based) plus a text-recognition diffusion model, coupled by a "MoM" module | Best realism / fidelity on its Chinese text-SR set | **Apache-2.0**, weights on GDrive/Baidu | SD-scale, fits 12 GB at small crops | It jointly *recognises and redraws*. At word level that is re-lettering (F4) with a learned font. Could test as a "style-preserving re-letter" for gated words only. Low priority. |
| **TeReDiff / TAIR** (Min et al., ICLR 2026) | Text-aware image restoration. A text-spotting head inside the diffusion U-Net conditions the denoising. SA-Text 100K benchmark | SOTA on TextZoom; names "text-image hallucination" as the core failure | Code on project page; license not checked | Diffusion, heavy | **TGSR (arXiv 2610.14281) reports that TeReDiff still hallucinates text when the input lacks visual cues.** That is exactly our 350-px regime. Confirms F1 at research scale. |
| **Unified DiT text-aware restoration** (arXiv 2512.08922) | A VLM extracts the degraded text and feeds it as explicit guidance to a DiT restorer | Beats TeReDiff on SA-Text / RealText F1 | not checked | Large DiT | Again read-then-redraw: it inherits reader errors (F4). Useful only behind our agreement gate. |

**Takeaway, sections 1-2.** The research frontier has rediscovered our F1 and named it "text-image hallucination". Every method that improves legibility at low resolution does it by injecting a *text prior*: a recogniser (TPGSR), a codebook (MARCONet), a VLM read (DiT-2512.08922), or a spotter (TeReDiff). That makes these methods re-lettering in disguise. Their fidelity can never exceed the reader's, which is F3/F4. No text-SR method uses the one prior we have and they lack: **hundreds of instances of the same letterer's glyphs on every page** (see 5).

## 3. Historical-document OCR and post-correction

| Work | Finding | Relevance |
|---|---|---|
| **Kanerva et al. 2025, "OCR error post-correction with LLMs: no free lunches"** (arXiv 2502.01205) | Open-weight LLMs on historical English/Finnish OCR. Mixed results: gains depend on model, quantisation and input length, and some settings degrade the text | Matches F3 (free-text correction breaks words) |
| **Levchenko 2025** (12 MLLMs, historical OCR) *(snippet)* | Gemini and Qwen beat traditional OCR but "over-historicise". **Post-OCR correction degrades rather than improves** | Same failure as our free-text LLM correction |
| **Greif et al. 2025, "Multimodal LLMs for OCR, OCR post-correction and NER in historical documents"** (arXiv 2504.00414) | **Image-grounded** post-correction (the noisy transcript *plus* the page image) substantially improves accuracy, <1% CER on 1754-1870 German directories. Text-only correction was mostly negative in prior work | **Key:** correction only helps when it is grounded in the pixels. Supports a constrained, image-grounded correction step (next spike 007b) |
| **2026 comparative digitisation study** (arXiv 2608.24976) | LLM pipelines underperform their base OCR on edit distance. The LLMs invent errors and add commentary | Supports the gate-before-print rule (F4) |
| **ICDAR 2026 HIPE-OCRepair** (arXiv 2607.08143) | A shared task on LLM post-correction "without overcorrection or hallucination" | Its metrics and protocol are useful for our judge. The field treats overcorrection as the main risk |
| **Kraken / eScriptorium / Calamari** | Line-level CRNN engines. Calamari natively supports **voting over cross-fold-trained models** (Reul et al.), with large CER drops on early prints. Kraken is Apache-2.0 *(from memory)* | Fine-tuning a line recogniser on our own lettering is feasible with ~100s of GT lines. Voting is the classic pre-LLM fusion. Lower priority than VLM fusion, since VLMs already read 87% |
| **"Improving OCR using internal document redundancy"** (arXiv 2508.14557) | Clusters identical glyphs within a document and corrects OCR by cluster majority. A symbol is replaced only above a frequency threshold | **Directly applicable** (see 5) |

## 4. VLM OCR with self-consistency and multi-read fusion

| Work | What it does | Evidence | Maps to |
|---|---|---|---|
| **Consensus Entropy (CE-OCR)** (Zhang et al., CVPR 2026; arXiv 2504.11101) | Runs several VLMs and measures their disagreement (consensus entropy). Low-entropy outputs are accepted through a weighted ensemble; high-entropy ones go to a stronger model. Training-free | Beats self-consistency and single models at equal cost. Only ~7.3% of inputs needed the strong model. **Word-level ROVER voting did badly on open-ended VLM outputs** (−33.8% avg in their table) | It formalises our 005a/005c agreement gate. A CE score per balloon *is* our "needs review" flag. Escalation maps to the Mac (35B) for hard balloons only. Code: github.com/Aslanyulong/consensus-entropy, PyPI `consensus-entropy` (license not verified) |
| **Test-time image augmentations** (Archibald & Martinez, arXiv 2509.09722) | One MLLM reads N augmented copies (padding, blur, grid warp). A Needleman-Wunsch aligner fuses them into a consensus with a confidence score | ~+4% over single shot on historical records (aggregator figure). **Padding and blur help accuracy most; grid warp best separates high from low confidence** | Cheap on one GPU. Gives more "readers" from the single best model (qwen3.5:9b) without the weaker ones in 005a's fusion. **Top next spike (007a)** |
| **Latent probes for abstention** (Yao et al., arXiv 2511.19806) | Linear probes on intermediate-layer VLM states predict OCR errors: +7.6% abstention accuracy over baselines | Needs hidden states, which Ollama cannot expose; llama.cpp or transformers can | Better hallucination detector for F4's empty-crop sentences. Deferred: it needs a training set of our own errors, which 005a/005c already logged |
| **ROVER / alignment voting** (classic ASR/OCR) | DP alignment plus a per-slot vote | Works on aligned *character* strings. Fails on free-form VLM outputs (CE-OCR) | Use it at line or word level on *transcripts of the same crop*, which are well aligned. That is what 005a's guard already does |

## 5. Internal redundancy: repeated glyphs as the prior (the gap in the literature)

Classical document work exploits the fact that a page repeats the same glyphs many times. Lettering by one letterer across a 98-page issue is the extreme case: every letter appears hundreds of times, with small variation.
- **Multi-instance glyph super-resolution.** "Text image SR using within-scale repetition of characters and strokes" (ResearchGate 307952655) and "A super-resolution framework for low-resolution document image OCR" (ResearchGate 258813926) segment, cluster and fuse repeated characters. Frequent characters benefit most, and no external training set is needed.
- **Sub-pixel prototype fusion (patents).** US 7702182, "high-fidelity glyph prototype from low-resolution glyph images", registers the instances of a cluster at sub-pixel precision and fuses them into one prototype at "much higher than practical" resolution. US 7519221 builds a **synthetic font** from cluster prototypes to reconstruct documents. This is what DjVu/JB2 and JBIG2 symbol matching do for compression.
- **OCR from redundancy.** arXiv 2508.14557: cluster-majority correction of OCR.

Why this matters for us:
1. **It cannot invent a glyph.** A prototype is a registered average of N real observations of *that* letterer's letter. Noise falls about as √N, so roughly 100 instances could recover the carons that are about 1 px in any single instance.
2. **It provides the evidence that reading needs.** Each prototype is grounded in the image, not in a language prior.
3. **It gives a faithful re-letter font.** Re-lettering with the letterer's *own* glyph prototypes, not Comic Neue, keeps the original look. Applied only to gated, high-agreement words, it attacks F4's "reads worse than the original" result. The look stays original, and the gate decides what gets printed.
4. **It enables analysis-by-synthesis verification.** Render each reader hypothesis with the prototypes, degrade it with our measured blur, downsample and JPEG, and compare it with the observed crop. The pixel likelihood picks between hypotheses ("Č" vs "C") and flags words where no hypothesis fits. **This is a check of the reader against the pixels, which neither VLMs nor the dictionary can do.** It directly targets F4's 14% printed errors.

No comic or manga tool, and no learned text-SR paper found, does this. It is the strongest novel lead from this review.

## 6. Comic and manga-specific restoration

| Work | What it does | License | Maps to |
|---|---|---|---|
| **Exploiting Aliasing for Manga Restoration** (Xie, Xia, Wong, CVPR 2021) | Scale-estimation net plus restoration of **bitonal screentones** from downsampled manga, using the aliasing patterns as clues | Custom: free for academic and commercial use, **commercial use needs written notice to the author**. Weights on GDrive | Targets screentone, Japanese B/W. Dylan Dog uses ink hatching and line art, not screentone, and halftone is not in the user's pain list. Not for lettering. Watch only (INF-04) |
| **ScreenVAE** (Xie et al., SIGGRAPH Asia 2020), **Manga Inpainting**, **Manga Rescreening** (arXiv 2306.04114) | Screentone latent representation, screentone-aware inpainting and rescreening | github.com/msxie92/ScreenStyle, MangaInpainting (license not checked) | Screentone-aware inpainting matters only if balloons overlap screentone. Our balloons are paper-white (005c paper fill beat LaMa) |
| **Screentone-aware manga SR** (arXiv 2305.08325) | Segments screentone types and runs a matching SR net per region | No code | Same per-region idea as 003c's "SR on art only" note |
| **MangaJaNai** (OpenModelDB) | ESRGAN-family manga upscalers trained for 1200-2048 px digital manga. They remove JPEG and halftone artefacts and **"may appear to create dots"** | "Other" license (CC-BY-NC-SA-4.0 per earlier notes, unverified) | F1: its sources are 3-6x larger than ours. Non-commercial |
| **waifu2x** | Classic anime/manga denoise-SR | MIT | F1 family (CNN SR). Not retested |
| **Classical descreen**: FFT notch filtering (G'MIC `fft` / "descreen", fft-descreen), colour-separation descreen for colour comics (HUJI paper) | Removes periodic halftone peaks in the frequency domain | G'MIC CeCILL. All simple to reimplement in OpenCV | **The right tool if INF-04 halftone ever matters.** Deterministic, cannot invent glyphs, and a notch mask is easy to gate |
| **Scanlation practice** (Fanlore, community guides) | Clean (levels, despeckle, descreen) → redraw (clone stamp) → typeset (fonts per balloon style) → QC. Cleaning is done on a separate layer. Raws are scanned at 600 dpi grey | n/a | Practitioners never sharpen or binarise lettering they keep. When the raw is bad, they **re-typeset with human-verified text**. Their QC step is a human proofread, which is our review queue for low-agreement balloons |

## 7. Comic translation tools and their pipelines

| Tool | Pipeline: detect → OCR → inpaint → typeset | License | Notes for us |
|---|---|---|---|
| **manga-image-translator** (zyddnys) | Default detector (DBNet-ConvNeXt; `ctd`, `craft`, `paddle` options) → OCR `32px` / `48px` / `48px_ctc` / `mocr` (Japanese-centred) → inpaint `lama_large` (also `lama_mpe`, `sd`) → renderer `default` / `manga2eng` | **GPL-3.0**: study only, do not link or copy | The reference architecture. No agreement gate: OCR text is translated and printed as-is |
| **BallonsTranslator** (dmMaze) | comic-text-detector / YSG YOLO / koharu-layout → MIT OCR models, manga-ocr, PaddleOCR-VL-Manga, Hayai OCR → AOT, PatchMatch (classical) or fine-tuned LaMa → built-in typesetting with style presets | **GPL-3.0** | Its strength is a **human-in-the-loop editor**: per-balloon text editing before render. That is the review UX our low-agreement balloons need |
| **comic-translate** (ogkalu2) | **RT-DETR-v2 bubble-and-text detector** (11k comic pages: manga, webtoons, *Western*) → manga-ocr / Pororo / **PP-OCRv5** for everything else (Gemini / Azure optional, cloud) → manga-fine-tuned LaMa or AOT-GAN → wrapped text in the bubble box | **Apache-2.0** (code; HF weights license to check) | The only detector trained on Western comics. A candidate to replace or augment the 005b text mask for balloons. Its OCR for Latin is PP-OCR, which reached 53% on our data |
| **Koharu** (koharu-rs, formerly mayocream) | Koharu Layout HighRes detection and segmentation → manga-ocr, Baberu, Hayai OCR → LaMa-manga, or generative inpaint (FLUX Klein, Qwen-Image GGUF) → multilingual shaping with auto-fit, font fallback, vertical CJK and RTL; local LLM translation via llama.cpp; MCP server | **Apache-2.0 OR MIT** (older versions GPL-3.0) | Rust, candle and llama.cpp: a local-first product shape close to ours. Its text-shaping and auto-fit logic is a permissive reference for TRN-05 |
| **Magi / Magiv2 / v3** (Sachdeva & Zisserman, CVPR 2024, ACCV 2024) | One model: panels, text, characters, reading order, speaker association → OCR → transcript | No LICENSE. **Academic research only** | Reading order and speaker links are useful for translation context (Phase 6), but the license blocks shipping. Its design (detect, order, OCR, transcript) matches our reading stage |
| **comic-text-detector** (dmMaze) | YOLOv5-based text block and mask detection for manga and comics | GPL-3.0 (plus YOLOv5 AGPL lineage) | Do not ship. 005b's own union detector already works |

**Common to all of them:**
- Reader errors are printed unchecked, the F4 problem at product scale.
- Inpainting is LaMa or AOT.
- Typesetting is heuristic box fitting.
- None uses multi-reader agreement, a dictionary or pixel verification.

**Our 005c gate is already ahead of the open tools**, so the work is to borrow their editor UX and detectors, not their pipeline logic.

**Scene-text editing** (style-preserving replace-in-place): AnyText2 (Alibaba, arXiv 2411.15245) and FLUX-Text (arXiv 2505.03329, built on FLUX-Fill). Licenses were not verified. FLUX.1-Fill-dev is *(from memory)* under the non-commercial FLUX.1-dev license. Both are generative, so letterforms are invented by construction (F1/F4). Only relevant for translation into a matching hand style, behind the gate. Low priority.

## 8. Generative and reference-based restoration (HybridComposite with Italian masters)

| Work | What it does | Evidence | License | Maps to |
|---|---|---|---|---|
| **RefSR: C2-Matching** (Jiang et al., CVPR 2021 / TPAMI), **MASA-SR** (Lu et al., CVPR 2021), **AMSA** (arXiv 2201.04358) | Transfers HR texture from a reference image to the LR input through learned correspondence | CUFED5 PSNR gains. **Quality "decreases sharply with scale misalignment"** (AMSA). MASA costs quadratic compute | various (not checked) | Our case is not "similar texture": the Italian master *is the same drawing* at ~3x the resolution. Learned texture transfer is unnecessary and risky. **Direct geometric alignment plus a composite is the better tool** |
| **ReFIR** (arXiv 2410.05601, NeurIPS 2024) | Retrieval-augmented, training-free conditioning of large diffusion restorers on a reference image, to stay faithful to the scene | Plug-in for several restorers | github.com/csguoh/ReFIR (not checked) | Generative. Only conceivable for art regions where the master is damaged. Not for lettering |
| **ReF-LDM** (NeurIPS 2024) | Reference-based face restoration with several HQ references (CacheKV) | FFHQ-Ref | | Shows the trend: generative restoration becomes faithful when it is conditioned on the same identity. Not needed while a pixel master exists |
| **Dense matchers: RoMa / RoMa v2** (Parskatt) | Dense, robust correspondence with certainty. MatchAnything-RoMa targets cross-modality and cross-resolution | Top on cross-domain matching benchmarks | **RoMa code MIT, DINOv2 part Apache-2.0** | **The right upgrade for HYB-02** when ORB/AKAZE plus homography fails: different print editions, re-lettered balloons, paper shrink and local warp. Dense flow gives per-pixel residual warp after the panel homography |
| **LightGlue** (ICCV 2023), **LoFTR**, **XFeat** | Sparse/semi-dense learned matching | Competitive with dense at a fraction of the cost | LightGlue "permissive" per paper. LoFTR and XFeat Apache-2.0 *(from memory, unverified)* | Faster alternatives to RoMa. ONNX ports of LightGlue exist (community) |
| **Patents on same-document reference restoration** (USPTO 6081626, 6968085) | Match two scans of the same document and restore one from the other | n/a | n/a | Prior art for "clean edition as reference". The approach is classical: register, then composite |

**HybridComposite in practice.**
- **Art:** take the art pixels from the aligned Italian master. They come from the same drawing, so this is not generation.
- **Lettering:** keep the Croatian lettering, masked by 005b. Italian lettering is inpainted out (HYB-05), and Croatian text is composited in (HYB-04).
- **Lettering quality:** the Croatian lettering still comes from a 350-px source. HybridComposite fixes the art, not the lettering. **The lettering route is section 5** (glyph-bank prototypes plus gated re-lettering) on top of the master art. That gives a coherent "best possible page": master art, plus Croatian text in the Croatian letterer's own reconstructed glyphs, printed only where readers and pixels agree.

## Feasibility summary (12 GB laptop vs 48 GB Mac)
- **Fits 12 GB comfortably:**
  - DocDiff, DocRes, NAF-DPM, DE-GAN
  - TATT/TPGSR (need training)
  - MARCONet
  - Manga Restoration
  - LaMa (CPU)
  - LightGlue, XFeat, RoMa (RoMa ~1-2 GB at 560 px)
  - TTA multi-read with qwen3.5:9b
- **Fits 12 GB but slow:** DiffTSR and FLUX-class scene-text editing (FLUX Q4 ~12 GB, a tight fit).
- **Needs the 48 GB Mac:**
  - 27-35B VLM readers as the "strong model" in CE-OCR-style escalation. In 005a the 35B was unfair under offload on 12 GB.
  - Full-size FLUX-Text.
- **.NET product path:**
  - Glyph clustering, prototype fusion and analysis-by-synthesis are classical OpenCvSharp code with no model.
  - TTA fusion is Ollama HTTP plus an alignment routine in C#.
  - RoMa or LightGlue run as ONNX through ORT. DirectML op coverage must be checked, especially the RoMa DINOv2 attention and grid_sample, which stays in OpenCV as in 004b.

## Sources
- DocDiff: https://arxiv.org/abs/2305.03892, https://github.com/Royalvice/DocDiff
- NAF-DPM: https://arxiv.org/abs/2404.05669, https://github.com/ispamm/NAF-DPM
- DocRes: https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_DocRes_A_Generalist_Model_Toward_Unifying_Document_Image_Restoration_Tasks_CVPR_2024_paper.html, https://github.com/ZZZHANG-jx/DocRes, slides https://cvpr.thecvf.com/media/cvpr-2024/Slides/29557.pdf
- DE-GAN: https://github.com/dali92002/DE-GAN ; DocEnTr: https://arxiv.org/abs/2201.10252, https://github.com/dali92002/DocEnTR
- GDB: https://arxiv.org/abs/2302.02073, https://github.com/Royalvice/GDB
- Fair evaluation of DL binarisation: https://arxiv.org/abs/2401.11831
- CRNN line OCR and binarisation: https://arxiv.org/abs/2008.02777 ; OCR-gradient preprocessing: https://arxiv.org/abs/2105.07983
- DescanDiffusion: https://arxiv.org/abs/2402.05350
- TextZoom/TSRN: https://arxiv.org/abs/2005.03341, https://github.com/JasonBoy1/TextZoom ; TATT: https://github.com/mjq11302010044/TATT ; TPGSR: https://github.com/mjq11302010044/TPGSR
- MARCONet: https://arxiv.org/abs/2303.14726, https://github.com/csxmli2016/MARCONet ; MARCONet++: https://arxiv.org/abs/2508.07537, https://github.com/csxmli2016/MARCONetPlusPlus
- DiffTSR: https://arxiv.org/abs/2312.08886, https://github.com/YuzheZhang-1999/DiffTSR
- TAIR/TeReDiff: https://arxiv.org/abs/2506.09993, https://cvlab-kaist.github.io/TAIR/ ; TGSR: https://arxiv.org/abs/2610.14281 ; unified DiT TAIR: https://arxiv.org/abs/2512.08922
- No free lunches (LLM post-correction): https://arxiv.org/abs/2502.01205 ; Kanerva et al. RESOURCEFUL 2025: https://aclanthology.org/2025.resourceful-1.8 ; Boros et al. 2024: https://infoscience.epfl.ch/record/307961/files/2024.latechclfl-1.14.pdf
- Multimodal LLMs for historical OCR + post-correction: https://arxiv.org/abs/2504.00414
- Comparative digitisation pipelines: https://arxiv.org/abs/2608.24976 ; HIPE-OCRepair: https://arxiv.org/abs/2607.08143
- Calamari voting / Kraken: https://digitalhumanities.org/dhq/vol/14/2/000451/000451.html, https://arxiv.org/abs/2110.06817
- Consensus Entropy: https://arxiv.org/abs/2504.11101, https://tianyilt.github.io/consensus-entropy/, https://pypi.org/project/consensus-entropy/
- Test-time augmentation MLLM extraction: https://arxiv.org/abs/2509.09722
- Latent-probe abstention: https://arxiv.org/abs/2511.19806
- Internal document redundancy OCR: https://arxiv.org/abs/2508.14557
- Repeated-character text SR: https://www.researchgate.net/publication/307952655 ; LR document OCR SR framework: https://www.researchgate.net/publication/258813926
- Glyph prototype patents: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7702182, https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7519221
- Manga Restoration: https://arxiv.org/abs/2105.06830, https://github.com/msxie92/MangaRestoration ; ScreenVAE: https://github.com/msxie92/ScreenStyle ; Rescreening: https://arxiv.org/abs/2306.04114 ; Screentone-aware SR: https://arxiv.org/abs/2305.08325
- Reversible halftoning: https://github.com/menghanxia/reversiblehalftoning ; Vintage halftone restoration (ICCV 2019): https://openaccess.thecvf.com/content_ICCV_2019/papers/Gao_Deep_Restoration_of_Vintage_Photographs_From_Scanned_Halftone_Prints_ICCV_2019_paper.pdf
- MangaJaNai: https://github.com/the-database/MangaJaNai ; waifu2x ONNX: https://huggingface.co/deepghs/waifu2x_onnx
- FFT descreen: https://github.com/6o6o/fft-descreen, https://gmic.eu/reference/fft.html, https://dercuano.github.io/notes/processing-halftoning.html ; colour-comics descreen: https://pages.cs.huji.ac.il/danix-lab/cglab/projects/comics/comics.pdf
- Scanlation process: https://www.fanlore.org/wiki/Scanlation_Process
- manga-image-translator: https://github.com/zyddnys/manga-image-translator ; BallonsTranslator: https://github.com/dmMaze/BallonsTranslator ; comic-translate: https://github.com/ogkalu2/comic-translate ; Koharu: https://github.com/koharu-rs/koharu ; comic-text-detector: https://github.com/dmMaze/comic-text-detector
- Magi: https://arxiv.org/abs/2401.10224, https://github.com/ragavsachdeva/magi, https://huggingface.co/ragavsachdeva/magi
- COMICS Text+: https://github.com/gsoykan/comics_text_plus ; balloon detection: https://arxiv.org/abs/1902.08137
- AnyText2: https://arxiv.org/abs/2411.15245 ; FLUX-Text: https://arxiv.org/abs/2505.03329, https://github.com/amap-ml/fluxtext
- FontDiffuser: https://arxiv.org/abs/2312.12142
- C2-Matching: https://arxiv.org/abs/2106.01863, https://arxiv.org/abs/2212.09581 ; MASA-SR: https://arxiv.org/abs/2106.02299 ; AMSA: https://arxiv.org/abs/2201.04358
- ReFIR: https://arxiv.org/abs/2410.05601 ; ReF-LDM: https://arxiv.org/abs/2412.05043
- RoMa: https://github.com/Parskatt/RoMa, https://arxiv.org/abs/2305.15404 ; LightGlue: https://arxiv.org/abs/2306.13643 ; matcher licenses overview: https://vismatch.readthedocs.io/en/latest/model_details.html
- Same-document reference patents: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6081626, https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6968085
- Multi-frame text SR / OCR fusion: https://www.m.cs.osakafu-u.ac.jp/cbdar2005/proceedings/papers/O1-2.pdf, https://arxiv.org/abs/2505.06393
- Qwen3-VL tech report: https://arxiv.org/abs/2511.21631 ; VisualOverload (resolution vs OCR): https://arxiv.org/abs/2509.25339
