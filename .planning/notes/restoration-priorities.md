---
title: Restoration priorities and fidelity rule (Mode A)
date: 2026-12-11
context: /gsd-explore session on halftone/restoration quality, before Phase 1 discuss
---

# Restoration priorities and fidelity rule

## User pain ranking for raw Yugoslav scans (most to least)
1. Low resolution
2. Hard-to-read text
3. Pages not flat when scanned (curl/warp)
4. Slightly out of focus at times
5. Sometimes 1, sometimes 2 pages per scanned image
6. Not centred
7. Yellow paper and show-through

Halftone dots / moire were **not** named. The original docs centred Phase 3 on halftone removal; it is now secondary (INF-04).

## Decisions from the session
- **Fidelity wins over crispness.** Never invent glyphs; accept softer text over hallucinated letterforms (the same failure that ruled out cloud generative tools). OCR must not get worse after restoration (QA-05).
- **Adaptive upscale.** Scan size varies a lot by issue, so the upscale factor is chosen per page from measured source resolution vs the profile target (INF-06).
- **Dewarp, not just deskew** (VIS-06), classical baseline in Phase 1.
- **Keep all three profiles in v1** (DEC-006 unchanged). Targets (INF-07):
  - `archival`: largest; ~A4 at 300 dpi (~2480x3508 px/page), good on a 4K screen, covers the other profiles
  - `ipad`: iPad Pro 13-inch (2752x2064 class)
  - `kindle`: Kindle Paperwhite (300 ppi, ~1264x1680 class)
  - Exact device generations to confirm at Phase 3 planning (pixel sizes above are from prior knowledge, not verified this session).

## Research pass (researcher tier: sonnet)
Admitted (with source):
- Real-ESRGAN (incl. anime_6B) is BSD-3-Clause; no official ONNX export, self-convert. Source: github.com/xinntao/Real-ESRGAN
- SPAN is Apache-2.0 and PSNR-oriented (not GAN). Source: github.com/hongyuanyu/SPAN. Its lower hallucination tendency is an inference, untested on these scans.
- UVDoc dewarp is MIT, no official ONNX, self-export. It outputs geometry (a warp grid), not pixels, so it cannot invent glyphs. Avoid DocTr: its README asks commercial users to contact the author. Source: github.com/tanguymagne/UVDoc

Unresolved (not to be treated as fact):
- Most OpenModelDB manga/line-art models (MangaJaNai, Digimanga, AnimeJaNai) are CC-BY-NC-SA-4.0; NAFNet deblur is MIT with an ONNX in opencv_zoo. Reason: unverifiable (search snippets only).
- Panel-border dewarping suits comics better than text-line methods. Reason: unverifiable (no source found).

## Follow-ups
- Spike: SPAN vs Real-ESRGAN vs classical upscale, and UVDoc vs classical dewarp, on local real scans (`/gsd-spike`).
- Research questions logged in `.planning/research/questions.md`.

## Quality over speed (user, 2026-12-12)

Output quality matters far more than speed. A page may take minutes, or tens of minutes, if that buys better output. Slow and high quality beats fast and poor. Time per page is a cost to report, never a reason to pick a lower-quality path. Batch throughput comes from running unattended (DEC-006), not from fast stages.
