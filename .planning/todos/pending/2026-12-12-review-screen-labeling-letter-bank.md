---
created: 2026-12-12T17:10:00
title: Review screen v1 doubles as a human labelling tool for the per-letterer glyph bank
area: ui/qa
severity: major
files:
  - .planning/spikes/008-glyph-bank/README.md
  - .planning/spikes/007a-tta-consensus-read/README.md
---

## Problem

Spike 008 showed that glyph-bank fusion works: synthetic +8 dB at N=10, and leave-one-out beats a single instance on 95% of instances. The bottleneck is clean labels:
- Č had 4 instances, Ž 3 and Đ 0.
- About 40% of the raw reader labels sat on the wrong printed line.

All scoring also rests on 6 GT pages (540 words), and 007a tuned its keep threshold on those same words.

The user agreed (2026-12-12) to transcribe flagged words by hand. The aim is a clean label set that:
- seeds the per-letterer glyph bank (008/009/010)
- gives held-out GT for honest threshold tuning
- builds a per-issue lexicon of names and sound effects

## Solution

Build this as the first version of the app's review screen, the same screen QA-05 and translation review need. Do not build a separate tool.
- **Queue:** word crops ranked by 007a TTA entropy. The top 20% of words holds about 52% of the errors.
- **Each card:** the enlarged crop, then the 8 TTA readings plus the Hunspell diacritic variants as numbered choices.
- **Input:** press 1-9 to pick a choice, or type the correction. Optional: confirm or fix the glyph cuts. Target 2-5 s per word.
- **Output:** `labels.json` (word, bbox, page, issue, confirmed text, optional cuts) under the git-ignored fixtures path. Never commit it, because it is copyrighted text. Local only.
- **Consumers:** the glyph-bank build (rank test still on), the 009/010 verify and re-letter steps, and a held-out GT for scoring.
- **Language tagging (user, 2026-12-12; detail at phase planning):**
  - Tag every label with its language (hr/sr/it/es/…) and its letterer/edition, so the bank grows into a multi-language store of known characters.
  - Per-language character sets: Croatian/Serbian Č Ć Ž Š Đ; Italian À È É Ì Ò Ù; Spanish Ñ Á É Í Ó Ú ¿ ¡.
  - Per-language dictionaries.
  - The bank is keyed by (letterer, language).
  - The reader, verifier and Hunspell candidate step then pick the right alphabet and comparison glyphs for each issue's language.
  - Italian masters are digital, so the bank matters most for scanned non-Croatian editions.
- **Open question:** does a bank transfer across issues of the same letterer? Spike it before relying on cross-issue reuse.
- **When:** test it after the spikes finish, at the start of the build phases.
