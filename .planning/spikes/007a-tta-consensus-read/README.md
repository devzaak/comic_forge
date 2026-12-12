---
spike: "007a"
idea: text-legibility
name: tta-consensus-read
type: comparison
validates: "Given qwen3.5:9b (+ the 005a diacritic-only dictionary pass) on the 005a pages and balloon crops, when N=8 augmented reads (l2, l3, l4, pad, blur, ±1 px shift, mild grid warp) are fused by Needleman-Wunsch alignment with per-word consensus entropy, then word recall beats 86.9%, diacritics beat 71/84, and entropy ranks wrong words (AUROC) better than 005a's reader-count agreement"
verdict: PARTIAL
related: ["005a-ocr-readers", "005c-relettering", "006-lit-review", "007b-grounded-correction", "008-glyph-bank", "009-synth-verify"]
tags: [ocr, vlm, ollama, qwen, tta, consensus, entropy, gate]
---

# Spike 007a: tta-consensus-read

## What This Validates
006 lead 1: read each page 8 times with the best single reader (qwen3.5:9b), each time on a slightly different copy of the image, and fuse the 8 reads.
1. Does the fused read beat the best single read (86.9% word recall, 005a) and the best diacritic result (71/84, 005a guarded 3-reader fusion)?
2. Does it invent fewer words, and what does it do to CER?
3. Does the per-word consensus entropy rank wrong words better than 005a's reader-count agreement (AUROC, and the share of errors caught when the top k% of words are flagged)?
4. Research only: the Mac 35B escalation arm.

**Short answer: the confidence signal works. The accuracy gain is small. The diacritic gate fails. Verdict: PARTIAL.**
- **Confidence (pass):** consensus entropy reaches **AUROC 0.833** for wrong words.
  - On the same words, 005a's reader-count agreement reaches 0.713. On the baseline's own words it reaches 0.793.
  - Flagging the top 20% of words by entropy catches **52%** of the wrong words. Flagging the top 50% catches **89%**.
  - Reader-count agreement has only 3 levels, so it plateaus at 54-68% caught.
  - Unanimous words (entropy 0) are 48% of the output. Only 11 of those 301 are wrong, so they are **96% precise**.
- **Recall (marginal):** the best config (centre-star alignment, keep a reading that at least 2 of 8 reads have) reaches **87.6%** against 86.9%. That is +4 of 540 words.
  - With it, invented words fall from 114 to 94, CER falls from 6.4% to 5.7%, and precision stays the same (75% vs 76%).
  - The keep threshold was chosen on this GT, out of 8 options, so +0.7 pt is within selection noise.
  - Plain majority fusion trades recall for precision: 86.3% recall, 81% precision, 83 invented.
- **Diacritics (fail):** the best is **63-64/84**, against 71/84 for 005a's 3-reader fusion. Augmenting the image does not change the model's diacritic bias. It takes different readers, or the image-grounded fuser, to change it.
- **The answers are in the reads, but voting cannot select them.** The union of all 8 reads holds **91.5%** of the GT words and **70/84** diacritic words, at 42% precision. Choosing among those candidates, rather than voting, is 007b's job.

## Research
- 006 RESEARCH §1: test-time augmentation reads fused by alignment with a confidence score (Archibald & Martinez, arXiv 2509.09722). That paper reports that padding and blur help accuracy most and grid warp best separates high from low confidence.
- Consensus entropy (CE-OCR, CVPR 2026, arXiv 2504.11101): it uses vote entropy as the gate, and only about 7% of inputs are escalated. Its word-level ROVER voting did badly on open-ended VLM output, and the same failure shows up here.
- No new downloads were needed. The spike uses the Ollama `qwen3.5:9b` already in `005a/models`. The Ollama instance was already running and was used as is.

| Approach | Pros | Cons | Status |
|---|---|---|---|
| Centre-star NW over the whole page read (v1) | simple, stable, best entropy AUROC | page reads list balloons in different orders on spreads, so votes split (HR_012) | **chosen**, with keep ≥2/8 |
| Line-group fusion (cluster lines across reads order-free, then NW per group) | robust to balloon order | greedy grouping is fragile, entropy AUROC drops to 0.69 | tested, worse |
| Per-balloon crop reads (005a crops) | no order problem | the detector misses balloons and the reads lose context: 82% recall | tested, worse |
| ROVER-style plurality with the gap vote | standard | drops correct words that only 3-4 of 8 reads have | tested: the "plurality" rows |

## How to Run
```bash
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe   # 005a venv (numpy, opencv, rapidfuzz, spylls)
cd .planning/spikes/007a-tta-consensus-read; export PYTHONIOENCODING=utf-8
# Ollama must already serve qwen3.5:9b on 127.0.0.1:11434 (005a How to Run)
$PY tta.py selftest                  # alignment, line-group and line-id asserts
$PY tta.py aug --mode page; $PY tta.py aug --mode crops    # 8 augmented copies per page / 005a crop (616 PNGs)
$PY tta.py read --mode page          # 56 calls, ~1 min/page for 8 reads (cached)
$PY tta.py read --mode crops         # 560 calls (cached)
$PY tta.py score                     # results.json + viewer.html, ~8 min CPU (spylls dict pass and NW in Python)
$PY tta.py issue "<dir of page JPGs>"   # best config over a whole issue -> issue/reads.json
```
All outputs go to `C:\dev\tmp\comics\spikes\007a-tta-consensus-read\` (`imgs/`, `reads/<aug>/`, `results.json`, `viewer.html`, `issue/`, and the logs `read_*.log`, `score.log`, `issue.log`). The GT is the shared SrJudge GT (git-ignored) and is used only for scoring.

## What to Expect
- `read` prints one line per image: the augment, time, VRAM, and the first 80 characters read.
- `score` prints one row per config: recall, dia, precision, invented, CER, wrong/output words, and AUROC for entropy, for xreader (005a agreement) and for the two combined.
- Viewer (`viewer.html`):
  - the ranked config table
  - the catch curves for the baseline, the chosen config and the plurality configs
  - per page: the l2 image, the GT, and the fused read with each word shaded by entropy (orange underline = wrong; hover shows H, winner share, reads containing the word, 005a support), then the 8 raw augmented reads side by side

## Investigation Trail
1. **Augments (all built from the raw scan):** l2 (identity, the 005a baseline input), l3, l4, pad (6% white margin, at l2), blur (Gaussian σ 0.8 at l2), shift ±1 raw px (= 2 px at l2), and warp (5x5 smooth random displacement, ≤1.5 px at l2).
   With temperature 0 and seed 1, the l2 read reproduces the 005a cache byte for byte, so the baseline is exact.
2. **Single augmented reads** (+dict, page): l2 86.9%, blur 85.7%, l3 85.4%, l4 85.0%, shiftm 84.3%, warp 83.3%, shiftp 83.0%, **pad 77.2%**.
   On HR_012, pad fell into an in-line repetition loop: 1229 words, `DA MI SE TIKO REZI` repeated. `bake.clean` only removes repeated *lines*.
   Fusion now drops any read with more than 2x the median word count (`drop_degenerate`). The product reader needs the same guard.
   Unlike the paper's result, padding hurts here, probably because the extra margin costs the model input resolution.
3. **v1 fusion** (centre-star on the medoid read, word-level NW with score 2·sim−1 and gap −0.6, plurality including the gap vote): 86.5% → 86.3% recall after the degenerate-read guard. Precision went up from 76% to 81%, and invented words fell from 114 to 83. Diacritics stayed at 62.
   Loss analysis: fusion lost words that 4-8 of 8 reads had (`ALI 8/8`, `MOGU 7/8`). Almost all of these are on HR_012, a two-page spread.
   The reads list its balloons in different orders, so one block aligns as gaps plus insertions and its votes split.
4. **Line-group fusion** (cluster lines across reads by token-set similarity, then NW per group): no recall gain (86.3%), and entropy AUROC fell from 0.83 to 0.69. Greedy grouping is too fragile. It was dropped.
5. **Keep-threshold sweep.** The real control is how many reads a word needs. Keep the most-voted non-gap reading if at least t of 8 reads have it:

| keep if ≥ t/8 (v1, page) | 1 (union) | **2** | 3 | 4 | 5 | 8 (unanimous) |
|---|---|---|---|---|---|---|
| recall | 89.1% | **87.6%** | 86.5% | 85.9% | 80.0% | 54.3% |
| dia /84 | 64 | 63 | 62 | 62 | 58 | 40 |
| precision | 64.6% | 75.1% | 82.5% | 85.1% | 88.2% | 97.3% |
| invented | 144 | **94** | 73 | 62 | 42 | 7 |
| CER | 4.5% | **5.7%** | 8.1% | 9.2% | 17.1% | 47.0% |
| entropy AUROC | 0.826 | **0.833** | 0.809 | 0.783 | 0.756 | - |

   The line-group union (t=1) reaches 91.5% and 70/84. That is the upper bound for selecting among the candidates (precision 42%).
6. **Crops arm** (8 augments of each 005a balloon crop, 560 reads): best fused 82.2% recall and 59/84, both below page reads. Single l4 crops read 83.0%.
   Its entropy AUROC (0.80) is lower than 005a reader-count support on the same words (0.86). Crops are not the unit for this reader.
7. **Ablations** (leave one augment out, subsets) swing recall by ±3 pt under plurality. The swing comes from 4-4 tie handling at even N and from vote splits, not from any single augment. No subset beats N=8 with keep ≥2/8 consistently.

## Results

### Main table (6 GT pages, 540 words, 84 diacritic words; all +dict)
| Config | Recall | Dia /84 | Precision | Invented | CER | s/page | AUROC entropy | AUROC 005a agreement* |
|---|---|---|---|---|---|---|---|---|
| 005a qwen3.5:9b + dict, l2 page (**baseline**) | 86.9% | 63 | 76.0% | 114 | 6.4% | 6.4 | - | 0.793 |
| 005a 3 readers + image fusion, guarded | 86.5% | **71** | 79.6% | 92 | 7.9% | ~46 | - | 0.802 |
| **TTA N=8, centre-star, keep ≥2/8** | **87.6%** | 63 | 75.1% | 94 | **5.7%** | 61 | **0.833** | 0.713 |
| TTA N=8, centre-star, plurality | 86.3% | 62 | 80.8% | 83 | 7.2% | 61 | 0.829 | 0.760 |
| TTA N=8, line-group, plurality | 86.3% | 59 | 83.1% | 73 | 7.9% | 61 | 0.692 | 0.759 |
| TTA N=8 crops, centre-star | 82.2% | 59 | 72.4% | 135 | 8.6% | 61 | 0.800 | 0.858 |
| TTA union of 8 reads (line-group, ≥1/8) | 91.5% | 70 | 42.3% | 216 | 3.1% | 61 | - | - |

\* 005a agreement = how many of the 3 005a fusion readers (qwen3-vl+dict raw tiles, gemma4+dict l4 tiles, qwen3.5+dict l2 page) have the word on that page: the 005c gate signal. The second column is computed on each row's own output words.
Combining entropy with 005a agreement (H − support/3) gives 0.854 on the chosen config, at the cost of running the other two readers.

### Catch curve: flag the top k% of output words, share of wrong words caught
| Signal (config) | 5% | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|
| 005a agreement (baseline single read) | 18% | 36% | 57% | 66% | 68% | 68% |
| 005a agreement (005a guarded fusion) | 22% | 42% | 61% | 71% | 71% | 71% |
| **entropy (TTA keep ≥2/8)** | 17% | 32% | 52% | 63% | 75% | **89%** |
| entropy + 005a agreement (TTA keep ≥2/8) | 19% | 32% | 54% | 73% | 77% | 84% |

Entropy is close to the 3-reader signal at small k, and it keeps rising where the reader count plateaus. A single reader therefore gets a calibrated review queue, and needs no second or third model.

### Surprises
- **Pad hurts, unlike in the paper (77% single read, plus a repetition loop).** The page is already near the vision encoder's pixel budget, so a margin costs resolution.
- **Diacritic errors are systematic.** Of the 157 wrong words in the chosen config, only 17 carry a diacritic, and correct diacritics appear in the union (70/84) but rarely win a vote. Augments perturb pixels, not the language prior.
- **Spread pages break alignment.** HR_012 drops from 81% (single read) to 75%, because the 8 reads order its balloons differently. A product fuser should align per balloon region using page-read line boxes, or ask for reading-order-stable output.

### Mac 35B escalation arm (research only, not run)
- 005a's big-model rerun found no 12 GB-offloaded model that beats qwen3.5:9b+dict. `qwen3.6:35b` tiles reached 84.3%, invented about 2x as many words, and ran at 28 s/page.
- The escalation would therefore be per word, not per page. Send only the top ~10% entropy words, as the balloon crop plus the 8 candidates, to the Mac's `qwen3.6:35b`/`qwen3-vl:32b` (Ollama on the LAN, same `/api/chat`; 005a RESEARCH.md "Mac 48 GB").
- On this GT, top 10% is about 63 words, which catches about 32% of the errors. At about 1-2 s per balloon on an M4 Pro, that is under 2 minutes per issue.
- It must be candidate-constrained (007b's rule: pick one of the 8 readings or a dictionary variant, never free text), because the big models invent more.
- Expected gain: the diacritic picks, where the union already holds 70/84. The test is 007b's 0-broken-words check on the same GT.

### What this means for the product
- **Gate:** run 8 TTA reads with one model (augments l2, l3, l4, blur, ±1 px shift, warp; drop pad, or keep it behind the degenerate-read guard). Fuse with centre-star NW, keep a reading that ≥2 of 8 reads have, and store the per-word entropy.
  - Unanimous words (48%) are 96% precise and can be auto-accepted.
  - The top ~30% by entropy is the review/escalation queue: it holds about 63% of the errors.
- **Cost:** about 61 s/page on the 12 GB laptop (8 × 7.6 s). That fits "minutes per page". The fusion is pure string alignment and maps directly to C#.
- **Not a diacritic fix.** Keep 005a's diacritic-only dictionary pass, and put image-grounded, candidate-constrained selection (007b) on the flagged words.
- **Output for 008:** `issue/reads.json` holds the whole of Dylan Dog ZS 1 "Doktor Ksabaras" (50 pages, 400 reads, 0 failed, 67 s/page on average). It has 5523 fused words, of which 2677 (48%) are unanimous. Per page it stores fused text with the pivot's line breaks and `words` = [word, entropy, winner share, reads containing it, line]. These are whole-issue glyph-bank labels; use entropy 0 for high-precision labels.

### Open items
- Per-balloon alignment inside page reads, to fix the spread-page vote splitting.
- Choose the keep threshold on a held-out issue's GT, because the ≥2/8 choice is tuned on the same 540 words.
- 007b: candidate-constrained VLM choice for flagged words, with the 8 readings and the dictionary variants as candidates.
