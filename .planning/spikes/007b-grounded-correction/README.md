---
spike: "007b"
idea: text-legibility
name: grounded-correction
type: comparison
validates: "Given the 007a fused read (centre-star, keep >= 2/8) with per-word consensus entropy and candidate sets (8 TTA readings + 005a Hunspell diacritic variants), when a local VLM (qwen3.5:9b; gemma4:26b and qwen3.6:35b as choosers) sees the balloon crop at l4 with the word boxed and must pick one candidate (Ollama JSON-schema enum, never free text) for words above an entropy threshold, then recall rises above 87.6%, diacritics rise above 71/84, wrong words fall below 157/630, and 0 (or near 0) GT words are broken"
verdict: PARTIAL
related: ["005a-ocr-readers", "005c-relettering", "006-lit-review", "007a-tta-consensus-read", "009-synth-verify"]
tags: [ocr, vlm, ollama, qwen, gemma, multiple-choice, candidates, diacritics, gate]
---

# Spike 007b: grounded-correction

## What This Validates
006 lead 4: the answers are in the 8 TTA reads (union 91.5% recall, 70/84 diacritics), but voting cannot select them, and pixel synthesis (009) cannot either.
For words that 007a's entropy flags, can a VLM pick the right candidate when it sees the crop and may answer only with one of the candidates?
1. Recall vs 87.6%, diacritics vs 71/84, wrong words vs 157/630.
2. Broken GT words (right in 007a, wrong after the pick) must stay at 0 or near 0.
3. The gain per flagged fraction (entropy threshold sweep).

**Short answer: grounded choice helps a little, and only on the top ~10-30% by entropy. No chooser breaks 0 words on its own. Requiring agreement makes the gain safe but small. Diacritics never clear 71/84 without breaking words. Verdict: PARTIAL.**
- **Safe (0 broken):** the three models must agree, and the pick must be a lexicon word. Flag H > 0.5 (10% of words): recall **88.7%** (+1.1 pt), wrong **151/630** (-6), diacritics 66/84 (+3), **0 broken**.
  - With all six answers agreeing (3 models x 2 option orders), flagging H > 0 (31%) gives the same result: 88.7%, 151, 65/84, 0 broken.
- **Best with any breakage:** qwen3.6:35b (reversed order) or gemma4:26b (reversed order), lexicon guard, H > 0.5: recall **90.0%** (+2.4 pt), wrong **144/630** (-13), diacritics 69/84.
  - The cost is 5 broken words for qwen3.6 and 9 for gemma.
  - On 2-model agreement (gemma4 + qwen3.6, H > 0.4) the cost falls to 2 broken: 89.3%, 148, 68/84.
- **Diacritics:** a single chooser at a low threshold reaches 70-73/84. But it then breaks 20-45 words, and wrong words go *up* (155-178).
- **Ceiling:** at H > 0.5, 34 wrong 007a words have a GT word among their (multi-candidate) options. The best chooser fixes 18-23 of them, and the safe setting fixes 6.
- **Bias:** every chooser has a strong option-position or diacritic preference. For example, qwen3.5:9b picks the second of two options 106/126 times in forward order and 57/126 in reverse order. gemma4:26b adds a diacritic in 54/245 answers in both orders, at p ~ 1.0, and is often wrong.
  - Agreement across option orders and across models is what removes most breaks.

## Research
- 006 RESEARCH lead 4 (grounded / constrained correction): give the model the candidates and the crop, and constrain the output to the candidates so it cannot invent.
- CE-OCR (arXiv 2504.11101) escalates only high-entropy inputs. 007a showed that entropy ranks wrong words at AUROC 0.83.
- Multiple-choice position bias in LLMs (as in the MCQ-bias literature: the answer changes with option order). The control used here is to ask in both orders and require agreement.
- No downloads. Every model was already in the running Ollama (0.40.22) on `127.0.0.1:11434`. Ollama was used as is: it was not restarted or killed.
- Ollama `format` with a JSON schema `{"choice": enum[A..]}` constrains decoding to an option letter. `logprobs`/`top_logprobs` give the letter probability. These are unconstrained-distribution logprobs, so p is renormalised over the option letters. It is diffuse for the qwen models (median 0.6) and saturated for gemma (median 1.0), so a p threshold barely helps.

| Approach | Result | Status |
|---|---|---|
| Single chooser, forward option order | breaks more than it fixes below H > 0.4 (e.g. 9b at H > 0: 21 fixed, 35 broken) | baseline arm |
| + reversed order, change only if both orders agree | removes position bias, for example 9b at H > 0: 11 fixed, 8 broken | used |
| + lexicon guard (pick must be in the 005a OpenSubtitles freq list or sr/hr/bs Hunspell) | removes non-word picks (a Ř variant, merged-word readings): gemma at H > 0.5 goes from 11 to 8 broken | used |
| + cross-model agreement (2 or 3 models) | 3 models, H > 0.5: 0 broken | **chosen for 0-broken** |
| Neutral prompt (no "look at the accents" hint), 9b | fewer diacritic picks, but no better: both orders give 87.8%, 7 broken, vs 88.5%, 6 with the hint | control, dropped |
| Probability threshold p >= 0.5-0.7 | gemma: no effect (p ~ 1); qwen: removes most changes, both good and bad | not useful |

## How to Run
```bash
cd .planning/spikes/007b-grounded-correction
# needs: 009 verify.pkl (007a fused words + candidates + block locations) and 007a imgs/ (l2/l4 pages)
# Ollama must already serve qwen3.5:9b, gemma4:26b, qwen3.6:35b on 127.0.0.1:11434
sh run.sh       # selftest; ask each model forward + --rev (cached per word); 9b --neutral control; score; viewer
# single steps:
PY=C:/dev/tmp/comics/spikes/005a-ocr-readers/venv/Scripts/python.exe
$PY grounded.py ask qwen3.5:9b [--rev] [--neutral] [--max N]
$PY grounded.py score; $PY grounded.py viewer
```
The run took about 3 h on the 12 GB laptop. Per word, qwen3.5:9b took 0.8 s, gemma4:26b 10 s and qwen3.6:35b 8.5 s; the large models offload and share the GPU with other apps.
All outputs go to `C:\dev\tmp\comics\spikes\007b-grounded-correction\`: `crops/`, `answers/<model>[_neutral][_rev]/<page>_<word>.json`, `ask_*.log`, `score.log`, `results.json` and `viewer.html`. The GT (shared SrJudge, git-ignored) is read only in `score` and `viewer`.

## What to Expect
- `ask` prints one line per word: page, word index, crop mode (box / balloon / page), entropy, the 007a word, the pick, p, and the time.
- `score.log` prints, per answer set (each model, `_rev`, `_both` = both orders agree, `a+b[+c]` = models agree), one row per entropy threshold. Each row gives the flagged count and fraction, recall, diacritics, wrong/630, fixed, broken and changed, followed by the oracle line.
- `viewer.html`:
  - the full config tables per answer set (threshold x p-min x dia-only x lexicon)
  - one card per asked word: the crop as the model saw it, the 007a word, the candidates (green if in the page GT), the OCR line context, and each model's pick with p

## Investigation Trail
1. **Inputs (reused, no new reads):** 009's `verify.pkl` holds the 007a chosen config's 630 words on the 6 GT pages, each with its candidates (all 8 TTA readings in its alignment column + `correct.diacritic_variants` that are lexicon-valid), plus 009's location: block and word region.
   245 words have at least 2 candidates: 197 with H > 0, and 48 unanimous words that have a valid diacritic variant.
2. **Crop:** the 009 text block (balloon) from the l4 page (4x Lanczos), with a 10 px raw margin.
   - The word region is boxed in red when 009 located the word (161 of 245).
   - Otherwise the crop is the block of the nearest located word on the same reader line (47).
   - Otherwise it is the whole l2 page (37).
   - The prompt gives the reader line with the word marked `[[ ]]`, and the options lettered alphabetically.
3. **qwen3.5:9b, forward:** net negative except at H > 0.5 (+1.1 pt, 12 fixed, 6 broken).
   Its picks: the second of two options 106/126 times, with 50 diacritics added. Alphabetical order puts the diacritic variant second, so position and diacritic bias are mixed.
4. **Reversed order (`--rev`):** the 9b second-option rate drops to 57/126. Forward and reverse agree on 150/245. Requiring both orders to agree cuts the breaks by about 4x.
5. **Big choosers:**
   - gemma4:26b makes the most fixes, and also the most confident wrong picks. It agrees with itself across orders 194/245, so its errors are systematic, not positional.
   - qwen3.6:35b is the best single chooser: at H > 0.5 with the lexicon guard, 89.3% and 2 broken (forward), or 90.0% and 5 broken (reverse).
6. **Broken-word inspection:** of the first 12 breaks, most picks were non-words from one odd TTA read: a Czech Ř, a reading that merged two words, letter swaps.
   This led to the lexicon guard. The remaining breaks are real look-alike swaps between short function words one letter apart, where the pick is also a GT word elsewhere on the page.
7. **Agreement ensembles:** requiring 2-3 models (or 3 models x 2 orders) to agree takes broken to 0-2 and keeps about a third of the single-model fixes.
8. **Neutral-prompt control (9b):** removing the accent hint reduces the diacritic picks (21 vs 50 forward), but the both-order result is no better. The hint is not the cause of the breaks; the choosers misread 8 px caps.

## Results

### GT pages (6 pages, 540 GT words, 84 diacritic words, 630 output words); lexicon guard on
| Chooser (answer set) | Flag | Flagged | Recall | Dia /84 | Wrong /630 | Fixed | Broken |
|---|---|---|---|---|---|---|---|
| **007a fused, keep ≥2/8 (baseline)** | - | 0 | 87.6% | 63 | 157 | - | - |
| qwen3.5:9b forward | H > 0 | 31% | 85.7% | 65 | 167 | 19 | 29 |
| qwen3.5:9b forward | H > 0.5 | 10% | 88.9% | 66 | 150 | 12 | 5 |
| qwen3.5:9b both orders agree | H > 0 | 31% | 88.3% | 65 | 153 | 9 | 5 |
| gemma4:26b reverse | H > 0.5 | 10% | 90.0% | 69 | 144 | 22 | 9 |
| gemma4:26b reverse (no guard) | H > 0 | 31% | 85.2% | 72 | 170 | 32 | 45 |
| qwen3.6:35b forward | H > 0.5 | 10% | 89.3% | 68 | 148 | 11 | 2 |
| **qwen3.6:35b reverse** | H > 0.5 | 10% | **90.0%** | 69 | **144** | 18 | 5 |
| qwen3.6:35b both orders agree | H > 0.4 | 18% | 88.7% | 66 | 151 | 9 | 3 |
| gemma4 + qwen3.6 agree | H > 0.4 | 18% | 89.3% | 68 | 148 | 11 | 2 |
| **3 models agree (forward)** | H > 0.5 | 10% | **88.7%** | 66 | **151** | 6 | **0** |
| 3 models agree (forward) | H > 0.2 | 26% | 88.9% | 67 | 150 | 10 | 3 |
| 3 models x 2 orders agree | H > 0 | 31% | 88.7% | 65 | 151 | 6 | **0** |
| 3 models x 2 orders agree | all multi-cand. | 39% | 88.9% | 67 | 150 | 8 | 1 |

Fixed/broken use the same multiset GT labels as 007a's "wrong", so a swap can move a duplicate's label. The counts are exact on these 6 pages, but small.

### Gain per flagged fraction (best single chooser, qwen3.6:35b reverse, lexicon guard; and 3-model agreement)
| Flag H > | flagged | oracle-fixable* | qwen3.6 rev: recall / wrong / broken | 3 models agree: recall / wrong / broken |
|---|---|---|---|---|
| any (≥2 cands) | 39% | 54 | 87.0% / 160 / 28 | 87.6% / 157 / 13 |
| 0 | 31% | 51 | 88.5% / 152 / 16 | 88.5% / 152 / 5 |
| 0.2 | 26% | 48 | 89.1% / 149 / 14 | 88.9% / 150 / 3 |
| 0.4 | 18% | 40 | 89.1% / 149 / 11 | 88.7% / 151 / 1 |
| 0.5 | 10% | 34 | **90.0% / 144 / 5** | **88.7% / 151 / 0** |
| 0.6 | 6% | 20 | 88.5% / 152 / 3 | 88.1% / 154 / 0 |

\* Wrong 007a words above the threshold whose candidate set holds a GT word: the ceiling of any chooser. 009's 95/157 also counted words whose own (wrong) reading appears elsewhere on the page.

### Chooser behaviour (245 asked words)
| Answer set | 2nd of 2 options | kept the 007a word | added a diacritic | agrees with other order | median p | median ms |
|---|---|---|---|---|---|---|
| qwen3.5:9b fwd / rev | 106 / 57 of 126 | 147 / 171 | 50 / 25 | 150 | 0.61 / 0.58 | 870 |
| qwen3.5:9b neutral fwd / rev | 86 / 56 | 177 / 188 | 21 / 14 | 170 | 0.61 / 0.62 | 770 |
| gemma4:26b fwd / rev | 101 / 43 | 124 / 127 | 54 / 54 | 194 | 1.00 / 1.00 | 10 300 |
| qwen3.6:35b fwd / rev | 92 / 55 | 166 / 167 | 43 / 30 | 186 | 0.69 / 0.64 | 8 450 |

### Surprises
- **Bigger is not safer.** gemma4:26b makes the most fixes, but it is confidently wrong (p ~ 1.0), and it adds diacritics regardless of option order. qwen3.6:35b is the best single chooser. qwen3.5:9b (the reader) mostly repeats its own reading bias.
- **Position bias is large** even with temperature 0 and a 2-option enum. Any product chooser must ask in at least two option orders.
- **Low-entropy flagged words are where breaks come from.** Above H 0.5 the 007a word is a coin flip, and choosers gain. Below it, 007a is usually right and every change is a risk.
- **Probability gates fail:** the grammar-constrained letter probability is either saturated (gemma) or flat (qwen), so it cannot replace agreement.

### What this means for the product
- **Ship it only as a gated, agreement-based corrector:** flag 007a words with H > 0.5 (about 10%) and ask 2-3 local VLMs, each in 2 option orders. Accept a change only if all agree and the pick is a lexicon word. Expect about +1 pt recall, -4% wrong words and 0 broken.
  - Cost on the 12 GB laptop: about 11 flagged words/page x (8.5 + 10 + 0.8 s) x 2 orders, about 7 min/page on top of 007a's 61 s. That is within "minutes per page". On the Mac 48 GB the large models run without offload.
- **For the review screen, a single chooser (qwen3.6:35b) at H > 0.5 is a good *suggestion* source** (90.0%, 144 wrong) but not an auto-apply source (5 broken). Show its pick as the default in the human-labelling queue.
- **Diacritics stay at 66-69/84 when safe.** 005a's 3-reader guarded fusion (71/84) is still the best diacritic result. A VLM at these sizes cannot reliably see a 1-2 px caron. 010 (glyph re-lettering at higher resolution) or a per-letter classifier on bank prototypes would be the next attempt.
- The 54-word oracle ceiling (39% of words flagged) bounds any chooser at about 8.6 pt of wrong-word reduction. The rest of 007a's 157 wrong words need a different reading (a new candidate), not a better choice.
