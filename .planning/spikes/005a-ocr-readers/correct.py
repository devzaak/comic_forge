# Step 3 of 005a: language-aware correction of a reader's output, written as a new pseudo-reader dir so
# bake.py score ranks it like any reader.
#   python correct.py dict <reader>                 diacritic-only restoration against hunspell sr-Latn + hr_HR
#   python correct.py llm  <reader> <ollama-model>  text LLM fixes OCR errors; "+llm" raw, "+llmg" guarded
#   python correct.py stats <base> <derived>...     invented / broken / fixed word counts vs GT
# Guard rule: a word may change only if the new word is in the dictionary and is within edit distance 2 of the
# old one, so the LLM can restore letters but cannot swap in different words.
import json, os, re, sys, unicodedata
from pathlib import Path
import bake

OUT = bake.OUT
DICT = OUT / "dict"
_dicts = None


def dicts():
    global _dicts
    if _dicts is None:
        from spylls.hunspell import Dictionary
        _dicts = [Dictionary.from_files(str(DICT / n)) for n in ("sr-Latn", "hr_HR")]
    return _dicts


_cache = {}
def known(w):
    lw = w.lower()
    if lw not in _cache: _cache[lw] = any(d.lookup(lw) or d.lookup(lw.capitalize()) for d in dicts())
    return _cache[lw]


# Diacritic-only edits: plain -> Croatian letters, and lookalike/foreign diacritics -> Croatian.
SUBS = {"C": "ČĆ", "S": "Š", "Z": "Ž", "D": "Đ", "Č": "ĆC", "Ć": "ČC", "Š": "S", "Ž": "Z", "Đ": "D",
        "Ź": "ŽZ", "Ż": "ŽZ", "Ś": "Š", "Ç": "ČĆ", "Ŝ": "Š", "Ž": "Z"}


def diacritic_variants(w, limit=4):
    pos = [i for i, c in enumerate(w) if c in SUBS][:limit]
    out = {w}
    for i in pos:
        out |= {v[:i] + r + v[i + 1:] for v in out for r in SUBS[w[i]]}
    out.discard(w)
    return out


_freq = None
def freq(w):
    """Summed OpenSubtitles 2018 counts (hermitdave/FrequencyWords sr+hr+bs 50k)."""
    global _freq
    if _freq is None:
        _freq = {}
        for n in ("sr", "hr", "bs"):
            for line in (DICT / f"{n}_50k.txt").read_text(encoding="utf-8").splitlines():
                k, _, c = line.rpartition(" ")
                _freq[k] = _freq.get(k, 0) + int(c)
    return _freq.get(w.lower(), 0)


def fix_word_dict(w, ratio=5):
    """Diacritic-only restoration. Changes only Č Ć Ž Š Đ (and foreign lookalikes); never adds/removes letters.
    Unknown word -> most frequent dictionary-backed variant. Known word -> variant only if it is `ratio`x more
    frequent (STO -> ŠTO). Hunspell sr-Latn alone over-accepts compounds, so a variant needs corpus frequency or
    acceptance by both dictionaries."""
    if not w.isalpha() or len(w) < 2: return w
    f0 = freq(w)
    ok0 = f0 > 0 or (known(w) and not any(c in "ŹŻŚÇŜ" for c in w))
    def valid(v): return freq(v) > 0 or all(d.lookup(v.lower()) or d.lookup(v.capitalize()) for d in dicts())
    cands = sorted((v for v in diacritic_variants(w) if valid(v)), key=lambda v: -freq(v))
    if not cands: return w
    best = cands[0]
    if not ok0: return best if len(cands) == 1 or freq(best) > 0 else w
    return best if freq(best) > ratio * max(f0, 1) and freq(best) >= 50 else w


def fix_text(text, fn):
    return "\n".join(re.sub(r"\w+", lambda m: fn(m.group(0)), unicodedata.normalize("NFC", l).upper()) for l in text.splitlines())


def derive(base, name, fn_text):
    src, dst = OUT / "reads" / base, OUT / "reads" / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob(os.environ.get("DERIVE_GLOB", "*.json"))):
        out = dst / f.name
        if out.exists(): continue
        j = json.loads(f.read_text(encoding="utf-8"))
        import time; t = time.perf_counter()
        j2 = dict(j, text=fn_text(j["text"]) if j["text"].strip() else "")
        j2["ms"] = j["ms"] + (time.perf_counter() - t) * 1000
        out.write_text(json.dumps(j2, ensure_ascii=False, indent=1), encoding="utf-8")


LLM_PROMPT = """Below is raw OCR output of hand-lettered comic book text in Serbian/Croatian (Latin script, mostly ekavian Serbian, e.g. DESILO, VERNO, ZAUVEK).
The OCR often drops or confuses the diacritics Č Ć Ž Š Đ (e.g. STO for ŠTO, VEC for VEĆ, DZ for DŽ) and confuses similar letters (J/D, I/L/1, O/0/Q, U/V).
Correct only such OCR errors. Do not rephrase, translate, reorder, add or remove words. Keep every line break. If a word is unreadable garbage, keep it as is.
Output only the corrected text, in uppercase, nothing else.

OCR:
"""


def llm_fix(model):
    def fn(text):
        r = bake.ollama_read_text(model, LLM_PROMPT + text)
        return bake.clean(r)
    return fn


def guarded(base_text, llm_text):
    """Accept the LLM's word only where it is a small, dictionary-backed edit of the OCR word at the same position.
    Words are aligned by position over the whole text; if the LLM changed the word count, nothing is accepted."""
    from rapidfuzz.distance import Levenshtein
    base = unicodedata.normalize("NFC", base_text).upper()
    lw = re.findall(r"\w+", unicodedata.normalize("NFC", llm_text).upper())
    if len(lw) != len(re.findall(r"\w+", base)): return base
    it = iter(lw)
    def pick(m):
        t, c = m.group(0), next(it)
        return c if c != t and Levenshtein.distance(c, t) <= 2 and known(c) else t
    return re.sub(r"\w+", pick, base)


def stats(base, derived):
    """invented = words the correction created that are not in GT; broken = GT words lost; fixed = GT words gained."""
    for d in derived:
        inv = brk = fix = 0
        for i in bake.IDS:
            gt = bake.gt_lines(i)
            if not gt: continue
            for v in bake.VARS:
                for mode in ("page", "crops", "tiles"):
                    a, b = bake.collect(OUT / "reads" / base, i, v, mode), bake.collect(OUT / "reads" / d, i, v, mode)
                    if not a or not b: continue
                    g = bake.words(gt)
                    ha, _, _ = bake.match(g, bake.words(a["text"].splitlines()))
                    hb, _, eb = bake.match(g, bake.words(b["text"].splitlines()))
                    _, _, ea = bake.match(g, bake.words(a["text"].splitlines()))
                    fix += max(0, len(hb) - len(ha)); brk += max(0, len(ha) - len(hb))
                    _, _, new_wrong = bake.match(ea, eb)  # wrong words in b that were not already wrong in a
                    inv += len(new_wrong)
        print(f"{d:<40} fixed +{fix}  broken -{brk}  invented(new non-GT words) {inv}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if a[0] == "dict":
        derive(a[1], a[1] + "+dict", lambda t: fix_text(t, fix_word_dict))
    elif a[0] == "llm":
        tag = a[2].replace(":", "_")
        derive(a[1], f"{a[1]}+llm-{tag}", llm_fix(a[2]))
        src, raw = OUT / "reads" / a[1], OUT / "reads" / f"{a[1]}+llm-{tag}"
        dst = OUT / "reads" / f"{a[1]}+llmg-{tag}"; dst.mkdir(exist_ok=True)
        for f in raw.glob("*.json"):
            jb, jl = (json.loads(p.read_text(encoding="utf-8")) for p in (src / f.name, f))
            (dst / f.name).write_text(json.dumps(dict(jl, text=guarded(jb["text"], jl["text"])), ensure_ascii=False, indent=1), encoding="utf-8")
    elif a[0] == "stats":
        stats(a[1], a[2:])


FUSE_PROMPT = """This is a scanned comic page in Serbian/Croatian (Latin script, mostly ekavian Serbian). Below are {n} independent
OCR transcriptions of its lettering. They disagree where the scan is blurry, and they often drop the diacritics Č Ć Ž Š Đ.
Look at the image and write one final transcription of all lettered text, one printed line per output line.
For each word choose the reading that the image supports best; restore diacritics only where the word needs them.
Do not translate, do not add words that are not printed, do not describe the image. Output only the transcription.
{cands}"""


def fuse_guard(text, cands):
    """A fused word survives if some candidate has it, or it is a dictionary word within 2 edits of a candidate word."""
    from rapidfuzz.distance import Levenshtein
    pool = {w for c in cands for w in bake.words(c.splitlines())}
    def ok(w):
        return w in pool or (known(w) and any(Levenshtein.distance(w, p) <= 2 for p in pool if abs(len(p) - len(w)) <= 2))
    return "\n".join(" ".join(w for w in bake.words([l]) if ok(w)) for l in text.splitlines())


def fuse(model, name, var, sources, think=False):
    """sources: reader:var:mode. One call per page with the page image at `var`. Writes <name> and <name>+g (guarded)."""
    import time
    dst, dstg = OUT / "reads" / name, OUT / "reads" / (name + "+g")
    dst.mkdir(parents=True, exist_ok=True); dstg.mkdir(parents=True, exist_ok=True)
    for i in bake.IDS:
        cands = [bake.collect(OUT / "reads" / r, i, v, m)["text"] for r, v, m in (s.split(":") for s in sources)]
        listing = "\n\n".join(f"Transcription {k+1}:\n{c}" for k, c in enumerate(cands))
        png = OUT / "imgs" / f"{i}_{var}_page.png"
        with bake.VramSampler() as vs:
            t = time.perf_counter()
            text = bake.clean(bake.ollama_read(model, png, FUSE_PROMPT.format(n=len(cands), cands=listing), 16384, think=think, num_predict=8192 if think else 3072))
            ms = (time.perf_counter() - t) * 1000
        for d, tx in ((dst, text), (dstg, fuse_guard(text, cands))):  # stored as "raw page"; the image var is in the name
                (d / f"{i}_raw_page.json").write_text(json.dumps({"text": tx, "ms": ms, "vram_peak_mb": vs.peak}, ensure_ascii=False), encoding="utf-8")
        print(name, i, f"{ms/1000:.1f}s", flush=True)


if __name__ == "__main__" and sys.argv[1] == "fuse":
    a = sys.argv[2:]
    fuse(a[0], a[1], a[2], a[3].split(","), think="--think" in a)
