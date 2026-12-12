# Spike 007a: test-time-augmentation reads with qwen3.5:9b, fused by Needleman-Wunsch alignment, with a per-word
# consensus entropy as confidence (arXiv 2509.09722 TTA reads + CVPR 2026 CE-OCR consensus entropy).
#   python tta.py aug   [--mode page|crops]        -> OUT/imgs/<Id>_<aug>_<unit>.png  (8 augmented copies per unit)
#   python tta.py read  [--mode page|crops]        -> OUT/reads/<aug>/<stem>.json   (cached, one Ollama call per image)
#   python tta.py score                            -> OUT/results.json + OUT/viewer.html
#   python tta.py issue <dir-of-pages>             -> OUT/issue/reads.json  (best config over a whole issue, for 008)
# Unit = whole page (005a best: qwen3.5:9b l2 page) or 005a balloon crop. Augments are built from the raw scan.
# The GT (shared SrJudge, git-ignored) is used only for scoring.
import json, math, os, re, sys, time, unicodedata
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "005a-ocr-readers"))
import bake, correct  # noqa: E402

OUT = Path(r"C:\dev\tmp\comics\spikes\007a-tta-consensus-read")
A5 = bake.OUT
MODEL = "qwen3.5:9b"
IDS = bake.IDS
GT_IDS = [i for i in IDS if bake.gt_lines(i)]
AUGS = ["l2", "l3", "l4", "pad", "blur", "shiftp", "shiftm", "warp"]


# ---------------------------------------------------------------- augmentation
def augment(raw, aug, seed=7):
    """Each augment is built in raw px, then Lanczos-enlarged (l2 unless the aug is a scale)."""
    import cv2
    s = {"l3": 3, "l4": 4}.get(aug, 2)
    img = raw
    if aug in ("shiftp", "shiftm"):
        d = 1.0 if aug == "shiftp" else -1.0
        img = cv2.warpAffine(raw, np.float32([[1, 0, d], [0, 1, d]]), (raw.shape[1], raw.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    up = img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
    if aug == "pad":  # white margin, 6% of the longer side
        p = int(0.06 * max(up.shape[:2]))
        up = cv2.copyMakeBorder(up, p, p, p, p, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    elif aug == "blur":
        up = cv2.GaussianBlur(up, (0, 0), 0.8)
    elif aug == "warp":  # smooth random displacement, 5x5 control grid, max ~1.5 px at l2 (0.75 raw px)
        H, W = up.shape[:2]
        rng = np.random.default_rng(seed)
        g = rng.uniform(-1.5, 1.5, (2, 5, 5)).astype(np.float32)
        dx = cv2.resize(g[0], (W, H), interpolation=cv2.INTER_CUBIC); dy = cv2.resize(g[1], (W, H), interpolation=cv2.INTER_CUBIC)
        xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        up = cv2.remap(up, xs + dx, ys + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return up


def units(mode):
    """(id, unit, raw image) for every page or 005a balloon crop."""
    import cv2
    crops = json.loads((A5 / "crops.json").read_text())
    for i in IDS:
        raw = cv2.imread(str(bake.INP / f"{i}.png"))
        if mode == "page": yield i, "page", raw
        else:
            for k, (x0, y0, x1, y1) in enumerate(crops[i]["crops"]): yield i, f"c{k:02d}", raw[y0:y1, x0:x1]


def cmd_aug(mode):
    import cv2
    d = OUT / "imgs"; d.mkdir(parents=True, exist_ok=True)
    for i, u, raw in units(mode):
        for a in AUGS:
            p = d / f"{i}_{a}_{u}.png"
            if not p.exists(): cv2.imwrite(str(p), augment(raw, a))
    print("aug done", mode)


# ---------------------------------------------------------------- reads
def cmd_read(mode, ids=IDS):
    prompt = bake.PROMPT_PAGE if mode == "page" else bake.PROMPT_CROP
    for a in AUGS:
        rd = OUT / "reads" / a; rd.mkdir(parents=True, exist_ok=True)
        for png in sorted((OUT / "imgs").glob(f"*_{a}_{'page' if mode == 'page' else 'c'}*.png")):
            if png.stem.split(f"_{a}_")[0] not in ids: continue
            cache = rd / (png.stem + ".json")
            if cache.exists(): continue
            with bake.VramSampler() as vs:
                t = time.perf_counter()
                try: text, err = bake.clean(bake.ollama_read(MODEL, png, prompt, 16384, num_predict=2048)), None
                except Exception as e: text, err = "", repr(e)[:300]
                ms = (time.perf_counter() - t) * 1000
            cache.write_text(json.dumps({"text": text, "ms": ms, "vram_peak_mb": vs.peak, "err": err}, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{a} {png.stem} {ms/1000:.1f}s vram={vs.peak} {'ERR ' + err if err else ''} | {text[:80]!r}", flush=True)


# ---------------------------------------------------------------- fusion
from functools import lru_cache


@lru_cache(maxsize=None)
def wsim(a, b):
    from rapidfuzz.distance import Levenshtein
    return 1 - Levenshtein.distance(a, b) / max(len(a), len(b), 1)


def nw(P, R, gap=-0.6):
    """Global word alignment of read R onto pivot P. Match score 2*sim-1 in [-1, 1].
    Returns (col, ins): col[i] = R word aligned to P[i] or None; ins[i] = R words inserted after P[i-1] (i = 0..len(P))."""
    n, m = len(P), len(R)
    S = np.zeros((n + 1, m + 1)); B = np.zeros((n + 1, m + 1), np.int8)  # 0 diag, 1 up (gap in R), 2 left (insert R)
    S[1:, 0] = gap * np.arange(1, n + 1); B[1:, 0] = 1
    S[0, 1:] = gap * np.arange(1, m + 1); B[0, 1:] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = (S[i - 1, j - 1] + 2 * wsim(P[i - 1], R[j - 1]) - 1, S[i - 1, j] + gap, S[i, j - 1] + gap)
            k = int(np.argmax(c)); S[i, j] = c[k]; B[i, j] = k
    col, ins = [None] * n, [[] for _ in range(n + 1)]
    i, j = n, m
    while i > 0 or j > 0:
        k = B[i, j]
        if k == 0: col[i - 1] = R[j - 1]; i -= 1; j -= 1
        elif k == 1: i -= 1
        else: ins[i].insert(0, R[j - 1]); j -= 1
    return col, ins


def entropy(votes, n):
    """Normalised Shannon entropy of the vote distribution over n reads (gap votes = ''), 0 = unanimous, 1 = all differ."""
    c = {}
    for v in votes: c[v] = c.get(v, 0) + 1
    h = -sum(k / n * math.log(k / n) for k in c.values())
    return h / math.log(n) if n > 1 else 0.0


MIN_VOTES = None  # None = plurality against the gap vote; k = keep a reading that >= k of n reads have


def fuse(reads, line_ids=None):
    """reads: list of word lists (one per augmented read). Centre-star MSA on the medoid read, then per-column majority.
    Returns [(word, entropy, p_winner, set_support)] in pivot order. Ties go to the pivot's word.
    line_ids (per read, the line index of each word) adds a 5th field: the pivot line the word falls in."""
    n = len(reads)
    if not any(reads): return []
    def f1(a, b):
        h, _, _ = bake.match(a, b)
        return 2 * len(h) / (len(a) + len(b)) if a or b else 1.0
    piv = max((k for k in range(n) if reads[k]), key=lambda k: sum(f1(reads[k], reads[j]) for j in range(n) if j != k))  # never an empty pivot
    P = reads[piv]
    cols = [[w] for w in P]; gaps = [[] for _ in range(len(P) + 1)]
    for k in range(n):
        if k == piv:
            for g in range(len(P) + 1): gaps[g].append(())
            continue
        col, ins = nw(P, reads[k])
        for i, w in enumerate(col): cols[i].append(w or "")
        for g in range(len(P) + 1): gaps[g].append(tuple(ins[g]))
    sets = [set(r) for r in reads]
    out = []
    PL = line_ids[piv] if line_ids else None
    def emit(votes, line=0):
        c = {}
        for v in votes: c[v] = c.get(v, 0) + 1
        if MIN_VOTES:  # keep the most-voted non-gap reading if at least MIN_VOTES reads have it
            nz = [v for v in c if v]
            if not nz: return
            best = max(nz, key=lambda v: (c[v], v == votes[0]))
            if c[best] < MIN_VOTES: return
        else:  # plain plurality, gap included
            best = max(c, key=lambda v: (c[v], v == votes[0]))  # votes[0] is the pivot's vote
            if not best: return
        h, p = entropy(votes, n), c[best] / n
        for w in (best if isinstance(best, tuple) else (best,)):
            out.append((w, h, p, sum(w in s for s in sets)) + ((line,) if PL else ()))
    for g in range(len(P) + 1):
        votes = [gaps[g][piv]] + [gaps[g][k] for k in range(n) if k != piv]
        emit(votes, PL[g - 1] if PL and g > 0 else 0)
        if g < len(P):
            emit(cols[g], PL[g] if PL else 0)
    return out


def _selftest():
    r = [["A", "BB", "CCC"], ["A", "BB", "CCC"], ["A", "XB", "CCC", "D"], ["A", "CCC"]]
    f = fuse(r)
    assert [w for w, *_ in f] == ["A", "BB", "CCC"], f
    assert f[0][1] == 0.0 and f[1][1] > 0 and f[1][2] == 0.5, f
    col, ins = nw(["A", "B"], ["A", "Z", "B"])
    assert col == ["A", "B"] and ins[1] == ["Z"], (col, ins)
    # Line groups: same lines in a different order must fuse to the same words; a 1-of-4 line is dropped.
    L = [[["NE", "IDI"], ["ALI", "ZAŠTO"]], [["ALI", "ZAŠTO"], ["NE", "IDI"]], [["NE", "IDI"], ["ALI", "ZAŠTO"], ["XX"]], [["ALI", "ZASTO"], ["NE", "IDI"]]]
    f = [w for w, *_ in fuse_lines(L)]
    assert sorted(f) == ["ALI", "IDI", "NE", "ZAŠTO"], f
    f = fuse([["A", "B", "C"], ["A", "B", "C"]], [[0, 0, 1], [0, 1, 1]])
    assert [x[4] for x in f] == [0, 0, 1], f


# ---------------------------------------------------------------- scoring
_rw = {}
_fix = {}
def fixw(w):
    if w not in _fix: _fix[w] = correct.fix_word_dict(w)
    return _fix[w]


def read_words(aug, i, unit_glob, dict_pass):
    k = (aug, i, unit_glob, dict_pass)
    if k not in _rw: _rw[k] = _read_words(*k)
    return _rw[k]


def _read_words(aug, i, unit_glob, dict_pass):
    """Words of one augmented read of page i (crops are concatenated per crop, returned per unit)."""
    out = {}
    for f in sorted((OUT / "reads" / aug).glob(f"{i}_{aug}_{unit_glob}.json")):
        t = json.loads(f.read_text(encoding="utf-8"))["text"]
        if dict_pass: t = correct.fix_text(t, fixw)
        out[f.stem.split(f"_{aug}_")[1]] = [w for w in (bake.words([l]) for l in t.splitlines()) if w]  # list of lines
    return out


def label(out_words, gt):
    """Wrong = output word not matched in the page GT multiset (later duplicates are the extras)."""
    pool = {}
    for w in bake.words(gt): pool[w] = pool.get(w, 0) + 1
    lab = []
    for w in out_words:
        if pool.get(w, 0) > 0: pool[w] -= 1; lab.append(0)
        else: lab.append(1)
    return lab


def auroc(score, wrong):
    """P(score of a wrong word > score of a right word), ties = 0.5 (Mann-Whitney)."""
    pos = [s for s, y in zip(score, wrong) if y]; neg = [s for s, y in zip(score, wrong) if not y]
    if not pos or not neg: return None
    a = np.array(pos)[:, None]; b = np.array(neg)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (len(pos) * len(neg)))


def catch_curve(score, wrong, ks=(5, 10, 15, 20, 30, 40, 50)):
    """Flag the top k% of output words by score (ties broken by a fixed order) -> share of wrong words caught."""
    order = np.lexsort((np.arange(len(score)), -np.array(score)))
    W = sum(wrong)
    return {k: (sum(wrong[j] for j in order[:round(len(score) * k / 100)]) / W if W else None) for k in ks}


def page_score(text_words, i):
    return bake.score_text([" ".join(text_words)], bake.gt_lines(i))


def agg(per):
    G = sum(p["gt_words"] for p in per.values()); Hh = sum(p["hits"] for p in per.values()); O = sum(p["ocr_words"] for p in per.values())
    D = sum(p["dia_total"] for p in per.values()); Dh = sum(p["dia_hits"] for p in per.values())
    cw = {i: sum(len(w) for w in bake.words(bake.gt_lines(i))) for i in per}
    return {"recall": Hh / G, "hits": Hh, "gt": G, "precision": Hh / O if O else 0, "dia": f"{Dh}/{D}", "dia_hits": Dh,
            "invented": sum(len(p["invented"]) for p in per.values()), "cer": sum(p["cer"] * cw[i] for i, p in per.items()) / sum(cw.values()),
            "ocr_words": O}


def cross_reader_support(words, i):
    """005a/005c agreement: how many of the 3 005a fusion readers (page-level word sets, each at its best scale) have the word."""
    srcs = [("qwen3vl8b-instruct+dict", "raw", "tiles"), ("gemma4-e4b+dict", "l4", "tiles"), ("qwen35-9b+dict", "l2", "page")]
    sets = [set(bake.words(bake.collect(A5 / "reads" / r, i, v, m)["text"].splitlines())) for r, v, m in srcs]
    return [sum(w in s for s in sets) for w in words]


def drop_degenerate(reads):
    """A read with more than 2x the median word count is a repetition loop (seen: pad HR_012, 1229 words): treat it as failed."""
    n = [sum(map(len, r)) for r in reads]
    med = sorted(n)[len(n) // 2]
    return [r if med == 0 or c <= 2 * med else [] for r, c in zip(reads, n)]


def fuse_lines(reads, thr=0.5):
    """Line-group fusion. reads = per read a list of lines (word lists). Page reads list balloons in different orders, so
    lines are first grouped across reads order-free (token-set similarity to the group's first line, >= thr; a read may
    add several lines to one group, which handles split lines), then each group is NW-fused over all n reads (reads
    without a line in the group vote 'gap'). Groups follow the pivot (medoid) read's line order, new groups after."""
    from rapidfuzz import fuzz
    n = len(reads)
    flat = [[w for l in r for w in l] for r in reads]
    def f1(a, b):
        h, _, _ = bake.match(a, b)
        return 2 * len(h) / (len(a) + len(b)) if a or b else 1.0
    cen = [sum(f1(flat[k], flat[j]) for j in range(n) if j != k) for k in range(n)]
    order = sorted(range(n), key=lambda k: -cen[k])
    groups = []  # [rep string, {read: words}]
    for k in order:
        for line in reads[k]:
            txt = " ".join(line)
            best, bs = None, thr * 100
            for g in groups:
                sc = fuzz.token_set_ratio(txt, g[0]) if len(line) > 1 or len(g[0].split()) == 1 else fuzz.ratio(txt, g[0])
                if sc > bs or (sc == bs and best is None and sc > thr * 100): best, bs = g, sc
            if best is None: groups.append([txt, {k: list(line)}])
            else: best[1].setdefault(k, []).extend(line)
    out = []
    for g in groups:
        out += fuse([g[1].get(k, []) for k in order])  # order[0] = medoid, so fuse() picks a pivot among members
    return out


def run_config(mode, augs, dict_pass=True, dict_after=False, lines=True, min_votes=None):
    """Fuse the given augs for every GT page. Returns per-page fused words with confidences.
    lines=False is the first version: one centre-star NW over the flattened page."""
    global MIN_VOTES
    MIN_VOTES = min_votes
    glob = "page" if mode == "page" else "c*"
    res = {}
    for i in IDS:
        rw = {a: read_words(a, i, glob, dict_pass and not dict_after) for a in augs}
        unit_keys = sorted(set().union(*[set(r) for r in rw.values()]))
        fused = []
        for u in unit_keys:
            rs = drop_degenerate([rw[a].get(u, []) for a in augs])
            f = fuse_lines(rs) if lines else fuse([[w for l in r for w in l] for r in rs])
            if dict_after: f = [(fixw(w), h, p, s) for w, h, p, s in f]
            fused += [(w, h, p, s, u) for w, h, p, s in f]
        res[i] = fused
    return res


def evaluate(res, name, extra=None):
    per, allw = {}, []
    for i in GT_IDS:
        ws = [t[0] for t in res[i]]
        per[i] = page_score(ws, i)
        lab = label(ws, bake.gt_lines(i))
        crs = cross_reader_support(ws, i)
        allw += [dict(page=i, w=t[0], h=t[1], p=t[2], s=t[3], unit=t[4], wrong=y, xr=c) for t, y, c in zip(res[i], lab, crs)]
    r = {"name": name, **agg(per), **(extra or {}), "pages": {i: {k: v for k, v in p.items() if k in ("recall", "dia_hits", "dia_total", "hits", "gt_words", "invented", "missed")} for i, p in per.items()}}
    wrong = [w["wrong"] for w in allw]
    r["n_words"] = len(allw); r["n_wrong"] = sum(wrong)
    r["auroc"] = {"entropy": auroc([w["h"] for w in allw], wrong), "1-p_winner": auroc([-w["p"] for w in allw], wrong),
                  "tta_set_support": auroc([-w["s"] for w in allw], wrong), "xreader_support": auroc([-w["xr"] for w in allw], wrong),
                  "entropy+xreader": auroc([w["h"] - w["xr"] / 3 for w in allw], wrong)}
    r["curve"] = {"entropy": catch_curve([w["h"] for w in allw], wrong), "xreader_support": catch_curve([-w["xr"] for w in allw], wrong),
                  "entropy+xreader": catch_curve([w["h"] - w["xr"] / 3 for w in allw], wrong)}
    r["words"] = allw
    print(f"  {name}: recall {r['recall']:.1%} dia {r['dia']} AUROC H {fmt(r['auroc']['entropy'])}", flush=True)
    return r


def baseline_rows():
    """005a references on the same pages: single qwen3.5:9b+dict l2 page (86.9%) and guarded fusion (71/84)."""
    rows = []
    for name, rdir, v in (("005a qwen35-9b+dict l2 page (baseline)", "qwen35-9b+dict", "l2"), ("005a fuse-q35-9b-l4+g (3 readers + image, guarded)", "fuse-q35-9b-l4+g", "raw")):
        res = {i: [(w, 0.0, 1.0, 1, "page") for w in bake.words(bake.collect(A5 / "reads" / rdir, i, v, "page")["text"].splitlines())] for i in IDS}
        r = evaluate(res, name)
        if "baseline" in name:  # the 005a agreement signal is exactly xreader_support on these words
            r["baseline_auroc_xreader"] = r["auroc"]["xreader_support"]
        rows.append(r)
    return rows


def read_ms(mode, augs):
    glob = "page" if mode == "page" else "c*"
    tot = 0.0
    for a in augs:
        for i in GT_IDS:
            for f in (OUT / "reads" / a).glob(f"{i}_{a}_{glob}.json"): tot += json.loads(f.read_text(encoding="utf-8"))["ms"]
    return tot / len(GT_IDS)


def have(mode, augs):
    glob = "page" if mode == "page" else "c*"
    return all(list((OUT / "reads" / a).glob(f"{i}_{a}_{glob}.json")) for a in augs for i in IDS) if all((OUT / "reads" / a).exists() for a in augs) else False


BEST = "TTA N=8 page v1 centre-star keep if >= 2/8"


def cmd_score():
    rows = baseline_rows()
    for mode in ("page", "crops"):
        if not have(mode, AUGS): print("skip", mode, "(reads incomplete)"); continue
        ms = read_ms(mode, AUGS)
        rows.append(evaluate(run_config(mode, AUGS), f"TTA N=8 {mode} line-group fusion (dict before)", {"mode": mode, "augs": AUGS, "s_page": ms / 1000}))
        rows.append(evaluate(run_config(mode, AUGS, lines=False), f"TTA N=8 {mode} v1 centre-star over flattened read", {"mode": mode, "augs": AUGS}))
        rows.append(evaluate(run_config(mode, AUGS, dict_after=True), f"TTA N=8 {mode} line-group (dict after)", {"mode": mode, "augs": AUGS, "s_page": ms / 1000}))
        rows.append(evaluate(run_config(mode, AUGS, dict_pass=False), f"TTA N=8 {mode} line-group (no dict)", {"mode": mode, "augs": AUGS}))
        for lines in (False, True):  # acceptance threshold sweep: recall vs invented trade-off
            for t in range(1, 9):
                rows.append(evaluate(run_config(mode, AUGS, lines=lines, min_votes=t), f"TTA N=8 {mode} {'line-group' if lines else 'v1 centre-star'} keep if >= {t}/8", {"mode": mode, "augs": AUGS, "min_votes": t}))
        for a in AUGS:  # single augmented reads + dict, for reference
            rows.append(evaluate(run_config(mode, [a]), f"single {a} {mode} +dict", {"mode": mode, "augs": [a], "s_page": read_ms(mode, [a]) / 1000}))
        for a in AUGS:  # leave-one-aug-out
            sub = [x for x in AUGS if x != a]
            rows.append(evaluate(run_config(mode, sub), f"TTA N=7 {mode} without {a}", {"mode": mode, "augs": sub}))
        for sub in (["l2", "l3", "l4"], ["l2", "pad", "blur"], ["l2", "pad", "blur", "l3", "l4"], ["l2", "shiftp", "shiftm", "warp"], ["l2", "l3", "l4", "pad", "blur"]):
            rows.append(evaluate(run_config(mode, sub), f"TTA N={len(sub)} {mode} {'+'.join(sub)}", {"mode": mode, "augs": sub}))
    for r in rows:
        a = r["auroc"]
        print(f"{r['name']:<52} recall {r['recall']:.1%} dia {r['dia']} prec {r['precision']:.1%} inv {r['invented']} CER {r['cer']:.1%} "
              f"wrong {r['n_wrong']}/{r['n_words']} AUROC H {fmt(a['entropy'])} xr {fmt(a['xreader_support'])} H+xr {fmt(a['entropy+xreader'])}")
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    import viewer
    (OUT / "viewer.html").write_text(viewer.html(rows, OUT, AUGS, BEST), encoding="utf-8")
    print("wrote", OUT / "viewer.html")


def fmt(x): return "-" if x is None else f"{x:.3f}"


# ---------------------------------------------------------------- whole issue (for 008)
def cmd_issue(src, mode="page", augs=None):
    """Best config over every page of one issue: N reads of each page, fused, with per-word entropy and line breaks of the pivot
    read kept as unit order. Writes OUT/issue/reads.json = {page: {"text", "words": [[w, entropy, p_winner]]}}."""
    import cv2
    augs = augs or AUGS
    d = OUT / "issue"; (d / "imgs").mkdir(parents=True, exist_ok=True)
    res = json.loads((d / "reads.json").read_text(encoding="utf-8")) if (d / "reads.json").exists() else {}
    pages = sorted(p for p in Path(src).iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
    for p in pages:
        if p.stem in res: continue
        raw = cv2.imread(str(p))
        reads, ms = [], 0.0
        for a in augs:
            cache = d / "reads" / a / (p.stem + ".json"); cache.parent.mkdir(parents=True, exist_ok=True)
            if not cache.exists():
                png = d / "imgs" / f"{p.stem}_{a}.png"
                cv2.imwrite(str(png), augment(raw, a))
                t = time.perf_counter()
                try: text, err = bake.clean(bake.ollama_read(MODEL, png, bake.PROMPT_PAGE, 16384, num_predict=2048)), None
                except Exception as e: text, err = "", repr(e)[:300]
                cache.write_text(json.dumps({"text": text, "ms": (time.perf_counter() - t) * 1000, "err": err}, ensure_ascii=False, indent=1), encoding="utf-8")
                png.unlink()
            j = json.loads(cache.read_text(encoding="utf-8")); ms += j["ms"]
            t = correct.fix_text(j["text"], fixw)
            reads.append([w for w in (bake.words([l]) for l in t.splitlines()) if w])
        global MIN_VOTES
        MIN_VOTES = 2  # best 007a config: centre-star over the flattened page, keep a reading >= 2 of 8 reads have
        rs = drop_degenerate(reads)
        f = fuse([[w for l in r for w in l] for r in rs], [[k for k, l in enumerate(r) for _ in l] for r in rs]) if any(rs) else []
        lines = {}
        for w, *_, ln in f: lines.setdefault(ln, []).append(w)
        res[p.stem] = {"src": p.name, "size": [raw.shape[1], raw.shape[0]], "augs": augs, "ms": ms, "config": "centre-star, keep >= 2/8, dict before",
                       "text": "\n".join(" ".join(v) for _, v in sorted(lines.items())),
                       "words": [[w, round(h, 4), round(pw, 3), s, ln] for w, h, pw, s, ln in f]}
        (d / "reads.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{p.stem} {ms/1000:.0f}s {len(f)} words, {sum(h == 0 for _, h, *_ in f)} unanimous | {res[p.stem]['text'][:80]!r}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    _selftest()
    a = sys.argv[1:]
    mode = bake.opt(a, "mode", "page")
    if a[0] == "aug": cmd_aug(mode)
    elif a[0] == "read": cmd_read(mode, bake.opt(a, "ids", ",".join(IDS)).split(","))
    elif a[0] == "score": cmd_score()
    elif a[0] == "issue": cmd_issue(a[1], augs=bake.opt(a, "augs", ",".join(AUGS)).split(","))
    elif a[0] == "selftest": print("selftest ok")
