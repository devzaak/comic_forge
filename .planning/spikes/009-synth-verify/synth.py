# Spike 009: synth-verify (analysis by synthesis). CPU / OpenCV only; never touches Ollama.
#   python synth.py selftest            -> template-DP and fuse-with-votes asserts
#   python synth.py lines   [round]     -> OUT/lines_<r>.pkl: printed slots of every page, reader lines (007a issue reads)
#                                          assigned to slots by template DP, glyph cells per char (round 0: font templates,
#                                          round >= 1: the bank of the previous round)
#   python synth.py bank    [round]     -> OUT/bank_<r>.pkl: 008 registration + robust mean + rank test, built ONLY from
#                                          entropy-0 words on non-GT pages (GT pages never give labels)
#   python synth.py verify              -> OUT/verify.json: on the 6 GT pages, every 007a word is re-fitted per candidate
#                                          (8 TTA readings + 005a diacritic dictionary variants), rendered from the bank at
#                                          the fitted pose, blurred by the page's estimated PSF and scored against the crop
#   python synth.py score               -> OUT/results.json: wrong-word rate, recall, diacritics, AUROC (GT used here only)
#   python synth.py viewer              -> OUT/viewer.html
import json, math, os, pickle, re, sys, time
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
S = HERE.parent
for p in ("005a-ocr-readers", "005b-segment-enhance", "007a-tta-consensus-read", "008-glyph-bank"):
    sys.path.insert(0, str(S / p))
import bake, correct  # noqa: E402
import glyphbank as gb  # noqa: E402
import tta  # noqa: E402

OUT = Path(r"C:\dev\tmp\comics\spikes\009-synth-verify"); OUT.mkdir(parents=True, exist_ok=True)
PAGES = OUT / "pages"                                       # 50 raw pages of the issue, HR_001..HR_050 (== 003a inputs)
DET = OUT / "det"                                           # PP-OCR v6m/v5 detector runs for the 44 non-GT pages
A3 = Path(r"C:\dev\tmp\comics\spikes\003a-sr-classical")
READS = Path(r"C:\dev\tmp\comics\spikes\007a-tta-consensus-read\issue\reads.json")
GT_IDS = [i for i in bake.IDS if bake.gt_lines(i)]          # HR_002 HR_003 HR_010 HR_012 HR_025 HR_049
ALL_IDS = [f"HR_{n:03d}" for n in range(1, 51)]
BANK_IDS = [i for i in ALL_IDS if i not in GT_IDS]          # labels only from these 44 pages
CAP, CW, CH, TOP = gb.CAP, gb.CW, gb.CH, gb.TOP
CS = 16                                                     # cap height in px of the template-DP strips
BAND = (-0.15, 1.10)                                        # strip rows in cap units from the cap top
HB = round((BAND[1] - BAND[0]) * CS)
TC = CW * CS // CAP // 2                                    # template centre column at CS scale


# ---------------------------------------------------------------- detector boxes and blocks
def _targets():
    t = {x["Id"]: x for x in json.loads((A3 / "inputs" / "targets.json").read_text())}
    t.update({x["Id"]: x for x in json.loads((DET / "inputs" / "targets.json").read_text())})
    return t


def line_boxes(i, T, texts=False):
    """Union of PP-OCR line boxes (raw px) over v6m+v5 on raw + 3 upscales (005a bake.line_boxes, any input dir).
    texts=True returns (box, PP-OCR text) pairs."""
    boxes = []
    srcs = ([(A3 / "inputs", 1.0)] + [(A3 / "cand" / m, T[i]["Factor"]) for m in ("linear", "cubic", "lanczos")]) if i in bake.IDS else \
           ([(DET / "inputs", 1.0)] + [(DET / "cand" / m, T[i]["Factor"]) for m in ("linear", "cubic", "lanczos")])
    for d, f in srcs:
        for model in ("v6m", "v5"):
            p = d / f"{i}.{model}.ocr.json"
            if not p.exists(): continue
            for l in json.loads(p.read_text(encoding="utf-8"))["Lines"]:
                if len(re.sub(r"\W", "", l["Text"])) < 2: continue
                xs = [q[0] / f for q in l["Box"]]; ys = [q[1] / f for q in l["Box"]]
                boxes.append(([min(xs), min(ys), max(xs), max(ys)], l["Text"]) if texts else [min(xs), min(ys), max(xs), max(ys)])
    return boxes


def text_boxes(boxes, g):
    """005b text_boxes: a box confirmed by a 2nd run (IoU > 0.5) and mostly paper."""
    paper = np.percentile(g, 95)
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
        return ix * iy / u if u > 0 else 0
    keep = []
    for k, b in enumerate(boxes):
        if sum(iou(b, o) > 0.5 for j, o in enumerate(boxes) if j != k) < 1: continue
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        roi = g[max(0, y0):y1, max(0, x0):x1]
        if roi.size and (roi > 0.75 * paper).mean() >= 0.5: keep.append(b)
    return keep


def page_blocks(i, T):
    """Blocks (balloon/caption clusters) with normalised ink and their printed line slots (block-local coords)."""
    raw = cv2.imread(str(PAGES / f"{i}.png")); g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tb = text_boxes(line_boxes(i, T), g)
    bt = line_boxes(i, T, texts=True)
    H, W = g.shape; out = {}
    for k, bx in enumerate(bake.cluster_lines(tb)):
        tbs = [b for b in tb if bx[0] <= 0.5 * (b[0] + b[2]) <= bx[2] and bx[1] <= 0.5 * (b[1] + b[3]) <= bx[3]]
        if not tbs: continue
        X0, Y0 = max(0, bx[0]), max(0, bx[1]); X1, Y1 = min(W, bx[2]), min(H, bx[3])
        if X1 - X0 < 8 or Y1 - Y0 < 8: continue
        loc = [[b[0] - X0, b[1] - Y0, b[2] - X0, b[3] - Y0] for b in tbs]
        ink = gb.ink_norm(g[Y0:Y1, X0:X1], loc).astype(np.float32)
        sl = gb.slots(loc)
        for q in sl:   # PP-OCR texts of the detector boxes on this printed line (location key only, never a label)
            q["ocr"] = sorted({norm_txt(t) for b, t in bt if abs(0.5 * (b[1] + b[3]) - Y0 - 0.5 * (q["yt"] + q["yb"])) < 0.6 * (q["yb"] - q["yt"])
                               and min(b[2] - X0, q["x1"]) - max(b[0] - X0, q["x0"]) > 0.3 * (b[2] - b[0]) and norm_txt(t)})
            L = max(map(len, q["ocr"]), default=0); q["ocr"] = [t for t in q["ocr"] if len(t) >= 0.7 * L]   # drop partial-line runs
        out[f"{i}_b{k:02d}"] = {"ink": ink, "x0": X0, "y0": Y0, "id": i, "slots": sl}
    return out


def norm_txt(t):
    import unicodedata
    t = unicodedata.normalize("NFKD", t.upper())
    return "".join(c for c in t if c.isalnum() and not unicodedata.combining(c))


# ---------------------------------------------------------------- templates
W_SPACE = 0.45
_font = {}
def font_proto(c):
    """Comic Neue Bold glyph at canvas scale, blurred like the scans (008 target_eff): round-0 template / fallback."""
    if c not in _font:
        try: _font[c] = gb.target_eff(gb.truth(c)).astype(np.float32)
        except Exception: _font[c] = np.zeros((CH, CW), np.float32)
    return _font[c]


def font_width(c):
    P = font_proto(c); xs = np.where(P[TOP:TOP + CAP].max(0) > 0.3)[0]
    return max(0.2, (xs.max() - xs.min() + 1) / CAP + 0.08) if len(xs) else gb.w0(c)


class Bank:
    """Glyph source for the DP and the renderer: bank prototype, else its base letter for accents (+ font accent), else font."""
    def __init__(self, protos=None, widths=None):
        self.p = protos or {}; self.w = widths or {}; self._t = {}
    def proto(self, c):
        if c in self.p: return self.p[c]
        return font_proto(c)
    def width(self, c):
        if c == " ": return W_SPACE
        if c in self.w and c in self.p: return self.w[c]
        b = gb.BASE.get(c)
        if b and b in self.w and b in self.p: return self.w[b]
        return font_width(c) if not self.p else gb.w0(c)
    def tmpl(self, c):
        """Template at CS scale over the BAND rows: (HB, 2*TC)."""
        if c not in self._t:
            if c == " ": self._t[c] = np.zeros((HB, 2 * TC), np.float32)
            else:
                P = self.proto(c)
                r0, r1 = int(round(TOP + BAND[0] * CAP)), int(round(TOP + BAND[1] * CAP))
                self._t[c] = cv2.resize(P[r0:r1], (2 * TC, HB), interpolation=cv2.INTER_AREA).astype(np.float32)
        return self._t[c]


def tslice(T, d):
    a = TC - d // 2
    if a >= 0 and a + d <= T.shape[1]: return np.ascontiguousarray(T[:, a:a + d])
    out = np.zeros((T.shape[0], d), np.float32)
    s0, s1 = max(0, a), min(T.shape[1], a + d)
    out[:, s0 - a:s1 - a] = T[:, s0:s1]
    return out


# ---------------------------------------------------------------- template DP
def strip(blk, s, dy=0.0, ext=0.6):
    """Cap band of one printed line at CS scale (letter ink only). Returns strip, x of its column 0 (block px), scale k."""
    ink = blk["ink"]; cap = s["yb"] - s["yt"]; k = CS / cap
    xa = s["x0"] - ext * cap; xb = s["x1"] + ext * cap
    ya = s["yt"] + (BAND[0] + dy) * cap
    X = int(round((xb - xa) * k))
    m = gb.letter_ink(ink, max(0, int(xa)), min(ink.shape[1], int(np.ceil(xb))), s["yt"], s["yb"])
    src = np.clip(ink, 0, 1.2) * m
    A = np.array([[1 / k, 0, xa], [0, 1 / k, ya]], np.float64)
    st = cv2.warpAffine(src, A, (X, HB), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if 1 / k > 1.2: st = cv2.GaussianBlur(st, (0, 0), 0.4 / k)   # mild anti-alias when the cap is above CS px
    return st.astype(np.float32), xa, k


LAM_W = 0.06   # width prior weight, in SSD units per (h * a): soft, the image decides


class Ctx:
    """One strip plus a cache of template SSD rows: sq[(char, d)][x] = SSD(strip[:, x:x+d], template slice of width d).
    The rows do not depend on the text or the scale, so every span hypothesis on this strip reuses them."""
    def __init__(self, St, bank):
        self.St, self.bank = St, bank
        self.cE = np.concatenate([[0.0], np.cumsum((St.astype(np.float64) ** 2).sum(0))])
        self.sq = {}
    def row(self, c, d):
        k = (c, d)
        if k not in self.sq:
            self.sq[k] = cv2.matchTemplate(self.St, tslice(self.bank.tmpl(c), d), cv2.TM_SQDIFF)[0].astype(np.float64)
        return self.sq[k]


def tdp(St, chars, bank, scales=(0.85, 0.92, 1.0, 1.08, 1.16), ctx=None):
    """Template DP: cells b_0 < ... < b_n over the strip; cell k holds the template of chars[k] centred, cropped to the
    cell width. Cost = SSD(strip, rendered line) over every column (blank columns outside cells count as unexplained ink)
    + a soft width prior. Returns (cuts, explained fraction 1 - SSD/ink energy, scale)."""
    ctx = ctx or Ctx(St, bank)
    h, X = St.shape
    cE = ctx.cE; tot_e = max(cE[-1], 1e-6)
    best = None
    for sc in scales:
        cost = cE.copy()                              # leading blank columns [0, x)
        args = []
        for c in chars:
            a = sc * bank.width(c) * CS
            lo, hi = (0.35, 2.6) if c == " " else (0.72, 1.32)
            new = np.full(X + 1, np.inf); arg = np.zeros(X + 1, np.int32)
            for d in range(max(1, int(lo * a)), int(hi * a) + 2):
                if d > X: break
                pr = LAM_W * h * a * ((d - a) / (0.22 * a)) ** 2
                cand = cost[:X - d + 1] + ctx.row(c, d) + pr
                seg = new[d:]
                bt = cand < seg; seg[bt] = cand[bt]; arg[d:][bt] = d
            cost = new; args.append(arg)
        fin = cost + (cE[-1] - cE)                    # trailing blank columns
        e = int(np.argmin(fin))
        if not np.isfinite(fin[e]): continue
        if best is None or fin[e] < best[0]:
            cuts = [e]
            for arg in args[::-1]: cuts.append(cuts[-1] - int(arg[cuts[-1]]))
            best = (fin[e], cuts[::-1], sc)
    if best is None: return None, -1.0, None
    ssd = render_ssd(St, chars, best[1], bank)        # plain SSD of the fit (prior removed)
    return best[1], 1 - ssd / tot_e, best[2]


def render_strip(shape, chars, cuts, bank):
    h, X = shape; R = np.zeros(shape, np.float32)
    for k, c in enumerate(chars):
        a, b = cuts[k], cuts[k + 1]
        if b > a: R[:, a:b] = tslice(bank.tmpl(c), b - a)
    return R


def render_ssd(St, chars, cuts, bank):
    return float(((St - render_strip(St.shape, chars, cuts, bank)) ** 2).sum())


_ctx = {}
def ctx_of(blk, s, dy, bank):
    k = (blk["id"], blk["x0"], blk["y0"], round(s["yt"], 3), round(s["x0"], 3), dy, id(bank))
    if k not in _ctx:
        if len(_ctx) > 4000: _ctx.clear()
        St, xa, kk = strip(blk, s, dy)
        _ctx[k] = (Ctx(St, bank), xa, kk)
    return _ctx[k]


def fit_line(blk, s, chars, bank, dys=(-0.1, 0.0, 0.1), scales=(0.85, 0.92, 1.0, 1.08, 1.16)):
    best = None
    for dy in dys:
        ctx, xa, k = ctx_of(blk, s, dy, bank)
        cuts, ex, sc = tdp(ctx.St, chars, bank, scales, ctx)
        if cuts is not None and (best is None or ex > best["ex"]):
            best = {"ex": ex, "cuts_src": [xa + c / k for c in cuts], "dy": dy, "scale": sc, "cuts": cuts}
    return best


# ---------------------------------------------------------------- reader lines and assignment
def reader_lines(words):
    """007a fused words [w, H, p, set_support, line(, cands)] -> list of lines, each a list of word indices."""
    L = {}
    for j, w in enumerate(words): L.setdefault(w[4], []).append(j)
    return [v for _, v in sorted(L.items())]


def line_chars(ws):
    return list(" ".join(ws))


EX_MIN = float(os.environ.get("EX_MIN", 0.45))       # explained fraction a slot's token span must reach to count
BLOCK_MIN = 0.35                                     # share of the block's letter ink a match must explain
MAX_SPAN = 9                                         # tokens per printed line


def slot_energy(blk, s):
    St, _, _ = strip(blk, s)
    return float((St.astype(np.float64) ** 2).sum())


OCR_MIN = 80   # rapidfuzz ratio of a reader token span (diacritics folded) to the slot's PP-OCR text


def assign_page(blocks, words, bank, log=None):
    """Locate reader words on printed lines. Reader lines are mostly whole balloons, so every contiguous token span
    (<= MAX_SPAN tokens, width-compatible) is compared, diacritics and spaces folded, with the PP-OCR detector's own
    text of each printed slot; greedy best-first 1:1 (no slot or token reused), ratio >= OCR_MIN. (A pure template-fit
    location was tried first: absolute fits of wrong text reach 0.3-0.57 explained, too close to right text.)
    Then the template DP places the glyph cells. Returns (segments, rl)."""
    from rapidfuzz import fuzz
    rl = reader_lines(words)
    cands = []
    for r, idx in enumerate(rl):
        toks = [words[j][0] for j in idx]; n = len(toks)
        for a in range(n):
            for b in range(a + 1, min(n, a + MAX_SPAN) + 1):
                t = norm_txt("".join(toks[a:b]))
                if len(t) < 2: continue
                for key, blk in blocks.items():
                    for sj, s in enumerate(blk["slots"]):
                        for o in s.get("ocr", []):
                            if not 0.6 <= len(t) / max(len(o), 1) <= 1.6: continue
                            sc = fuzz.ratio(t, o)
                            if sc >= OCR_MIN: cands.append((sc + 0.01 * len(t), r, a, b, key, sj))
    segs, used_s, used_t = [], set(), set()
    for sc, r, a, b, key, sj in sorted(cands, key=lambda x: -x[0]):
        tk = {(r, t) for t in range(a, b)}
        if (key, sj) in used_s or tk & used_t: continue
        used_s.add((key, sj)); used_t |= tk
        segs.append({"r": r, "a": a, "b": b, "widx": rl[r][a:b], "key": key, "sj": sj, "ocr_ratio": sc})
    for sg in segs:
        ws = [words[j][0] for j in sg["widx"]]
        sg["fit"] = fit_line(blocks[sg["key"]], blocks[sg["key"]]["slots"][sg["sj"]], line_chars(ws), bank)
    return segs, rl


# ---------------------------------------------------------------- whole-issue lines (step 1)
def load_bank(r):
    if r <= 0: return Bank()
    B = pickle.load(open(OUT / f"bank_{r - 1}.pkl", "rb"))
    return Bank(B["protos"], B["widths"])


def cmd_lines(a):
    r = int(a[0]) if a else 0
    T = _targets(); R = json.loads(READS.read_text(encoding="utf-8"))
    bank = load_bank(r)
    res, t0 = {}, time.perf_counter()
    for i in ALL_IDS:
        p = i[3:]
        words = R[p]["words"]
        blocks = page_blocks(i, T)
        segs, rl = assign_page(blocks, words, bank)
        res[i] = {"blocks": blocks, "segs": segs, "rl": rl, "words": words}
        n_sl = sum(len(b["slots"]) for b in blocks.values())
        nw = sum(len(sg["widx"]) for sg in segs)
        print(f"{i} slots {n_sl} reader lines {len(rl)} words {len(words)} -> segments {len(segs)} words placed {nw} "
              f"ex med {np.median([sg['fit']['ex'] for sg in segs if sg['fit']]) if segs else 0:.2f}  {time.perf_counter() - t0:.0f}s", flush=True)
    pickle.dump(res, open(OUT / f"lines_{r}.pkl", "wb"))


# ---------------------------------------------------------------- bank (step 1)
def instances(L, ids, ent_max=0.0):
    """Glyph instances of entropy-0 words on assigned lines (008 instance dicts, in block coords)."""
    inst, lines, blocks = [], [], {}
    for i in ids:
        P = L[i]
        for sg in P["segs"]:
            f, key, sj = sg["fit"], sg["key"], sg["sj"]
            if f is None: continue
            blk = P["blocks"][key]; s = blk["slots"][sj]
            blocks[key] = blk
            ws = [P["words"][j] for j in sg["widx"]]
            chars = line_chars([w[0] for w in ws])
            cap = s["yb"] - s["yt"]
            lines.append({"key": key, "id": i, "text": " ".join(w[0] for w in ws), "ex": f["ex"]})
            k = 0
            for wi, w in enumerate(ws):
                if wi: k += 1
                for c in w[0]:
                    if w[1] <= ent_max and c.isalpha():
                        xl, xr = f["cuts_src"][k], f["cuts_src"][k + 1]
                        inst.append({"label": c, "key": key, "line": len(lines) - 1, "k": k, "xc": 0.5 * (xl + xr), "w": xr - xl,
                                     "yt": s["yt"] + f["dy"] * cap, "cap": cap, "word": w[0], "id": i})
                    k += 1
    for n, it in enumerate(inst): it["n"] = n; it["M"] = gb.init_map(it)
    return inst, lines, blocks


def cmd_bank(a):
    r = int(a[0]) if a else 0
    L = pickle.load(open(OUT / f"lines_{r}.pkl", "rb"))
    inst, lines, blocks = instances(L, BANK_IDS)
    from collections import Counter
    print("instances", len(inst), "lines", len(lines), sorted(Counter(it["label"] for it in inst).items(), key=lambda x: -x[1]), flush=True)
    labels = sorted({it["label"] for it in inst})
    t0 = time.perf_counter(); rejected, hist = set(), []
    for rnd in range(3):
        keep = [it for it in inst if it["line"] not in rejected]
        for it in keep: it["M"] = gb.init_map(it)
        by = {l: [it for it in keep if it["label"] == l] for l in labels}
        protos = {l: gb.build(blocks, mem, gb.label_width(inst, l)) for l, mem in by.items() if len(mem) >= gb.MIN_N}
        rank = gb.rank_test(blocks, by, protos, inst)
        per = {}
        for it in keep:
            if it["n"] in rank: per.setdefault(it["line"], []).append(rank[it["n"]] < 3)
        top3 = {k: float(np.mean(v)) for k, v in per.items()}
        new = {k for k, v in top3.items() if v < 0.5} - rejected
        hist.append({"round": rnd, "instances": len(keep), "lines_rejected": len(new),
                     "top1": float(np.mean([x == 0 for x in rank.values()])), "top3": float(np.mean([x < 3 for x in rank.values()]))})
        print(rnd, hist[-1], f"{time.perf_counter() - t0:.0f}s", [lines[k]["text"][:30] for k in sorted(new)][:12], flush=True)
        if not new: break
        rejected |= new
    keep = [it for it in inst if it["line"] not in rejected]
    for it in keep: it["M"] = gb.init_map(it)
    by = {l: [it for it in keep if it["label"] == l] for l in labels}
    protos = {l: gb.build(blocks, mem, gb.label_width(inst, l))[0] for l, mem in by.items() if len(mem) >= gb.MIN_N}
    N = {l: len(by[l]) for l in protos}
    print(f"bank_{r} {time.perf_counter() - t0:.0f}s N", sorted(N.items(), key=lambda x: -x[1]), flush=True)
    pickle.dump({"protos": protos, "widths": {l: gb.label_width(inst, l) for l in protos}, "N": N, "hist": hist,
                 "n_inst": len(inst), "n_lines": len(lines), "rejected": len(rejected),
                 "raw_N": dict(Counter(it["label"] for it in inst)), "keep": [(it["key"], it["label"], it["M"]) for it in keep]},
                open(OUT / f"bank_{r}.pkl", "wb"))


# ---------------------------------------------------------------- 007a fusion with candidate sets (GT pages)
def fuse_votes(reads, line_ids, min_votes=2):
    """tta.fuse (centre-star NW, keep a reading >= min_votes of n reads) that also returns each kept word's candidate
    set: every non-gap reading in its alignment column (for insertions: the same slot of equally long insertions)."""
    n = len(reads)
    def f1(a, b):
        h, _, _ = bake.match(a, b)
        return 2 * len(h) / (len(a) + len(b)) if a or b else 1.0
    piv = max((k for k in range(n) if reads[k]), key=lambda k: sum(f1(reads[k], reads[j]) for j in range(n) if j != k))
    P = reads[piv]; PL = line_ids[piv]
    cols = [[w] for w in P]; gaps = [[] for _ in range(len(P) + 1)]
    for k in range(n):
        if k == piv:
            for g in range(len(P) + 1): gaps[g].append(())
            continue
        col, ins = tta.nw(P, reads[k])
        for i, w in enumerate(col): cols[i].append(w or "")
        for g in range(len(P) + 1): gaps[g].append(tuple(ins[g]))
    sets = [set(r) for r in reads]; out = []
    def emit(votes, line):
        c = {}
        for v in votes: c[v] = c.get(v, 0) + 1
        nz = [v for v in c if v]
        if not nz: return
        best = max(nz, key=lambda v: (c[v], v == votes[0]))
        if c[best] < min_votes: return
        h, p = tta.entropy(votes, n), c[best] / n
        if isinstance(best, tuple):
            for q, w in enumerate(best):
                cs = {v[q] for v in nz if isinstance(v, tuple) and len(v) == len(best)}
                out.append([w, h, p, sum(w in s for s in sets), line, sorted(cs)])
        else:
            out.append([best, h, p, sum(best in s for s in sets), line, sorted(v for v in nz)])
    for g in range(len(P) + 1):
        votes = [gaps[g][piv]] + [gaps[g][k] for k in range(n) if k != piv]
        emit(votes, PL[g - 1] if g > 0 else 0)
        if g < len(P): emit(cols[g], PL[g])
    return out


def valid_variant(v):
    return correct.freq(v) > 0 or all(d.lookup(v.lower()) or d.lookup(v.capitalize()) for d in correct.dicts())


def gt_words_007a(i):
    """The 007a chosen config (centre-star, keep >= 2/8, dict before) on GT page i, with line ids and candidates."""
    rs = tta.drop_degenerate([tta.read_words(a, i, "page", True).get("page", []) for a in tta.AUGS])
    W = fuse_votes([[w for l in r for w in l] for r in rs], [[k for k, l in enumerate(r) for _ in l] for r in rs])
    for w in W:
        cs = set(w[5])
        for c in list(cs): cs |= {v for v in correct.diacritic_variants(c) if valid_variant(v)}
        w[5] = sorted(cs)
    return W


# ---------------------------------------------------------------- rendering and scoring (step 2)
def glyph_maps(f, s, chars, dy_cap=None):
    """Canvas->block maps of each char cell of a line fit (008 init_map convention)."""
    cap = s["yb"] - s["yt"]; yt = s["yt"] + f["dy"] * cap if dy_cap is None else dy_cap
    out = []
    for k, c in enumerate(chars):
        xl, xr = f["cuts_src"][k], f["cuts_src"][k + 1]
        out.append(gb.init_map({"xc": 0.5 * (xl + xr), "yt": yt, "cap": cap}))
    return out


def render(region, glyphs, protos):
    """Predicted ink on the block-pixel grid of region (x0, y0, x1, y1): each glyph's prototype sampled at the source
    pixel centres through its canvas->block map (bilinear), combined by max."""
    x0, y0, x1, y1 = region
    uu, vv = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    pred = np.zeros(uu.shape, np.float32)
    for c, M in glyphs:
        if c == " ": continue
        Mi = cv2.invertAffineTransform(M)
        X = (Mi[0, 0] * uu + Mi[0, 1] * vv + Mi[0, 2]).astype(np.float32)
        Y = (Mi[1, 0] * uu + Mi[1, 1] * vv + Mi[1, 2]).astype(np.float32)
        g = cv2.remap(protos(c), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        pred = np.maximum(pred, g)
    return pred


def fit_mse(obs, pred):
    """Gain/offset LSQ (gain >= 0) then MSE, and the residual relative to the observed variance."""
    o = obs.ravel().astype(np.float64); q = pred.ravel().astype(np.float64)
    A = np.stack([q, np.ones_like(q)], 1)
    (a, b), *_ = np.linalg.lstsq(A, o, rcond=None)
    if a < 0: a, b = 0.0, o.mean()
    r = o - (a * q + b)
    return float((r ** 2).mean()), float(o.var() + 1e-9), float(a)


SHIFTS = [(dx, dy) for dx in (-0.3, 0, 0.3) for dy in (-0.3, 0, 0.3) if dx or dy]


def refine(obs, region, glyphs, movable, protos, passes=2):
    """Per-glyph translation refinement (source px) of the hypothesis' own glyphs by coordinate descent on the MSE."""
    G = [list(g) for g in glyphs]
    cur = fit_mse(obs, render(region, G, protos))[0]
    for _ in range(passes):
        moved = False
        for j in movable:
            if G[j][0] == " ": continue
            base = G[j][1]
            for dx, dy in SHIFTS:
                M = base.copy(); M[0, 2] += dx; M[1, 2] += dy
                G[j][1] = M
                m = fit_mse(obs, render(region, G, protos))[0]
                if m < cur - 1e-9: cur, base, moved = m, M, True
            G[j][1] = base
        if not moved: break
    return cur, G


def word_spans(chars_words):
    """Char index ranges [a, b) of each word in a line's char list."""
    spans, k = [], 0
    for wi, w in enumerate(chars_words):
        if wi: k += 1
        spans.append((k, k + len(w))); k += len(w)
    return spans


def clean_proto(P, wl):
    """Render prototype: background (neighbour-line ink averaged into the canvas) removed: minus the canvas-border
    median, clipped at 0, kept only inside the letter cell (feathered)."""
    border = np.concatenate([P[:4].ravel(), P[-4:].ravel(), P[:, :3].ravel(), P[:, -3:].ravel()])
    Q = np.clip(P - np.median(border), 0, None)
    x0, x1, y0, y1 = gb.cell(wl); m = np.zeros_like(Q); m[max(0, y0):y1, max(0, x0):x1] = 1
    return (Q * cv2.GaussianBlur(m, (0, 0), 2.0)).astype(np.float32)


def blurred(protos, sigma_src, cap, width=None):
    """Bank prototypes (cleaned) blurred by the estimated residual PSF (sigma in source px -> canvas px)."""
    cache = {}
    def get(c):
        if c not in cache:
            P = clean_proto(protos(c), width(c) if width else 0.7)
            cache[c] = cv2.GaussianBlur(P, (0, 0), sigma_src * CAP / cap) if sigma_src > 0 else P
        return cache[c]
    return get


PSF_GRID = (0.0, 0.25, 0.5, 0.75)


def verify_page(i, P, bank, log):
    """Analysis by synthesis on one GT page. For every 007a word on an assigned line: re-fit the whole line by template DP
    with the word replaced by each candidate, render the word region from bank prototypes at the fitted (and refined)
    pose, blur by the page PSF, score by fitted MSE. Returns per-word records."""
    words = P["words"]
    rec = [None] * len(words)
    # PSF estimate from this page's entropy-0 words (their own reading only; no GT)
    psf_err = {sg: [] for sg in PSF_GRID}
    jobs = []
    for li, sg in enumerate(P["segs"]):
        f, key, sj = sg["fit"], sg["key"], sg["sj"]
        if f is None: continue
        blk = P["blocks"][key]; s = blk["slots"][sj]; idx = sg["widx"]
        jobs.append((li, key, s, blk, idx))
        ws = [words[j][0] for j in idx]; chars = line_chars(ws); cap = s["yb"] - s["yt"]
        G = list(zip(chars, glyph_maps(f, s, chars)))
        for (a, b), j in zip(word_spans(ws), idx):
            if words[j][1] > 0 or b - a < 2: continue
            reg = region_of(f, s, a, b, blk)
            obs = obs_of(blk, s, reg)
            for sg in PSF_GRID:
                psf_err[sg].append(fit_mse(obs, render(reg, G, blurred(bank.proto, sg, cap, bank.width)))[0] / max(obs.var(), 1e-6))
    sig = min(PSF_GRID, key=lambda g: np.mean(psf_err[g]) if psf_err[g] else 0)
    log(f"{i} PSF sigma {sig} (rel. MSE " + ", ".join(f"{g}:{np.mean(v):.3f}" for g, v in psf_err.items() if v) + ")")
    for li, key, s, blk, idx in jobs:
        ws = [words[j][0] for j in idx]; cap = s["yb"] - s["yt"]
        prot = blurred(bank.proto, sig, cap, bank.width)
        f0 = P["segs"][li]["fit"]
        for wpos, j in enumerate(idx):
            w = words[j]; cands = list(dict.fromkeys([w[0]] + [c for c in w[5] if c]))
            fits = {}
            for c in cands:
                ws2 = ws[:wpos] + [c] + ws[wpos + 1:]
                chars = line_chars(ws2)
                f = fit_line(blk, s, chars, bank, dys=(f0["dy"],), scales=(f0["scale"],)) if c != w[0] else f0
                a, b = word_spans(ws2)[wpos]
                fits[c] = (f, chars, a, b)
            # common pixel set: union of every candidate's word span, +-0.25 cap, accent zone to below baseline
            regs = [region_of(f, s, a, b, blk) for f, chars, a, b in fits.values()]
            reg = (min(r[0] for r in regs), min(r[1] for r in regs), max(r[2] for r in regs), max(r[3] for r in regs))
            obs = obs_of(blk, s, reg)
            sc = {}
            for c, (f, chars, a, b) in fits.items():
                G = list(zip(chars, glyph_maps(f, s, chars)))
                near = [k for k, (ch, M) in enumerate(G) if reg[0] - cap <= M[0, 2] + CW / 2 * M[0, 0] <= reg[2] + cap]
                Gn = [G[k] for k in near]
                mov = [q for q, k in enumerate(near) if a <= k < b]
                m0 = fit_mse(obs, render(reg, Gn, prot))
                m1, Gr = refine(obs, reg, Gn, mov, prot)
                sc[c] = {"mse0": m0[0], "mse": m1, "var": m0[1], "line_ex": f["ex"], "img": render(reg, Gr, prot).astype(np.float16)}
            rec[j] = {"line": li, "key": key, "region": reg, "scores": sc, "psf": sig, "cands": cands, "obs": obs.astype(np.float16)}
    return rec


def obs_of(blk, s, reg):
    """Observed ink of the region, clipped to [0, 1.2], with balloon outline / art components set to paper."""
    m = gb.letter_ink(blk["ink"], reg[0], reg[2], s["yt"], s["yb"])
    return (np.clip(blk["ink"], 0, 1.2) * m)[reg[1]:reg[3], reg[0]:reg[2]].astype(np.float32)


def region_of(f, s, a, b, blk):
    cap = s["yb"] - s["yt"]; H, W = blk["ink"].shape
    xl, xr = f["cuts_src"][a], f["cuts_src"][b]
    yt = s["yt"] + f["dy"] * cap
    return (max(0, int(np.floor(xl - 0.25 * cap))), max(0, int(np.floor(yt - 0.45 * cap))),
            min(W, int(np.ceil(xr + 0.25 * cap))), min(H, int(np.ceil(yt + 1.15 * cap))))


def cmd_verify(a):
    r = int(a[0]) if a else 1
    T = _targets(); bank = load_bank(r + 1)          # bank_<r>
    out, t0 = {}, time.perf_counter()
    logf = open(OUT / "verify.log", "a", encoding="utf-8")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
    for i in GT_IDS:
        words = gt_words_007a(i)
        blocks = page_blocks(i, T)
        segs, rl = assign_page(blocks, words, bank)
        P = {"words": words, "blocks": blocks, "segs": segs, "rl": rl}
        log(f"{i} words {len(words)} reader lines {len(rl)} segments {len(segs)} ({sum(len(sg['widx']) for sg in segs)} words placed)")
        rec = verify_page(i, P, bank, log)
        out[i] = {"words": words, "rec": rec, "segs": segs, "rl": rl, "blocks": blocks}
        log(f"{i} done {time.perf_counter() - t0:.0f}s")
    pickle.dump(out, open(OUT / "verify.pkl", "wb"))


# ---------------------------------------------------------------- scoring (GT used only here)
def choose(w, rec, tau, only_uncertain=True, key="mse"):
    """Final word: the fused word unless a candidate's fitted MSE is lower by more than tau (log ratio)."""
    if rec is None or (only_uncertain and w[1] == 0): return w[0]
    sc = rec["scores"]; f = sc[w[0]][key]
    c = min(sc, key=lambda x: sc[x][key])
    return c if math.log(f / max(sc[c][key], 1e-12)) > tau else w[0]


def cmd_score(a):
    V = pickle.load(open(OUT / "verify.pkl", "rb"))
    rows = []
    def evaluate(name, pick, extra=None):
        per, allw = {}, []
        for i in GT_IDS:
            ws = []
            for w, rec in zip(V[i]["words"], V[i]["rec"]):
                o = pick(w, rec)
                if o: ws.append(o)
            per[i] = tta.page_score(ws, i)
            lab = tta.label(ws, bake.gt_lines(i))
            allw += lab
        r = {"name": name, **tta.agg(per), "n_words": len(allw), "n_wrong": int(sum(allw)), **(extra or {})}
        r["wrong_rate"] = r["n_wrong"] / max(r["n_words"], 1)
        rows.append(r)
        print(f"{name:<58} recall {r['recall']:.1%} dia {r['dia']} wrong {r['n_wrong']}/{r['n_words']} = {r['wrong_rate']:.1%} "
              f"prec {r['precision']:.1%} inv {r['invented']} CER {r['cer']:.1%}", flush=True)
        return r
    evaluate("007a fused (keep >= 2/8), no verify", lambda w, rec: w[0])
    for tau in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        evaluate(f"synth-verify, entropy>0 words, tau {tau}", lambda w, rec, t=tau: choose(w, rec, t), {"tau": tau})
    evaluate("synth-verify, all words, tau 0.1", lambda w, rec: choose(w, rec, 0.1, False))
    evaluate("synth-verify, no pose refinement, tau 0.1", lambda w, rec: choose(w, rec, 0.1, key="mse0"))
    # Oracle: the GT word is in the candidate set (upper bound of any chooser)
    def oracle(w, rec, i=[None]):
        return w[0]
    gtsets = {i: set(bake.words(bake.gt_lines(i))) for i in GT_IDS}
    ora = {"cands_with_gt": 0, "fused_wrong": 0, "fused_wrong_gt_in_cands": 0, "located": 0, "words": 0}
    sig = []   # verifier signals per output word of the main config
    for i in GT_IDS:
        lab = tta.label([w[0] for w in V[i]["words"]], bake.gt_lines(i))
        for w, rec, y in zip(V[i]["words"], V[i]["rec"], lab):
            ora["words"] += 1; ora["located"] += rec is not None
            ora["fused_wrong"] += y
            if y and any(c in gtsets[i] for c in ([w[0]] + w[5])): ora["fused_wrong_gt_in_cands"] += 1
    # AUROC: is the 007a fused word wrong? signals on located words
    lab_all, H, fitbad, margin, comb = [], [], [], [], []
    for i in GT_IDS:
        lab = tta.label([w[0] for w in V[i]["words"]], bake.gt_lines(i))
        for w, rec, y in zip(V[i]["words"], V[i]["rec"], lab):
            if rec is None: continue
            sc = rec["scores"]; f = sc[w[0]]
            alts = [v["mse"] for c, v in sc.items() if c != w[0]]
            lab_all.append(y); H.append(w[1])
            fitbad.append(f["mse"] / f["var"])
            margin.append(math.log(f["mse"] / min(alts)) if alts else -1.0)   # > 0: some other candidate fits better
    def z(x): x = np.array(x, float); return (x - x.mean()) / (x.std() + 1e-9)
    def rk(x): return np.argsort(np.argsort(np.array(x, float))) / max(len(x) - 1, 1)
    au = {"n": len(lab_all), "n_wrong": int(sum(lab_all)),
          "entropy": tta.auroc(H, lab_all), "synth_fit (mse/var)": tta.auroc(fitbad, lab_all),
          "synth_margin (best alt vs fused)": tta.auroc(margin, lab_all),
          "entropy + fit (rank mean)": tta.auroc(list(rk(H) + rk(fitbad)), lab_all),
          "entropy + margin (rank mean)": tta.auroc(list(rk(H) + rk(margin)), lab_all),
          "entropy + fit + margin (rank mean)": tta.auroc(list(rk(H) + rk(fitbad) + rk(margin)), lab_all)}
    print("oracle", ora); print("AUROC", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in au.items()})
    curve = {k: tta.catch_curve(list(s), lab_all) for k, s in (("entropy", H), ("synth_fit", fitbad), ("entropy+fit", rk(H) + rk(fitbad)))}
    json.dump({"rows": rows, "oracle": ora, "auroc": au, "curve": curve}, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- viewer
def cmd_viewer(a):
    import base64, html as H
    def png(x, k=6):
        im = np.clip(255 * (1 - np.clip(np.asarray(x, np.float32), 0, 1)), 0, 255).astype(np.uint8)
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", im)[1]).decode()
    def norm(x): x = np.asarray(x, np.float32); return x / max(np.percentile(x, 99.5), 1e-3)
    V = pickle.load(open(OUT / "verify.pkl", "rb")); Rz = json.load(open(OUT / "results.json", encoding="utf-8"))
    banks = [pickle.load(open(p, "rb")) for p in sorted(OUT.glob("bank_*.pkl"))]
    gts = {i: set(bake.words(bake.gt_lines(i))) for i in GT_IDS}
    o = ["<!doctype html><meta charset=utf-8><title>009 synth-verify</title><style>body{font:13px system-ui;margin:16px;background:#f4f4f4}"
         "table{border-collapse:collapse;background:#fff}td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}td:first-child{text-align:left}"
         ".c{display:inline-block;vertical-align:top;background:#fff;margin:3px;padding:5px;border:1px solid #ccc}img{image-rendering:pixelated;display:block;margin:2px 0}"
         ".ok{color:#070}.bad{color:#c00}</style><h1>Spike 009: synth-verify (analysis by synthesis over 007a candidates)</h1>"]
    o.append("<h2>Results on the 6 GT pages</h2><table><tr><th>config</th><th>recall</th><th>dia</th><th>wrong / output</th><th>wrong rate</th><th>precision</th><th>invented</th><th>CER</th></tr>")
    for r in Rz["rows"]:
        o.append(f"<tr><td>{H.escape(r['name'])}</td><td>{r['recall']:.1%}</td><td>{r['dia']}</td><td>{r['n_wrong']}/{r['n_words']}</td><td>{r['wrong_rate']:.1%}</td><td>{r['precision']:.1%}</td><td>{r['invented']}</td><td>{r['cer']:.1%}</td></tr>")
    o.append("</table><h2>Verifier AUROC (is the 007a word wrong?)</h2><table>" + "".join(f"<tr><td>{H.escape(k)}</td><td>{v if not isinstance(v, float) else f'{v:.3f}'}</td></tr>" for k, v in Rz["auroc"].items()) + "</table>")
    o.append(f"<p>Oracle: {H.escape(json.dumps(Rz['oracle']))}</p><h2>Glyph bank (non-GT pages only, entropy-0 words)</h2><table><tr><th>round</th>" + "".join(f"<th>{c}</th>" for c in "AEIOSŠCČĆZŽDĐ") + "<th>letters</th><th>instances kept</th></tr>")
    for r, B in enumerate(banks):
        o.append(f"<tr><td>{r}</td>" + "".join(f"<td>{B['N'].get(c, 0)}</td>" for c in "AEIOSŠCČĆZŽDĐ") + f"<td>{len(B['N'])}</td><td>{sum(B['N'].values())}</td></tr>")
    o.append("</table><div class=c>")
    B = banks[-1]
    for c in "SŠCČĆZŽDĐAEN":
        if c in B["protos"]: o.append(f"<span style='display:inline-block'>{c} N={B['N'][c]}<img src='{png(norm(B['protos'][c]), 2)}'></span>")
    o.append("</div><h2>Words where the verifier disagrees with 007a, or 007a is wrong</h2><p>Each card: observed crop (6x, nearest), then the render of the 007a word and of the verifier's best candidate. Green = in page GT.</p>")
    for i in GT_IDS:
        o.append(f"<h3>{i}</h3>")
        lab = tta.label([w[0] for w in V[i]["words"]], bake.gt_lines(i))
        for w, rec, y in zip(V[i]["words"], V[i]["rec"], lab):
            if rec is None: continue
            sc = rec["scores"]; best = min(sc, key=lambda c: sc[c]["mse"])
            if best == w[0] and not y: continue
            def tag(c): return f"<span class={'ok' if c in gts[i] else 'bad'}>{H.escape(c)}</span>"
            o.append(f"<div class=c>H={w[1]:.2f} 007a {tag(w[0])} → best {tag(best)}<img src='{png(norm(rec['obs']))}'>"
                     f"{tag(w[0])} mse {sc[w[0]]['mse']:.4f}<img src='{png(norm(sc[w[0]]['img']))}'>"
                     + (f"{tag(best)} mse {sc[best]['mse']:.4f}<img src='{png(norm(sc[best]['img']))}'>" if best != w[0] else "")
                     + f"<small>{H.escape(' '.join(rec['cands'][:10]))}</small></div>")
    (OUT / "viewer.html").write_text("\n".join(o), encoding="utf-8")
    print("viewer", OUT / "viewer.html")


# ---------------------------------------------------------------- self-test
def _selftest():
    # Template DP recovers the cells of a synthetic line rendered from its own templates.
    b = Bank()
    chars = list("ABA CA")
    cuts_true = [5]
    for c in chars: cuts_true.append(cuts_true[-1] + int(round(b.width(c) * CS)))
    St = np.zeros((HB, cuts_true[-1] + 6), np.float32)
    St += render_strip(St.shape, chars, cuts_true, b)
    cuts, ex, sc = tdp(St, chars, b, scales=(1.0,))
    assert ex > 0.97 and max(abs(x - y) for x, y in zip(cuts, cuts_true)) <= 1, (cuts, cuts_true, ex)
    _, ex2, _ = tdp(St, list("MMWMW"), b, scales=(1.0,))
    assert ex2 < ex - 0.2, (ex, ex2)
    # fuse_votes reproduces tta.fuse words with MIN_VOTES = 2
    r = [["A", "BB", "CCC"], ["A", "BB", "CCC"], ["A", "XB", "CCC", "D"], ["A", "CCC"]]
    tta.MIN_VOTES = 2
    assert [w[0] for w in fuse_votes(r, [[0] * len(x) for x in r])] == [w for w, *_ in tta.fuse(r)]
    fv = fuse_votes(r, [[0] * len(x) for x in r])
    assert fv[1][5] == ["BB", "XB"], fv
    # render + fit: a glyph rendered at its own pose fits better than a different letter
    P = {"A": font_proto("A"), "V": font_proto("V")}
    M = gb.init_map({"xc": 10, "yt": 4, "cap": 8})
    obs = render((0, 0, 20, 16), [("A", M)], P.get)
    assert fit_mse(obs, render((0, 0, 20, 16), [("A", M)], P.get))[0] < fit_mse(obs, render((0, 0, 20, 16), [("V", M)], P.get))[0]
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "selftest": _selftest()
    else: globals()[f"cmd_{cmd}"](sys.argv[2:])
