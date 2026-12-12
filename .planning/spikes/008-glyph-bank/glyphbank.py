# Spike 008: per-issue glyph bank. CPU / OpenCV only (the GPU is busy with 005a run_big.sh; never touch Ollama).
#   python glyphbank.py segment   -> OUT/inst.pkl: glyph instances (label, block ink image, canvas->source affine)
#                                    from 005c cached 3-reader balloon reads (support >= MIN_SUP words) and 005b text boxes
#   python glyphbank.py bank      -> OUT/bank.pkl: per letter, sub-pixel registered (ECC) and robust-fused prototypes
#                                    (two fusions: robust mean of Lanczos-resampled instances, and shift-and-add splat)
#   python glyphbank.py loo       -> OUT/loo.json: leave-one-out prototype vs single other instance, PSNR/IoU at source
#                                    scale; diacritic-pair classification (C/Č/Ć, S/Š, Z/Ž, D/Đ); caron SNR
#   python glyphbank.py synth     -> OUT/synth.json: same fusion on synthetic degraded font glyphs with known HR truth
#   python glyphbank.py viewer    -> OUT/viewer.html (prototypes per letter, instances, words from prototypes)
import json, os, pickle, re, sys, time
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "005a-ocr-readers")); sys.path.insert(0, str(HERE.parent / "005b-segment-enhance"))
import bake, enhance  # noqa: E402

OUT = Path(r"C:\dev\tmp\comics\spikes\008-glyph-bank"); OUT.mkdir(parents=True, exist_ok=True)
A5C = Path(r"C:\dev\tmp\comics\spikes\005c-relettering")
TARGETS = {t["Id"]: t for t in enhance.TARGETS}
IDS = bake.IDS
MIN_SUP = int(os.environ.get("MIN_SUP", 2))   # a word's letters become labelled instances if >= MIN_SUP of 3 readers agree
CAP = 40                                      # canvas cap height in px (about 5x the ~8 px source cap)
CW, CH = int(1.5 * CAP), int(2.1 * CAP)       # canvas; cap top at TOP, baseline at TOP + CAP
TOP = int(0.7 * CAP)
U = 4                                         # horizontal oversampling of the line profile for sub-pixel cuts
L4 = cv2.INTER_LANCZOS4

# Relative advance widths (cap units) of the condensed hand-lettered caps; round 1 prior, re-estimated by EM.
W0 = {"I": 0.30, "M": 0.95, "W": 0.95, "J": 0.55, " ": 0.45, ".": 0.25, ",": 0.25, "!": 0.28, ":": 0.25, ";": 0.25,
      "?": 0.6, "-": 0.5, "…": 0.8, "»": 0.6, "«": 0.6, '"': 0.4, "'": 0.2, "1": 0.4}
def w0(c): return W0.get(c, 0.68)
BASE = {"Š": "S", "Č": "C", "Ć": "C", "Ž": "Z", "Đ": "D"}


def ink_norm(g, tbs):
    """Ink in paper units: 0 = paper, 1 = lettering ink. Paper = 90th pct of the block, ink = 2nd pct inside text boxes.
    Not clipped: fusion needs the symmetric noise."""
    paper = np.percentile(g, 90)
    vals = np.concatenate([g[int(b[1]):int(np.ceil(b[3])), int(b[0]):int(np.ceil(b[2]))].ravel() for b in tbs])
    ink = np.percentile(vals, 2)
    return (paper - g) / max(paper - ink, 1.0)


def slots(tbs):
    """Printed lines of one balloon block from the union of detector line boxes (005c bands(), float version):
    boxes that overlap vertically and touch horizontally are one line; y from the median box (robust over 8 runs).
    Detector boxes enclose the caps with ~15% margin (005c calibration): baseline = Y1 - 0.17h, cap = 0.62h."""
    mh = np.median([b[3] - b[1] for b in tbs])
    tbs = [b for b in tbs if b[3] - b[1] <= 1.3 * mh]
    n = len(tbs); par = list(range(n))
    def fd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            A, B = tbs[i], tbs[j]
            h = min(A[3] - A[1], B[3] - B[1])
            if min(A[3], B[3]) - max(A[1], B[1]) > 0.6 * h and max(A[0], B[0]) - min(A[2], B[2]) < 1.0 * h: par[fd(i)] = fd(j)
    g = {}
    for i, b in enumerate(tbs): g.setdefault(fd(i), []).append(b)
    out = []
    for bs in g.values():
        Y0, Y1 = float(np.median([b[1] for b in bs])), float(np.median([b[3] for b in bs]))
        h = Y1 - Y0; yb = Y1 - 0.17 * h
        out.append({"x0": min(b[0] for b in bs), "x1": max(b[2] for b in bs), "yt": yb - 0.62 * h, "yb": yb})
    if out:
        mc = np.median([s["yb"] - s["yt"] for s in out]); out = [s for s in out if s["yb"] - s["yt"] >= 0.6 * mc]
    out.sort(key=lambda s: (s["yt"], s["x0"]))
    # Two balloons side by side in one block: same y, far apart -> order is ambiguous for the reader text; flag it.
    for a, b in zip(out, out[1:]):
        if abs(a["yt"] - b["yt"]) < 0.5 * (a["yb"] - a["yt"]): a["side"] = b["side"] = True
    return out


def dp_cuts(prof, chars, widths, L, R):
    """Forced alignment of a line string to its ink column profile (U-oversampled). Cuts b_0..b_n minimise
    sum((width_k - s*w_k) / (0.3 s w_k + U))^2 + LAM * ink at each cut + LAM_S * ink inside spaces; s searched."""
    n = len(chars); C = len(prof); pm = max(prof.max(), 1e-6); p = prof / pm
    cs = np.concatenate([[0], np.cumsum(p)])
    LAM, LAM_S = 4.0, 6.0
    best = None
    s0 = (R - L) / sum(widths)
    for s in s0 * np.linspace(0.9, 1.1, 9):
        INF = 1e18
        cost = np.full(C, INF); arg = np.zeros((n + 1, C), np.int32)
        lo, hi = max(0, L - 2 * U), min(C - 1, L + U)
        cost[lo:hi + 1] = LAM * p[lo:hi + 1]
        for k in range(n):
            ew = s * widths[k]; sd = 0.3 * ew + U
            dmin, dmax = max(1, int(ew - 3 * sd)), min(C - 1, int(ew + 3 * sd) + 1)
            new = np.full(C, INF); na = np.zeros(C, np.int32)
            for d in range(dmin, dmax + 1):
                prev = np.full(C, INF); prev[d:] = cost[:C - d]
                c = prev + ((d - ew) / sd) ** 2
                if chars[k] == " ":
                    idx = np.arange(d, C); c[d:] += LAM_S * (cs[idx] - cs[idx - d]) / d
                c[:d] = INF
                better = c < new; new[better] = c[better]; na[better] = (np.arange(C) - d)[better]
            new += LAM * p
            cost = new; arg[k + 1] = na
        lo, hi = max(0, R - U), min(C - 1, R + 2 * U)
        e = lo + int(np.argmin(cost[lo:hi + 1]))
        if best is None or cost[e] < best[0]:
            cuts = [e]
            for k in range(n, 0, -1): cuts.append(int(arg[k][cuts[-1]]))
            best = (cost[e], cuts[::-1], s)
    return best[1], best[0] / n


def letter_ink(ink, xa, xb, yt, yb):
    """Mask (0/1) that removes non-letter ink around a line: dark components taller than 1.5 cap or wider than
    3 cap (balloon outline, panel border, solid art) in a window from the cap top - 0.8 cap to the baseline + 0.5 cap."""
    cap = yb - yt
    m = np.ones(ink.shape, np.float32)
    ya, yb2 = max(0, int(yt - 0.8 * cap)), min(ink.shape[0], int(np.ceil(yb + 0.5 * cap)))
    win = (ink[ya:yb2, xa:xb] > 0.45).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
    for c in range(1, n):
        if st[c, cv2.CC_STAT_HEIGHT] > 1.5 * cap or st[c, cv2.CC_STAT_WIDTH] > 3 * cap:
            m[ya:yb2, xa:xb][cv2.dilate((lab == c).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    return m


def resplit(tl, sl, widths):
    """Reader line breaks differ from the print: re-split the tokens into len(sl) contiguous lines whose expected
    widths match the printed line widths (DP on log ratio). None if no split fits within 25%."""
    toks = " ".join(tl).split(); n, m = len(toks), len(sl)
    if m > n: return None
    tw = [sum(widths.get(c, w0(c)) for c in t) for t in toks]; sp = w0(" ")
    sw = [(s["x1"] - s["x0"]) / (s["yb"] - s["yt"]) for s in sl]
    def gw(a, b): return sum(tw[a:b]) + sp * (b - a - 1)
    INF = 1e9; best = {(0, 0): (0.0, None)}
    for j in range(m):
        for a in range(n):
            if (a, j) not in best: continue
            for b in range(a + 1, n + 1):
                c = best[(a, j)][0] + np.log(gw(a, b) / sw[j]) ** 2
                if c < best.get((b, j + 1), (INF,))[0]: best[(b, j + 1)] = (c, a)
    if (n, m) not in best: return None
    cuts = [n]; j = m
    while j: cuts.append(best[(cuts[-1], j)][1]); j -= 1
    cuts = cuts[::-1]
    r = [np.log(gw(cuts[j], cuts[j + 1]) / sw[j]) for j in range(m)]
    if max(r) - min(r) > 0.5: return None
    return [" ".join(toks[cuts[j]:cuts[j + 1]]) for j in range(m)]


def words_with_support(text, support):
    """Map the reader text's tokens (in order) to the per-word support of 005c (support skips punctuation-only tokens)."""
    sup = list(support); out = []
    for tok in text.split():
        core = re.sub(r"[^\w]", "", tok)
        s = 0
        if core and sup and sup[0][0] == core: s = sup.pop(0)[1]
        out.append((tok, s))
    return out


def cmd_segment(_):
    reads = json.loads((A5C / "reads.json").read_text(encoding="utf-8"))
    widths = dict(W0)
    if (OUT / "widths.json").exists(): widths.update(json.loads((OUT / "widths.json").read_text(encoding="utf-8")))
    inst, blocks, lines, stats = [], {}, [], {"balloons": 0, "used": 0, "skip": {}}
    def skip(why): stats["skip"][why] = stats["skip"].get(why, 0) + 1
    for i in IDS:
        t = TARGETS[i]; raw = cv2.imread(str(bake.INP / f"{i}.png"))
        g_page = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
        tb_src = enhance.text_boxes(t, raw)
        for key, r in sorted((k, r) for k, r in reads.items() if r["id"] == i):
            stats["balloons"] += 1
            bx = r["box"]
            tbs = [b for b in tb_src if min(b[2], bx[2]) - max(b[0], bx[0]) > 0.5 * (b[2] - b[0])
                   and min(b[3], bx[3]) - max(b[1], bx[1]) > 0.5 * (b[3] - b[1])]
            if not tbs or not r["text"].strip() or (r["agree"] or 0) < 0.5: skip("005c gate"); continue
            sl = slots(tbs)
            tl = [l.strip() for l in r["text"].splitlines() if l.strip()]
            if len(sl) != len(tl):
                tl = resplit(tl, sl, widths)
                if tl is None: skip("reader lines != printed lines"); continue
                stats["resplit"] = stats.get("resplit", 0) + 1
            if any(s.get("side") for s in sl): skip("side-by-side balloons"); continue
            stats["used"] += 1
            H, W = g_page.shape
            m = 6
            X0, Y0 = max(0, int(bx[0]) - m), max(0, int(bx[1]) - m); X1, Y1 = min(W, int(bx[2]) + m), min(H, int(bx[3]) + m)
            g = g_page[Y0:Y1, X0:X1]
            ink = ink_norm(g, [[b[0] - X0, b[1] - Y0, b[2] - X0, b[3] - Y0] for b in tbs]).astype(np.float32)
            blocks[key] = {"ink": ink, "x0": X0, "y0": Y0, "id": i}
            ws = words_with_support(r["text"].replace("\n", " "), r["support"])
            wi = 0
            for li, (s, txt) in enumerate(zip(sl, tl)):
                toks = txt.split(); lw = ws[wi:wi + len(toks)]; wi += len(toks)
                chars, lab, word_of = [], [], []
                for k, (tok, sp) in enumerate(lw):
                    if k: chars.append(" "); lab.append(False); word_of.append(-1)
                    core = re.sub(r"[^\w]", "", tok)
                    for c in tok:
                        chars.append(c); lab.append(sp >= MIN_SUP and c.isalpha() and c in core); word_of.append(k)
                cap = s["yb"] - s["yt"]
                # Line strip: x over the slot +-0.6 cap, y over the cap band (profile only; carons excluded on purpose)
                xa = max(0, int(s["x0"] - X0 - 0.6 * cap)); xb = min(ink.shape[1], int(np.ceil(s["x1"] - X0 + 0.6 * cap)))
                ya = max(0, int(round(s["yt"] - Y0))); yb = min(ink.shape[0], int(round(s["yb"] - Y0)) + 1)
                strip = np.clip(ink[ya:yb, xa:xb], 0, None) * letter_ink(ink, xa, xb, s["yt"] - Y0, s["yb"] - Y0)[ya:yb, xa:xb]
                if strip.size == 0 or len(chars) == 0 or strip.max() <= 0: skip("empty strip"); continue
                prof = cv2.resize(strip, (strip.shape[1] * U, strip.shape[0]), interpolation=cv2.INTER_LINEAR).sum(0)
                lo_, hi_ = U * max(0, s["x0"] - X0 - 0.25 * cap - xa), U * (s["x1"] - X0 + 0.25 * cap - xa)
                on = [x for x in np.where(prof > 0.15 * prof.max())[0] if lo_ <= x <= hi_]
                if not on: skip("empty strip"); continue
                L, R = int(on[0]), int(on[-1])
                wv = [widths.get(c, widths.get(BASE.get(c), w0(c))) * cap * U for c in chars]
                cuts, cpc = dp_cuts(prof, chars, wv, L, R)
                line = {"key": key, "li": li, "text": txt, "chars": chars, "cap": cap, "yt": s["yt"] - Y0, "yb": s["yb"] - Y0,
                        "cuts": [xa + c / U for c in cuts], "cost": cpc, "words": [w for w, _ in lw], "sup": [p for _, p in lw]}
                lines.append(line)
                for k, c in enumerate(chars):
                    if not lab[k]: continue
                    xl, xr = line["cuts"][k], line["cuts"][k + 1]
                    inst.append({"label": c, "key": key, "line": len(lines) - 1, "k": k, "xc": 0.5 * (xl + xr), "w": xr - xl,
                                 "yt": line["yt"], "cap": cap, "word": line["words"][word_of[k]], "id": i})
    for n, it in enumerate(inst):
        it["n"] = n
        it["M"] = init_map(it)
    pickle.dump({"inst": inst, "blocks": blocks, "lines": lines, "stats": stats}, open(OUT / "inst.pkl", "wb"))
    from collections import Counter
    c = Counter(it["label"] for it in inst)
    print(json.dumps(stats), len(lines), "lines", len(inst), "instances")
    print(sorted(c.items(), key=lambda x: -x[1]))
    # EM width re-estimate (median measured width / cap) for well-populated labels
    est = {}
    for lab_, n in c.items():
        # shortcut: only well-populated labels move off the prior (small-N medians drift run to run)
        if n >= 12: est[lab_] = float(np.median([it["w"] / it["cap"] for it in inst if it["label"] == lab_]))
    (OUT / "widths.json").write_text(json.dumps(est, ensure_ascii=False, indent=1), encoding="utf-8")
    print("widths", {k: round(v, 2) for k, v in sorted(est.items())})


def init_map(it):
    """Canvas -> block-source affine (2x3): canvas x = CW/2 at the cut-cell centre, y = TOP at cap top, CAP = cap."""
    k = CAP / it["cap"]
    return np.array([[1 / k, 0, it["xc"] - (CW / 2) / k], [0, 1 / k, it["yt"] - TOP / k]], np.float64)


# ---------------------------------------------------------------- registration and fusion
ECC_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-5)
YA, YB = int(TOP - 0.65 * CAP), int(TOP + 1.25 * CAP)   # canvas rows of a glyph: accent zone .. below baseline


def h3(M): return np.vstack([M, [0, 0, 1]])


def canvas(blocks, it, M=None):
    """Instance resampled onto the canvas straight from the source ink (one Lanczos interpolation)."""
    return cv2.warpAffine(blocks[it["key"]]["ink"], it["M"] if M is None else M, (CW, CH),
                          flags=L4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def cell(wlab):
    """Canvas rectangle of one letter cell: label width (cap units) + 0.12 cap margin each side."""
    hw = 0.5 * wlab * CAP + 0.12 * CAP
    return int(CW / 2 - hw), int(np.ceil(CW / 2 + hw)), YA, YB


def cell_mask(wlab):
    x0, x1, y0, y1 = cell(wlab); m = np.zeros((CH, CW), np.uint8); m[y0:y1, x0:x1] = 1; return m


def register(proto, img, M, mask):
    """ECC (affine, falling back to translation) of one instance canvas to the prototype. Returns the composed
    canvas->source map and the ECC score. Affine is rejected if it scales or shears more than ~20%."""
    for motion in (cv2.MOTION_AFFINE, cv2.MOTION_TRANSLATION):
        W = np.eye(2, 3, dtype=np.float32)
        try:
            cc, W = cv2.findTransformECC(proto.astype(np.float32), img.astype(np.float32), W, motion, ECC_CRIT, mask, 3)
        except cv2.error:
            continue
        sv = np.linalg.svd(W[:, :2], compute_uv=False)
        if motion == cv2.MOTION_AFFINE and (sv.max() > 1.22 or sv.min() < 0.82): continue
        if np.abs(W[:, 2]).max() > 0.35 * CAP: continue
        return (h3(M) @ h3(W.astype(np.float64)))[:2], float(cc)
    return M, None


def robust_mean(stack, iters=4):
    """Per-pixel IRLS with Cauchy weights, scale = 1.4826 MAD (floored); starts at the median."""
    est = np.median(stack, 0)
    for _ in range(iters):
        r = stack - est
        sc = np.maximum(1.4826 * np.median(np.abs(r), 0), 0.04)
        w = 1 / (1 + (r / (2.385 * sc)) ** 2)
        est = (w * stack).sum(0) / np.maximum(w.sum(0), 1e-9)
    return est


def samples(blocks, it, M=None):
    """Source pixels of an instance as canvas positions: (x, y, value) for every source pixel that lands on the canvas."""
    M = it["M"] if M is None else M
    ink = blocks[it["key"]]["ink"]
    cs = np.array([[0, 0], [CW, 0], [0, CH], [CW, CH]], np.float64)
    src = cs @ M[:, :2].T + M[:, 2]
    u0, v0 = np.floor(src.min(0)).astype(int); u1, v1 = np.ceil(src.max(0)).astype(int)
    u0, v0 = max(u0, 0), max(v0, 0); u1, v1 = min(u1, ink.shape[1] - 1), min(v1, ink.shape[0] - 1)
    uu, vv = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
    Mi = cv2.invertAffineTransform(M)
    X = Mi[0, 0] * uu + Mi[0, 1] * vv + Mi[0, 2]; Y = Mi[1, 0] * uu + Mi[1, 1] * vv + Mi[1, 2]
    ok = (X >= 0) & (X <= CW - 1) & (Y >= 0) & (Y <= CH - 1)
    return X[ok], Y[ok], ink[vv[ok], uu[ok]], (uu[ok], vv[ok])


def bilinear(P, X, Y):
    return cv2.remap(P.astype(np.float32), X.astype(np.float32).reshape(-1, 1), Y.astype(np.float32).reshape(-1, 1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()


def splat_fuse(S, sigma, iters=3):
    """Shift-and-add: every source sample lands at its registered sub-pixel canvas position (bilinear splat), then
    normalised convolution with a Gaussian of sigma canvas px; IRLS Cauchy weights per sample against the estimate."""
    X = np.concatenate([s[0] for s in S]); Y = np.concatenate([s[1] for s in S]); V = np.concatenate([s[2] for s in S])
    w = np.ones_like(V)
    x0 = np.floor(X).astype(int); y0 = np.floor(Y).astype(int); fx = X - x0; fy = Y - y0
    x1 = np.minimum(x0 + 1, CW - 1); y1 = np.minimum(y0 + 1, CH - 1)
    est = None
    for _ in range(iters + 1):
        num = np.zeros((CH, CW)); den = np.zeros((CH, CW))
        for xx, yy, ww in ((x0, y0, (1 - fx) * (1 - fy)), (x1, y0, fx * (1 - fy)), (x0, y1, (1 - fx) * fy), (x1, y1, fx * fy)):
            np.add.at(num, (yy, xx), ww * w * V); np.add.at(den, (yy, xx), ww * w)
        num = cv2.GaussianBlur(num, (0, 0), sigma); den = cv2.GaussianBlur(den, (0, 0), sigma)
        est = (num / np.maximum(den, 1e-6)).astype(np.float32)
        r = V - bilinear(est, X, Y)
        sc = max(1.4826 * np.median(np.abs(r)), 0.04)
        w = 1 / (1 + (r / (2.385 * sc)) ** 2)
    return est


def label_width(inst, lab):
    return float(np.median([it["w"] / it["cap"] for it in inst if it["label"] == lab]))


def build(blocks, members, wlab, iters=5, verbose=False):
    """Iterative group registration: prototype = robust mean of the aligned canvases; every instance is ECC-aligned
    to it; repeat. Instance maps (it['M']) are updated in place."""
    mask = cell_mask(wlab)
    stack = np.stack([canvas(blocks, it) for it in members])
    proto = robust_mean(stack)
    for _ in range(iters):
        for it, c in zip(members, stack):
            it["M"], it["ecc"] = register(proto, c, it["M"], mask)
        stack = np.stack([canvas(blocks, it) for it in members])
        proto = robust_mean(stack)
    return proto, stack


def ncc(a, b, m):
    a = a[m > 0]; b = b[m > 0]; a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


MIN_N = 3
SPLAT_SIG = 0.2   # source px; sweep on synthetic Š: 0.15-0.25 best, 0.4+ over-smooths


def rank_test(blocks, by, protos, inst):
    """Rank (0 = best) of each instance's own label among all prototypes by NCC in the hypothesis' cell."""
    labs = list(protos); out = {}
    W = {l: label_width(inst, l) for l in labs}; masks = {l: cell_mask(W[l]) for l in labs}
    for l in labs:
        P, st = protos[l]; n = len(st)
        for it, c in zip(by[l], st):
            sc = {}
            for h in labs:
                Ph = (n * P - c) / (n - 1) if h == l else protos[h][0]
                Wt = np.eye(2, 3, dtype=np.float32)
                try: _, Wt = cv2.findTransformECC(Ph.astype(np.float32), c.astype(np.float32), Wt, cv2.MOTION_TRANSLATION, ECC_CRIT, masks[h], 3)
                except cv2.error: pass
                ali = cv2.warpAffine(c, Wt, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                sc[h] = ncc(Ph, ali, masks[h])
            it["ncc"] = sc[l]
            out[it["n"]] = sorted(sc, key=sc.get, reverse=True).index(l)
    return out


def cmd_bank(_):
    D = pickle.load(open(OUT / "inst.pkl", "rb")); inst, blocks, lines = D["inst"], D["blocks"], D["lines"]
    labels = sorted({it["label"] for it in inst})
    t0 = time.perf_counter()
    rejected_lines = set(); hist = []
    for rnd in range(2):   # verification rounds: drop lines whose instances do not match their letter's prototype
        keep = [it for it in inst if it["line"] not in rejected_lines]
        for it in keep: it["M"] = init_map(it)
        by = {l: [it for it in keep if it["label"] == l] for l in labels}
        protos = {}
        for l, mem in by.items():
            if len(mem) < MIN_N: continue
            protos[l] = build(blocks, mem, label_width(inst, l))
        # Rank test: each instance vs every letter prototype (own: leave-one-out mean), each hypothesis with its own
        # translation fit. A line whose reader text is misassigned to the printed line ranks its own labels at chance.
        rank = rank_test(blocks, by, protos, inst)
        per_line = {}
        for it in keep:
            if it["n"] in rank: per_line.setdefault(it["line"], []).append(rank[it["n"]] < 3)
        top3 = {k: float(np.mean(v)) for k, v in per_line.items()}
        new_rej = {k for k, v in top3.items() if v < 0.5}
        hist.append({"round": rnd, "instances": len(keep), "lines_rejected": sorted(new_rej - rejected_lines),
                     "top1": float(np.mean([r == 0 for r in rank.values()])), "top3": float(np.mean([r < 3 for r in rank.values()]))})
        print(rnd, len(keep), "inst; top1/top3", round(hist[-1]["top1"], 3), round(hist[-1]["top3"], 3), "reject lines",
              [(k, lines[k]["key"], lines[k]["text"], round(top3[k], 2)) for k in sorted(new_rej - rejected_lines)], flush=True)
        if not (new_rej - rejected_lines): break
        rejected_lines |= new_rej
    # Final bank from the surviving lines
    keep = [it for it in inst if it["line"] not in rejected_lines]
    for it in keep: it["M"] = init_map(it)
    by = {l: [it for it in keep if it["label"] == l] for l in labels}
    protos = {l: build(blocks, mem, label_width(inst, l)) for l, mem in by.items() if len(mem) >= MIN_N}
    keep = [it for it in keep if it["label"] in protos]
    splats = {}
    for l, (P, st) in protos.items():
        mem = by[l]
        sig = SPLAT_SIG * CAP / float(np.median([it["cap"] for it in mem]))
        splats[l] = splat_fuse([samples(blocks, it)[:3] for it in mem], sig)
    print(f"bank {time.perf_counter() - t0:.1f}s", {l: len(by[l]) for l in protos})
    pickle.dump({"inst": inst, "keep": [it["n"] for it in keep], "protos": {l: v[0] for l, v in protos.items()}, "splats": splats,
                 "rejected_lines": sorted(rejected_lines), "hist": hist, "widths": {l: label_width(inst, l) for l in labels}},
                open(OUT / "bank.pkl", "wb"))


# ---------------------------------------------------------------- leave-one-out validation
def cell_pixels(blocks, it, M, wlab):
    """Source pixels of one instance's own letter cell (incl. the accent zone): canvas positions + observed ink."""
    X, Y, V, uv = samples(blocks, it, M)
    x0, x1, y0, y1 = cell(wlab)
    ok = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    return X[ok], Y[ok], V[ok]


def fit_score(obs, pred):
    """Gain/offset least squares of pred onto obs (same for every predictor), then PSNR (0..1 ink range) and IoU at 0.5."""
    A = np.stack([pred, np.ones_like(pred)], 1)
    (a, b), *_ = np.linalg.lstsq(A, obs, rcond=None)
    if a < 0: a, b = 0.0, float(obs.mean())
    q = a * pred + b
    mse = float(np.mean((obs - q) ** 2))
    o, r = obs > 0.5, q > 0.5
    iou = float((o & r).sum() / max((o | r).sum(), 1))
    return 10 * np.log10(1 / max(mse, 1e-8)), iou, mse


GROUPS = [["C", "Č", "Ć"], ["S", "Š"], ["Z", "Ž"], ["D", "Đ"]]


def cmd_loo(_):
    D = pickle.load(open(OUT / "inst.pkl", "rb")); blocks = D["blocks"]
    B = pickle.load(open(OUT / "bank.pkl", "rb")); inst = B["inst"]; keep = set(B["keep"]); widths = B["widths"]
    by = {}
    for it in inst:
        if it["n"] in keep: by.setdefault(it["label"], []).append(it)
    strict = int(os.environ.get("STRICT", 1))
    res, rows, t0 = {}, [], time.perf_counter()
    loo_protos = {}   # (label, n) -> (lanczos-mean proto, splat proto, pose of n) for the classification test
    for l, mem in sorted(by.items(), key=lambda x: -len(x[1])):
        if len(mem) < 4: continue
        wl = widths[l]; mask = cell_mask(wl)
        stack = np.stack([canvas(blocks, it) for it in mem])
        sig = SPLAT_SIG * CAP / float(np.median([it["cap"] for it in mem]))
        S = [samples(blocks, it)[:3] for it in mem]
        per = []
        for i, it in enumerate(mem):
            idx = [j for j in range(len(mem)) if j != i]
            P = robust_mean(stack[idx])
            Ms = [mem[j]["M"] for j in idx]
            if strict:   # re-register the others to a prototype that never saw instance i, then re-fuse
                Ms = [register(P, stack[j], mem[j]["M"], mask)[0] for j in idx]
                st2 = np.stack([canvas(blocks, mem[j], M) for j, M in zip(idx, Ms)])
                P = robust_mean(st2)
                Sp = [samples(blocks, mem[j], M)[:3] for j, M in zip(idx, Ms)]
            else:
                st2 = stack[idx]; Sp = [S[j] for j in idx]
            Psp = splat_fuse(Sp, sig)
            Mi, cc = register(P, stack[i], it["M"], mask)
            X, Y, V = cell_pixels(blocks, it, Mi, wl)
            if len(V) < 10: continue
            ps_m, iou_m, _ = fit_score(V, bilinear(P, X, Y))
            ps_s, iou_s, _ = fit_score(V, bilinear(Psp, X, Y))
            singles = [fit_score(V, bilinear(c, X, Y)) for c in st2]
            sp = np.array([x[0] for x in singles]); si = np.array([x[1] for x in singles])
            per.append({"n": it["n"], "psnr_mean": ps_m, "psnr_splat": ps_s, "psnr_single": float(sp.mean()),
                        "psnr_single_best": float(sp.max()), "iou_mean": iou_m, "iou_splat": iou_s,
                        "iou_single": float(si.mean()), "iou_single_best": float(si.max())})
            if any(l in g for g in GROUPS): loo_protos[(l, it["n"])] = (P, Psp)
        if not per: continue
        agg = {k: float(np.mean([p[k] for p in per])) for k in per[0] if k != "n"}
        agg["N"] = len(mem)
        agg["win_vs_single_mean"] = float(np.mean([p["psnr_mean"] > p["psnr_single"] for p in per]))
        agg["win_vs_single_best"] = float(np.mean([p["psnr_mean"] > p["psnr_single_best"] for p in per]))
        res[l] = {"agg": agg, "per": per}
        print(f"{l} N={len(mem):3d} PSNR mean-proto {agg['psnr_mean']:.2f} splat {agg['psnr_splat']:.2f} single {agg['psnr_single']:.2f} "
              f"best-single {agg['psnr_single_best']:.2f} | IoU {agg['iou_mean']:.3f}/{agg['iou_splat']:.3f}/{agg['iou_single']:.3f}/"
              f"{agg['iou_single_best']:.3f} | wins {agg['win_vs_single_mean']:.2f}/{agg['win_vs_single_best']:.2f}  {time.perf_counter()-t0:.0f}s", flush=True)
    allp = [p for r in res.values() for p in r["per"]]
    tot = {k: float(np.mean([p[k] for p in allp])) for k in allp[0] if k != "n"}
    tot["instances"] = len(allp)
    tot["win_vs_single_mean"] = float(np.mean([p["psnr_mean"] > p["psnr_single"] for p in allp]))
    tot["win_vs_single_best"] = float(np.mean([p["psnr_mean"] > p["psnr_single_best"] for p in allp]))
    print("ALL", json.dumps({k: round(v, 3) for k, v in tot.items()}))
    cls = classify(blocks, by, widths, loo_protos)
    car = caron_snr(blocks, by, widths)
    json.dump({"labels": {l: r["agg"] for l, r in res.items()}, "all": tot, "per": {l: r["per"] for l, r in res.items()},
               "classify": cls, "caron": car, "strict": strict}, open(OUT / "loo.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def classify(blocks, by, widths, loo_protos):
    """Held-out diacritic classification inside each group (C/Č/Ć, S/Š, Z/Ž, D/Đ). For a held-out instance, every class
    hypothesis gets the class prototype built without it (its own class: the LOO prototype), a fresh pose fit
    (ECC, the analysis-by-synthesis step), and a fitted MSE over the cell. Baseline: 1-NN over single other instances
    at the pose fitted to their class prototype. Label = the readers' agreed label."""
    out = {}
    for g in GROUPS:
        cl = [c for c in g if len(by.get(c, [])) >= 3]
        if len(cl) < 2: out["/".join(g)] = {"skipped": {c: len(by.get(c, [])) for c in g}}; continue
        wl = max(widths[c] for c in cl); mask = cell_mask(wl)
        full = {c: robust_mean(np.stack([canvas(blocks, it) for it in by[c]])) for c in cl}
        stacks = {c: np.stack([canvas(blocks, it) for it in by[c]]) for c in cl}
        conf_p = {a: {b: 0 for b in cl} for a in cl}; conf_s = {a: {b: 0 for b in cl} for a in cl}
        conf_n = {a: {b: 0 for b in cl} for a in cl}
        for c in cl:
            for i, it in enumerate(by[c]):
                own = stacks[c][i]
                sc_p, sc_s, sc_n = {}, {}, {}
                for h in cl:
                    if h == c:
                        P, Psp = loo_protos.get((c, it["n"]), (robust_mean(np.delete(stacks[c], i, 0)), None))
                        others = np.delete(stacks[c], i, 0)
                    else:
                        P, Psp, others = full[h], None, stacks[h]
                    Mi, _ = register(P, own, it["M"], mask)
                    X, Y, V = cell_pixels(blocks, it, Mi, wl)
                    sc_p[h] = fit_score(V, bilinear(P, X, Y))[2]
                    sc_n[h] = min(fit_score(V, bilinear(o, X, Y))[2] for o in others)
                pp = min(sc_p, key=sc_p.get); pn = min(sc_n, key=sc_n.get)
                conf_p[c][pp] += 1; conf_n[c][pn] += 1
        n = sum(len(by[c]) for c in cl)
        acc_p = sum(conf_p[c][c] for c in cl) / n; acc_n = sum(conf_n[c][c] for c in cl) / n
        bal_p = float(np.mean([conf_p[c][c] / len(by[c]) for c in cl])); bal_n = float(np.mean([conf_n[c][c] / len(by[c]) for c in cl]))
        out["/".join(g)] = {"classes": {c: len(by[c]) for c in cl}, "acc_proto": acc_p, "acc_1nn": acc_n,
                            "balanced_proto": bal_p, "balanced_1nn": bal_n, "confusion_proto": conf_p, "confusion_1nn": conf_n}
        print("/".join(cl), f"acc proto {acc_p:.3f} (bal {bal_p:.3f}) vs 1-NN single {acc_n:.3f} (bal {bal_n:.3f})", conf_p, conf_n)
    return out


def caron_snr(blocks, by, widths):
    """Accent visibility: caron/acute mask = where the accented prototype exceeds the base prototype in the accent
    zone. Signal = mean ink in the mask minus the accent-zone background. Noise: single instance = std of the
    pairwise difference of two instances / sqrt 2 in the zone; prototype = split-half difference std / 2."""
    out = {}
    rng = np.random.default_rng(0)
    for acc, base in (("Š", "S"), ("Ž", "Z"), ("Č", "C"), ("Ć", "C")):
        if len(by.get(acc, [])) < 4 or len(by.get(base, [])) < 3: continue
        A = np.stack([canvas(blocks, it) for it in by[acc]]); Bs = np.stack([canvas(blocks, it) for it in by[base]])
        PA, PB = robust_mean(A), robust_mean(Bs)
        x0, x1, _, _ = cell(widths[acc]); y0, y1 = YA, int(TOP - 0.05 * CAP)
        d = (PA - PB)[y0:y1, x0:x1]
        m = d > 0.5 * d.max(); bg = ~cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        def sig(img): z = img[y0:y1, x0:x1]; return float(z[m].mean() - z[bg].mean())
        perm = rng.permutation(len(A)); h1, h2 = A[perm[: len(A) // 2]], A[perm[len(A) // 2: 2 * (len(A) // 2)]]
        noise_p = float(np.std((robust_mean(h1) - robust_mean(h2))[y0:y1, x0:x1]) / 2)
        sing = []
        for i in range(len(A)):
            j = (i + 1) % len(A)
            nz = float(np.std((A[i] - A[j])[y0:y1, x0:x1]) / np.sqrt(2))
            sing.append(sig(A[i]) / max(nz, 1e-6))
        out[acc] = {"N": len(A), "snr_proto": sig(PA) / max(noise_p, 1e-6), "snr_single_median": float(np.median(sing)),
                    "signal_proto": sig(PA), "signal_single_median": float(np.median([sig(a) for a in A]))}
        print(acc, {k: round(v, 3) for k, v in out[acc].items()})
    return out


# ---------------------------------------------------------------- synthetic check with known HR truth
FONT = A5C / "fonts" / "ComicNeue-Bold.ttf"
K = 5                      # canvas px per synthetic source px (source cap = CAP / K = 8 px, like the HR scans)
SIG_PSF = 0.5              # scanner blur, source px
NOISE = 0.08               # ink-unit noise (real blocks: paper std about 0.05-0.1)


def truth(ch):
    """Letter rendered at canvas resolution, cap top at TOP, cap height CAP, centred: ink 0..1."""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(str(FONT), 200)
    x0, y0, x1, y1 = f.getbbox("H")
    s = CAP / (y1 - y0)
    f = ImageFont.truetype(str(FONT), int(round(200 * s)))
    hb = f.getbbox("H"); bb = f.getbbox(ch)
    im = Image.new("L", (CW, CH), 0); d = ImageDraw.Draw(im)
    d.text((CW / 2 - (bb[0] + bb[2]) / 2, TOP - hb[1]), ch, fill=255, font=f)
    return np.asarray(im, np.float32) / 255


def degrade(T, rng):
    """Random pose (sub-pixel shift +-0.5 src px, scale +-5%, rotation +-2 deg), scanner PSF, K x K area sampling,
    noise, JPEG q70. Returns the source patch and the canvas->source map that ignores the unknown pose."""
    a = np.deg2rad(rng.uniform(-2, 2)); sc = rng.uniform(0.95, 1.05)
    c = np.array([CW / 2, TOP + CAP / 2])
    R = sc * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    t = c - R @ c + rng.uniform(-0.5, 0.5, 2) * K
    img = cv2.warpAffine(T, np.hstack([R, t[:, None]]), (CW, CH), flags=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), SIG_PSF * K)
    pad = (-CW) % K, (-CH) % K
    img = np.pad(img, ((0, pad[1]), (0, pad[0])))
    src = cv2.resize(img, (img.shape[1] // K, img.shape[0] // K), interpolation=cv2.INTER_AREA)
    src = src + rng.normal(0, NOISE, src.shape)
    u8 = np.clip(255 * (1 - src), 0, 255).astype(np.uint8)
    u8 = cv2.imdecode(cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], 0)
    src = 1 - u8.astype(np.float32) / 255
    M = np.array([[1 / K, 0, -(K - 1) / (2 * K)], [0, 1 / K, -(K - 1) / (2 * K)]])   # area-pixel centres
    return src.astype(np.float32), M


def target_eff(T):
    """What fusion can recover at best: truth blurred by the PSF and the source pixel aperture (box K)."""
    return cv2.blur(cv2.GaussianBlur(T, (0, 0), SIG_PSF * K), (K, K))


def align_score(P, T, wl):
    """Prototype frame is the instances' mean pose: ECC-align P to T (affine), then PSNR and IoU@0.5 in the cell."""
    m = cell_mask(wl)
    W = np.eye(2, 3, dtype=np.float32)
    try: _, W = cv2.findTransformECC(T.astype(np.float32), P.astype(np.float32), W, cv2.MOTION_AFFINE, ECC_CRIT, m, 3)
    except cv2.error: pass
    Q = cv2.warpAffine(P, W, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    A = np.stack([Q[m > 0], np.ones((m > 0).sum())], 1); (a, b), *_ = np.linalg.lstsq(A, T[m > 0], rcond=None)
    Q = a * Q + b
    mse = float(np.mean((Q[m > 0] - T[m > 0]) ** 2))
    o, r = T[m > 0] > 0.5, Q[m > 0] > 0.5
    return 10 * np.log10(1 / max(mse, 1e-8)), float((o & r).sum() / max((o | r).sum(), 1)), Q


def cmd_synth(_):
    rng = np.random.default_rng(1)
    out, imgs = {}, {}
    for ch in ["Š", "Č", "Ć", "Ž", "Đ", "S", "A", "E", "M"]:
        T = truth(ch); Te = target_eff(T)
        ys, xs = np.where(T > 0.3); wl = (xs.max() - xs.min() + 1) / CAP
        out[ch] = {}
        for N in (1, 3, 5, 10, 20, 50, 100):
            reps = 5 if N <= 20 else 2
            r = []
            for rep in range(reps):
                blocks, mem = {}, []
                for n in range(N):
                    src, M = degrade(T, rng)
                    key = f"s{n}"; blocks[key] = {"ink": src}
                    mem.append({"key": key, "M": M, "cap": CAP / K})
                if N == 1:
                    Pm = canvas(blocks, mem[0]); Ps = Pm
                else:
                    Pm, _ = build(blocks, mem, wl, iters=5)
                    Ps = splat_fuse([samples(blocks, it)[:3] for it in mem], SPLAT_SIG * K)
                pm = align_score(Pm, Te, wl); ps = align_score(Ps, Te, wl)
                pt = align_score(Pm, T, wl); pst = align_score(Ps, T, wl)
                r.append([pm[0], pm[1], ps[0], ps[1], pt[1], pst[1]])
                if rep == 0: imgs[(ch, N)] = (pm[2], ps[2])
            r = np.array(r).mean(0)
            out[ch][N] = {"psnr_eff_mean": r[0], "iou_eff_mean": r[1], "psnr_eff_splat": r[2], "iou_eff_splat": r[3],
                          "iou_truth_mean": r[4], "iou_truth_splat": r[5]}
            print(ch, N, {k: round(float(v), 3) for k, v in out[ch][N].items()}, flush=True)
        imgs[(ch, "T")] = (T, Te)
    json.dump(out, open(OUT / "synth.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pickle.dump(imgs, open(OUT / "synth_imgs.pkl", "wb"))


# ---------------------------------------------------------------- viewer
def png(ink, scale=1, nearest=False):
    import base64
    im = np.clip(255 * (1 - ink), 0, 255).astype(np.uint8)
    if scale != 1: im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST if nearest else L4)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", im)[1]).decode()


def norm01(P):
    """Display: paper 0, ink 1 (prototypes from normalised ink are close already; clip for display only)."""
    return np.clip(P / max(np.percentile(P, 99.5), 1e-3), 0, 1)


def gt_words(i):
    g = bake.gt_lines(i)
    return set(re.sub(r"[^\w]", "", w) for l in (g or []) for w in l.split()) if g else None


def render_word(blocks, line, members, protos_loo, k):
    """One printed word or line rendered at k x: the Lanczos original, with every bank letter's cell replaced by its
    leave-one-out prototype placed at that instance's registered pose. Returns (raw nearest, lanczos, rendered)."""
    b = blocks[line["key"]]; ink = b["ink"]; cap = line["cap"]
    x0 = max(0, int(min(it["xc"] - it["w"] for it in members) - 2)); x1 = min(ink.shape[1], int(max(it["xc"] + it["w"] for it in members) + 2))
    y0 = max(0, int(line["yt"] - 0.8 * cap)); y1 = min(ink.shape[0], int(line["yb"] + 0.5 * cap))
    crop = ink[y0:y1, x0:x1]
    size = (int((x1 - x0) * k), int((y1 - y0) * k))
    T = np.array([[k, 0, -k * x0], [0, k, -k * y0]], np.float64)   # block src -> word canvas
    lan = cv2.warpAffine(ink, T, size, flags=L4)
    out = lan.copy()
    for it in members:
        P = protos_loo[it["n"]]
        A = (h3(T) @ h3(it["M"]))[:2]                                  # prototype canvas -> word canvas
        x0c, x1c, y0c, y1c = cell(it["wl"])
        m = np.zeros((CH, CW), np.float32); m[y0c:y1c, x0c:x1c] = 1
        m = cv2.GaussianBlur(m, (0, 0), 1.5)
        pw = cv2.warpAffine(P, A, size, flags=cv2.INTER_LINEAR); mw = cv2.warpAffine(m, A, size, flags=cv2.INTER_LINEAR)
        out = out * (1 - mw) + pw * mw
    return png(np.clip(crop, 0, 1), k, nearest=True), png(np.clip(lan, 0, 1)), png(norm01(out))


def cmd_viewer(_):
    import html as H
    D = pickle.load(open(OUT / "inst.pkl", "rb")); blocks, lines = D["blocks"], D["lines"]
    B = pickle.load(open(OUT / "bank.pkl", "rb")); inst = B["inst"]; keep = set(B["keep"]); W = B["widths"]
    L = json.load(open(OUT / "loo.json", encoding="utf-8"))
    SY = json.load(open(OUT / "synth.json", encoding="utf-8")); SI = pickle.load(open(OUT / "synth_imgs.pkl", "rb"))
    by = {}
    for it in inst:
        if it["n"] in keep: it["wl"] = W[it["label"]]; by.setdefault(it["label"], []).append(it)
    protos = {l: robust_mean(np.stack([canvas(blocks, it) for it in m])) for l, m in by.items()}
    splats = {l: splat_fuse([samples(blocks, it)[:3] for it in m], SPLAT_SIG * CAP / float(np.median([it["cap"] for it in m]))) for l, m in by.items()}
    # Label precision against the git-ignored GT (evaluation only; labels come from the readers)
    lp = {"all": [0, 0], "dia": [0, 0]}
    gtc = {i: gt_words(i) for i in IDS}
    for it in inst:
        if it["n"] not in keep or gtc.get(it["id"]) is None: continue
        ok = re.sub(r"[^\w]", "", it["word"]) in gtc[it["id"]]
        lp["all"][0] += ok; lp["all"][1] += 1
        if it["label"] in BASE: lp["dia"][0] += ok; lp["dia"][1] += 1
    o = ["<!doctype html><meta charset=utf-8><title>008 glyph bank</title><style>body{font:13px system-ui;margin:16px;background:#f4f4f4}"
         "table{border-collapse:collapse;background:#fff}td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}"
         ".card{display:inline-block;vertical-align:top;background:#fff;margin:4px;padding:6px;border:1px solid #ccc}"
         "img{image-rendering:auto;border:1px solid #ddd;margin:1px}.px img{image-rendering:pixelated}h2{margin-top:28px}"
         ".w{background:#fff;padding:6px;margin:6px 0;border:1px solid #ccc}.w img{display:block;margin:3px 0}</style>",
         "<h1>Spike 008: per-issue glyph bank (HR issue 1, 7 pages with cached 3-reader reads)</h1>"]
    st = D["stats"]
    o.append(f"<p>Balloons: {st['balloons']}, used {st['used']} (skipped: {H.escape(json.dumps(st['skip'], ensure_ascii=False))}, re-split {st.get('resplit', 0)}). "
             f"Lines {len(lines)}, rejected by the prototype rank test {len(B['rejected_lines'])}. Instances {len(inst)} labelled, {len(keep)} in the bank. "
             f"Label precision vs GT (word in page GT): all {lp['all'][0]}/{lp['all'][1]} = {lp['all'][0]/max(lp['all'][1],1):.1%}, "
             f"diacritic-family letters {lp['dia'][0]}/{lp['dia'][1]}.</p>")
    o.append("<h2>Leave-one-out at source scale</h2><p>Each held-out instance is predicted from (a) the robust-mean prototype of all <i>other</i> instances, (b) the splat prototype, (c) a single other instance (Lanczos), averaged over all others, (d) the best single other instance (oracle). Same pose and gain/offset fit for all. PSNR on the 0-1 ink scale over the instance's own cell incl. accent zone; IoU of ink at 0.5.</p>")
    o.append("<table><tr><th>letter</th><th>N</th><th>PSNR proto</th><th>splat</th><th>single</th><th>best single</th><th>IoU proto</th><th>splat</th><th>single</th><th>best single</th><th>proto &gt; single</th><th>proto &gt; best single</th></tr>")
    for l, a in sorted(L["labels"].items(), key=lambda x: -x[1]["N"]) + [("ALL", L["all"])]:
        o.append(f"<tr><td>{l}</td><td>{a.get('N', a.get('instances'))}</td><td><b>{a['psnr_mean']:.2f}</b></td><td>{a['psnr_splat']:.2f}</td><td>{a['psnr_single']:.2f}</td><td>{a['psnr_single_best']:.2f}</td>"
                 f"<td><b>{a['iou_mean']:.3f}</b></td><td>{a['iou_splat']:.3f}</td><td>{a['iou_single']:.3f}</td><td>{a['iou_single_best']:.3f}</td><td>{a['win_vs_single_mean']:.0%}</td><td>{a['win_vs_single_best']:.0%}</td></tr>")
    o.append("</table><h2>Held-out diacritic classification</h2><table><tr><th>group</th><th>N per class</th><th>acc prototype</th><th>acc 1-NN single</th><th>balanced proto</th><th>balanced 1-NN</th><th>confusion proto (row = reader label)</th><th>confusion 1-NN</th></tr>")
    for g, r in L["classify"].items():
        if "skipped" in r: o.append(f"<tr><td>{g}</td><td colspan=7 style=text-align:left>skipped, too few instances: {H.escape(json.dumps(r['skipped'], ensure_ascii=False))}</td></tr>"); continue
        o.append(f"<tr><td>{g}</td><td>{H.escape(json.dumps(r['classes'], ensure_ascii=False))}</td><td><b>{r['acc_proto']:.1%}</b></td><td>{r['acc_1nn']:.1%}</td><td>{r['balanced_proto']:.1%}</td><td>{r['balanced_1nn']:.1%}</td>"
                 f"<td>{H.escape(json.dumps(r['confusion_proto'], ensure_ascii=False))}</td><td>{H.escape(json.dumps(r['confusion_1nn'], ensure_ascii=False))}</td></tr>")
    o.append("</table><h2>Accent visibility (SNR)</h2><table><tr><th>letter</th><th>N</th><th>SNR prototype</th><th>SNR single (median)</th></tr>")
    for l, r in L["caron"].items():
        o.append(f"<tr><td>{l}</td><td>{r['N']}</td><td><b>{r['snr_proto']:.1f}</b></td><td>{r['snr_single_median']:.1f}</td></tr>")
    o.append("</table><h2>Diacritic families side by side (robust-mean prototypes, 3x)</h2><div class=card>")
    for g in (["S", "Š"], ["Z", "Ž"], ["C", "Č", "Ć"], ["D"]):
        for l in g:
            if l in protos: o.append(f"<span title='{l}'>{l} <img src='{png(norm01(protos[l]), 3)}'></span>")
        o.append("&nbsp;&nbsp;&nbsp;")
    o.append("</div><h2>Words rendered from leave-one-out prototypes</h2><p>Top: raw source (nearest, 6x). Middle: Lanczos 6x. Bottom: each bank letter replaced by the prototype built <i>without</i> that instance, placed at its registered pose; other glyphs (punctuation, unlabelled words) stay Lanczos.</p>")
    loo_cache = {}
    def loo_proto(it):
        if it["n"] not in loo_cache:
            m = [x for x in by[it["label"]] if x["n"] != it["n"]]
            loo_cache[it["n"]] = robust_mean(np.stack([canvas(blocks, x) for x in m]))
        return loo_cache[it["n"]]
    shown = 0
    for li, ln in enumerate(lines):
        if li in B["rejected_lines"]: continue
        mem = [it for it in inst if it["line"] == li and it["n"] in keep]
        if not mem or not any(it["label"] in BASE for it in mem): continue
        if shown >= 14: break
        pl = {it["n"]: loo_proto(it) for it in mem}
        r0, r1, r2 = render_word(blocks, ln, mem, pl, 6)
        o.append(f"<div class=w><b>{H.escape(ln['key'])}</b> “{H.escape(ln['text'])}”<img src='{r0}'><img src='{r1}'><img src='{r2}'></div>"); shown += 1
    o.append("<h2>Synthetic check: known truth (Comic Neue Bold, 8 px cap, PSF 0.5 px, noise 0.08, JPEG 70)</h2><p>PSNR/IoU of the fused prototype vs the recoverable target (truth blurred by PSF and pixel aperture). N = 1 is a single instance, Lanczos. IoU vs the sharp truth in the last columns.</p>")
    o.append("<table><tr><th>letter</th>" + "".join(f"<th>N={n}</th>" for n in SY["Š"]) + "</tr>")
    for ch, r in SY.items():
        o.append(f"<tr><td>{ch} PSNR mean / splat</td>" + "".join(f"<td>{v['psnr_eff_mean']:.1f} / {v['psnr_eff_splat']:.1f}</td>" for v in r.values()) + "</tr>")
        o.append(f"<tr><td>{ch} IoU eff / truth</td>" + "".join(f"<td>{v['iou_eff_mean']:.3f} / {v['iou_truth_mean']:.3f}</td>" for v in r.values()) + "</tr>")
    o.append("</table><div class=card>")
    for ch in SY:
        T, Te = SI[(ch, "T")]
        o.append(f"<div>{ch}: truth <img src='{png(T, 2)}'> target <img src='{png(Te, 2)}'> " +
                 " ".join(f"N={n} <img src='{png(np.clip(SI[(ch, int(n))][0], 0, 1), 2)}'>" for n in SY[ch]) + "</div>")
    o.append("</div><h2>Bank: prototype per letter</h2><p>Robust mean (Lanczos-resampled, ECC-registered), splat (shift-and-add), threshold at 50% of the prototype; then the first 10 instances, registered (Lanczos from source).</p>")
    for l in sorted(by, key=lambda x: -len(by[x])):
        P = norm01(protos[l]); a = L["labels"].get(l, {})
        x0, x1, y0, y1 = cell(W[l])
        o.append(f"<div class=card><b style=font-size:20px>{l}</b> N={len(by[l])} " + (f"LOO PSNR {a['psnr_mean']:.1f} vs single {a['psnr_single']:.1f}" if a else "") +
                 f"<br><img src='{png(P[y0:y1, x0:x1], 2)}'><img src='{png(norm01(splats[l])[y0:y1, x0:x1], 2)}'><img src='{png((P[y0:y1, x0:x1] > 0.5).astype(np.float32), 2)}'><br><span class=px>")
        for it in by[l][:10]:
            M = it["M"]; ink = blocks[it["key"]]["ink"]
            c = canvas(blocks, it)
            o.append(f"<img src='{png(np.clip(c[y0:y1, x0:x1], 0, 1))}' style='height:60px'>")
        o.append("</span></div>")
    (OUT / "viewer.html").write_text("\n".join(o), encoding="utf-8")
    print("viewer", OUT / "viewer.html")


if __name__ == "__main__":
    cmd = sys.argv[1]
    globals()[f"cmd_{cmd}"](sys.argv[2:])
