# Spike 005c: Gemini-style re-lettering. Read each balloon (005a best pipeline), clean it (005b text mask:
# paper fill for white balloons, LaMa ONNX for text over art), re-typeset the read text in an OFL comic font at
# archival resolution, then judge readability (PP-OCRv6m + VLM) against fidelity (reader errors carried, layout).
#   python reletter.py read                  -> OUT/reads.json  per-balloon fused read + agreement confidence
#   python reletter.py build                 -> OUT/cand/<variant>/<Id>.png (SrJudge contract) + OUT/layout.json
#   python reletter.py vlm [variants...]     -> qwen3.5:9b + dict read-back of each variant (005b protocol), OUT/vlm.json
#   python reletter.py viewer                -> OUT/viewer.html
# Unit = a balloon block from 005a crops.json (raw px). Reads reuse 005a's cached crop reads (3 readers) and add one
# image-grounded fusion call per balloon (qwen3.5:9b, l4 crop).
import json, re, sys, time, unicodedata
from pathlib import Path
import cv2, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "005a-ocr-readers"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "005b-segment-enhance"))
import bake, correct, enhance  # noqa: E402

OUT = Path(r"C:\dev\tmp\comics\spikes\005c-relettering")
A5 = bake.OUT
CROPS = json.loads((A5 / "crops.json").read_text())
TARGETS = {t["Id"]: t for t in enhance.TARGETS}
IDS = bake.IDS
GT_IDS = [i for i in IDS if bake.gt_lines(i)]
# The three 005a readers fused in its best-diacritics pipeline, each at its best input scale (crop mode).
SOURCES = [("qwen3vl8b-instruct+dict", "raw"), ("gemma4-e4b+dict", "l4"), ("qwen35-9b+dict", "l2")]
FUSER = "qwen3.5:9b"

FUSE_CROP = """This is a crop of one speech balloon or caption from a scanned Serbian/Croatian comic book (Latin script, mostly
ekavian Serbian, all capitals). Below are {n} independent OCR transcriptions of it. They disagree where the scan is blurry,
and they often drop the diacritics Č Ć Ž Š Đ. Look at the image and write one final transcription of the lettering in
this balloon, keeping every printed line break (one printed line per output line), the hyphens at line ends, and the
punctuation (... ! ? , .). For each word choose the reading the image supports best; restore diacritics only where the
word needs them. Ignore fragments of other balloons cut off at the crop edge. Do not translate, do not add words that
are not printed, do not describe the image. If there is no lettering, output nothing. Output only the transcription.
{cands}"""


def guard_keep_punct(text, cands):
    """005a fuse_guard, but token-wise so punctuation and line breaks survive for typesetting: a word survives if a
    candidate has it, or it is a dictionary word within 2 edits of a candidate word; otherwise it is dropped."""
    from rapidfuzz.distance import Levenshtein
    pool = {w for c in cands for w in bake.words(c.splitlines())}
    def ok(w):
        return w in pool or (correct.known(w) and any(Levenshtein.distance(w, p) <= 2 for p in pool if abs(len(p) - len(w)) <= 2))
    out = []
    for l in unicodedata.normalize("NFC", text).upper().splitlines():
        l = re.sub(r"\w+", lambda m: m.group(0) if ok(m.group(0)) else "", l)
        l = re.sub(r"\s+", " ", l).strip()
        if re.search(r"\w", l): out.append(l)
    return "\n".join(out)


def support(text, cands):
    """Per word: how many of the source readers produced it (0..n). Agreement = mean support / n."""
    sets = [set(bake.words(c.splitlines())) for c in cands]
    return [(w, sum(w in s for s in sets)) for w in bake.words(text.splitlines())]


def cmd_read(_):
    res = json.loads((OUT / "reads.json").read_text(encoding="utf-8")) if (OUT / "reads.json").exists() else {}
    for i in IDS:
        for k, box in enumerate(CROPS[i]["crops"]):
            key = f"{i}_c{k:02d}"
            if key in res: continue
            cands = [json.loads((A5 / "reads" / r / f"{i}_{v}_c{k:02d}.json").read_text(encoding="utf-8"))["text"] for r, v in SOURCES]
            t0 = time.perf_counter()
            if not any(c.strip() for c in cands):
                fused = ""
            else:
                listing = "\n\n".join(f"Transcription {n+1}:\n{c or '(nothing)'}" for n, c in enumerate(cands))
                fused = bake.clean(bake.ollama_read(FUSER, A5 / "imgs" / f"{i}_l4_c{k:02d}.png", FUSE_CROP.format(n=len(cands), cands=listing), 8192, num_predict=1024))
            guarded = guard_keep_punct(fused, cands)
            final = correct.fix_text(guarded, correct.fix_word_dict) if guarded else ""
            sup = support(final, cands)
            res[key] = {"id": i, "k": k, "box": box, "cands": cands, "fused": fused, "text": final,
                        "support": sup, "agree": (sum(s for _, s in sup) / (3 * len(sup))) if sup else None,
                        "ms": (time.perf_counter() - t0) * 1000}
            print(f"{key} {res[key]['ms']/1000:.1f}s agree={res[key]['agree']} | {final!r}", flush=True)
            (OUT / "reads.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # Score the per-balloon reads against the page GT: this text is exactly what gets typeset.
    tot = {"g": 0, "h": 0, "d": 0, "dh": 0, "inv": 0}
    for i in GT_IDS:
        text = "\n".join(r["text"] for r in res.values() if r["id"] == i and r["text"])
        s = bake.score_text(text.splitlines(), bake.gt_lines(i))
        tot["g"] += s["gt_words"]; tot["h"] += s["hits"]; tot["d"] += s["dia_total"]; tot["dh"] += s["dia_hits"]; tot["inv"] += len(s["invented"])
        print(f"{i} balloon-read recall {s['recall']:.1%} dia {s['dia_hits']}/{s['dia_total']} invented {s['invented']}")
    print(f"ALL balloon-read recall {tot['h']/tot['g']:.1%} ({tot['h']}/{tot['g']}) dia {tot['dh']}/{tot['d']} invented {tot['inv']}")


# ---------------------------------------------------------------- gate
LOW_AGREE = 0.85   # "low-confidence" balloon: the 3 readers agree on < 85% of the final words
MIN_AGREE = 0.5    # below this most words come from one reader only (qwen3-vl hallucinates sentences on empty crops)


def gate(r, tbs):
    """Why a balloon is NOT relettered (None = reletter). tbs = 005b text boxes overlapping the block."""
    if not r["text"].strip(): return "no text read"
    if not tbs: return "no confirmed text box (art false positive)"
    if r["agree"] < MIN_AGREE: return f"single-reader read (agree {r['agree']:.2f})"
    return None


# ---------------------------------------------------------------- clean (archival resolution)
def scale_box(b, fx, fy): return [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]


def clean_block(img, blk, tbs, cap_src, f):
    """Erase the lettering of one balloon block at archival resolution and fill with paper.
    Erase area = the 005b line boxes padded by 0.35 line height (covers letters, accents and the Lanczos halo),
    minus "protected" ink: dark blobs that lie mostly outside the padded boxes (balloon outline, hair, hatching),
    except where they enter the tight boxes (letters fused to the outline). Text core (for line metrics, stroke
    width, ink colour) = ink inside the tight boxes that is not protected. f = archival px per source px."""
    H, W = img.shape[:2]
    m = int(0.6 * cap_src)
    x0, y0 = max(0, int(blk[0]) - m), max(0, int(blk[1]) - m)
    x1, y1 = min(W, int(np.ceil(blk[2])) + m), min(H, int(np.ceil(blk[3])) + m)
    reg = img[y0:y1, x0:x1].copy()
    g = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Boxes whose paper is split over 2+ paper components span two balloons (detector merged across a gutter).
    p0 = np.percentile(g, 75); i0 = np.percentile(g, 2)
    _, lab0 = cv2.connectedComponents((g > i0 + 0.5 * (p0 - i0)).astype(np.uint8), connectivity=4)
    def single(b):
        l = lab0[int(max(0, b[1])):int(b[3]), int(max(0, b[0])):int(b[2])]; l = l[l > 0]
        if l.size == 0: return True
        c = np.sort(np.bincount(l))[::-1]
        return len(c) < 2 or c[1] < 0.2 * c[0]
    lbm = np.zeros(g.shape, np.uint8); lbt = np.zeros(g.shape, np.uint8); lbe = np.zeros(g.shape, np.uint8)
    rel = [[b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0] for b in tbs]
    mh = np.median([b[3] - b[1] for b in rel])
    rel = [b for b in rel if b[3] - b[1] <= 1.6 * mh]   # drop multi-line detector boxes (they swallow art)
    rel = [b for b in rel if single(b)]
    for b in rel:
        for mk, pf in ((lbm, 0.35), (lbt, 0.12), (lbe, 0.22)):
            p = pf * (b[3] - b[1])
            cv2.rectangle(mk, (int(b[0] - p), int(b[1] - p)), (int(b[2] + p), int(b[3] + p)), 1, -1)
    paper = np.percentile(g[lbm > 0], 70); ink = np.percentile(g[lbm > 0], 2)   # boxes are >= 50% paper (005b)
    dark = (g < ink + 0.5 * (paper - ink)).astype(np.uint8)
    n2, l2, st2, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    in_m = np.bincount(l2[lbe > 0], minlength=n2)
    big = (in_m < 0.6 * st2[:, 4]) | (st2[:, 3] > 2.6 * cap_src); big[0] = False
    # Solid art (hair, black fills) survives an opening wider than a letter stroke; letters do not.
    solid = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2.2 * f) | 1,) * 2))
    # Outside the tight boxes, every dark blob larger than a caron is protected (faint outlines break into
    # short fragments that would otherwise look "mostly inside" the erase area).
    small = st2[:, 4] < (0.3 * cap_src) ** 2
    protect = ((big[l2] | ~small[l2]) & (dark > 0) & ((lbt == 0) | (solid > 0))).astype(np.uint8)
    # Outline ink running into a tight box stays protected for ~0.6 cap heights along the ink (geodesic grow), so
    # outlines survive; letters fused to the outline beyond that are erased.
    bigm = big[l2].astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(int(0.6 * cap_src)):
        nxt = cv2.dilate(protect, k3) & bigm
        if (nxt == protect).all(): break
        protect = nxt | protect
    protect = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.6 * f) + 1,) * 2))
    tdil = (lbe & (1 - protect)).astype(np.uint8)   # erase area: boxes + 0.22 line heights (letters, accents, halo)
    core = ((g < paper - 0.4 * (paper - ink)) & (lbt > 0) & (protect == 0)).astype(np.uint8)
    # Paper fill: normalised blur of clean paper around (keeps tone and gradient) + matched grain.
    pm = ((g > ink + 0.6 * (paper - ink)) & (cv2.dilate(tdil, np.ones((5, 5), np.uint8)) == 0)).astype(np.float32)
    s = 1.2 * cap_src
    num = cv2.GaussianBlur(reg.astype(np.float32) * pm[..., None], (0, 0), s)
    den = cv2.GaussianBlur(pm, (0, 0), s)[..., None]
    P = np.where(den > 1e-3, num / np.maximum(den, 1e-3), paper)
    sel = (pm > 0) & (cv2.dilate(tdil, np.ones((int(cap_src) | 1,) * 2, np.uint8)) > 0)
    grain = float(np.std((reg.astype(np.float32) - P)[sel].mean(-1))) if sel.sum() > 50 else 0.0
    nz = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 1, g.shape).astype(np.float32), (0, 0), 0.5 * f)
    nz *= 0.5 * grain / max(1e-3, nz.std())   # measured std includes residual texture; half looks right
    a = cv2.GaussianBlur(tdil.astype(np.float32), (0, 0), 1.5)[..., None]
    filled = (reg * (1 - a) + (P + nz[..., None]) * a).clip(0, 255).astype(np.uint8)
    gi = g[core > 0]
    sel_ink = (core > 0) & (g <= np.percentile(gi, 5)) if len(gi) else None
    # Balloon interior for reflow: bright paper connected to the text area, closed, holes filled, near the text.
    bright = (g > ink + 0.5 * (paper - ink)).astype(np.uint8) | tdil
    nb, lab = cv2.connectedComponents(bright, connectivity=4)
    hit = np.bincount(lab[lbm > 0], minlength=nb); hit[0] = 0
    inter = np.isin(lab, np.where(hit > 0)[0]).astype(np.uint8)
    inter &= cv2.dilate(lbm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.5 * cap_src) | 1,) * 2))
    # Residue: core ink of the tight boxes that is not inside the erase area (letters under protected blobs).
    resid = float(((core > 0) & (tdil == 0)).sum() / max(1, (dark & lbt).sum()))
    return {"xy": (x0, y0, x1, y1), "orig": reg, "plab": lab, "filled": filled, "text": core, "tdil": tdil, "lbm": lbm, "tbs": rel,
            "interior": inter, "ink_bgr": np.median(reg[sel_ink], 0) if sel_ink is not None and sel_ink.any() else np.array([20, 20, 20]),
            "residue": resid, "grain": grain}


_lama = None
def lama_fill(c):
    """LaMa (big-lama ONNX, 512x512 fixed) inpainting of the same text mask, on a square context window."""
    global _lama
    import onnxruntime as ort
    if _lama is None:
        so = ort.SessionOptions(); so.log_severity_level = 3
        _lama = ort.InferenceSession(str(OUT / "models" / "lama_fp32.onnx"), so, providers=["CPUExecutionProvider"])  # DML fails on its FFT MatMul
    reg, mask = c["orig"], c["tdil"]
    h, w = mask.shape
    S = max(h, w)
    img = cv2.copyMakeBorder(reg, 0, S - h, 0, S - w, cv2.BORDER_REFLECT)
    mk = cv2.copyMakeBorder(mask, 0, S - h, 0, S - w, cv2.BORDER_CONSTANT, value=0)
    i5 = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    m5 = (cv2.resize(cv2.dilate(mk, np.ones((3, 3), np.uint8)), (512, 512), interpolation=cv2.INTER_AREA) > 0).astype(np.float32)[None, None]
    o = _lama.run(None, {"image": i5, "mask": m5})[0][0].transpose(1, 2, 0)[..., ::-1]
    o = cv2.resize(o.clip(0, 255).astype(np.uint8), (S, S), interpolation=cv2.INTER_CUBIC)[:h, :w]
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)[..., None]
    return (reg * (1 - a) + o * a).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- line bands of the original lettering
def bands(core, tbs, plab):
    """Printed lines of the original lettering, in reading order. Line slots = the PP-OCR line boxes (union of
    8 detector runs, so duplicates/fragments) merged per printed line; slots are grouped into balloons (stacked,
    overlapping in x) and ordered balloon by balloon. Per slot: core rows (cap top..baseline = rows with >= 30% of
    the slot's peak ink; thin carons drop out) and the ink x-extent."""
    mh = np.median([b[3] - b[1] for b in tbs]) if tbs else 0
    tbs = [b for b in tbs if b[3] - b[1] <= 1.3 * mh]   # boxes spanning two lines would chain-merge slots
    n = len(tbs); par = list(range(n))
    def fd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            A, B = tbs[i], tbs[j]
            h = min(A[3] - A[1], B[3] - B[1])
            vov = min(A[3], B[3]) - max(A[1], B[1])
            xgap = max(A[0], B[0]) - min(A[2], B[2])
            if vov > 0.6 * h and xgap < 1.0 * h: par[fd(i)] = fd(j)
    slots = {}
    for i, b in enumerate(tbs): slots.setdefault(fd(i), []).append(b)
    out = []
    for g in slots.values():
        X0, X1 = min(b[0] for b in g), max(b[2] for b in g)
        Y0, Y1 = float(np.median([b[1] for b in g])), float(np.median([b[3] for b in g]))  # robust over 8 runs
        h = Y1 - Y0
        ya, yb = int(max(0, Y0)), int(min(core.shape[0], np.ceil(Y1)))
        xa, xb = int(max(0, X0 - 0.2 * h)), int(min(core.shape[1], X1 + 0.2 * h))
        t = core[ya:yb, xa:xb]
        if t.size == 0 or not t.any(): continue
        cols = np.where(t.any(0))[0]
        # Detector boxes enclose the caps with ~15% margin each side (calibrated by eye on HR_010).
        y1 = int(Y1 - 0.17 * h); y0 = int(y1 - 0.62 * h)
        pl = plab[ya:yb, xa:xb]; pl = pl[pl > 0]
        out.append({"y0": y0, "y1": y1, "x0": xa + int(cols[0]), "x1": xa + int(cols[-1]),
                    "comp": int(np.bincount(pl).argmax()) if pl.size else -len(out) - 1})
    if out:  # drop specks (punctuation-only slots, carons detected alone)
        mc = np.median([b["y1"] - b["y0"] for b in out]); out = [b for b in out if b["y1"] - b["y0"] >= 0.45 * mc]
    # Balloon grouping: the paper component (4-conn, outline-bounded) that encloses most of the slot.
    top = {}
    for b in out: top[b["comp"]] = min(top.get(b["comp"], 1 << 30), b["y0"])
    out.sort(key=lambda b: (top[b["comp"]], b["comp"], b["y0"]))
    return out


# ---------------------------------------------------------------- typeset
FONTS = {  # OFL fonts from github.com/google/fonts; all have Č Ć Ž Š Đ (checked with fontTools)
    "comicneue": ("ComicNeue-Regular.ttf", None),
    "shantell": ("ShantellSans.ttf", {"wght": 450}),
    "patrick": ("PatrickHand-Regular.ttf", None),
}
_fcache = {}
def font(name, cap):
    from PIL import ImageFont
    from fontTools.ttLib import TTFont
    fn, var = FONTS[name]
    path = OUT / "fonts" / fn
    if fn not in _fcache:
        t = TTFont(path); _fcache[fn] = t["OS/2"].sCapHeight / t["head"].unitsPerEm
    size = max(6, int(round(cap / _fcache[fn])))
    k = (name, size)
    if k not in _fcache:
        f = ImageFont.truetype(str(path), size)
        if var:
            axes = f.get_variation_axes()
            f.set_variation_by_axes([var.get(a["name"].decode() if isinstance(a["name"], bytes) else a["name"], a["default"]) for a in axes])
        _fcache[k] = f
    return _fcache[k]


def stroke_w(mask):
    """Mean stroke width ~ 2 * area / perimeter for thin strokes."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cs)
    return 2 * mask.sum() / per if per else 0


def render(name, text, cap, sw=0):
    """Alpha (float 0..1) of one line, cap height `cap` px, baseline row returned. Pillow stroke = faux weight."""
    from PIL import Image, ImageDraw
    f = font(name, cap)
    l, t, r, b = f.getbbox(text, anchor="ls", stroke_width=sw)
    p = 4 + sw
    im = Image.new("L", (r - l + 2 * p, b - t + 2 * p), 0)
    ImageDraw.Draw(im).text((p - l, p - t), text, font=f, fill=255, anchor="ls", stroke_width=sw, stroke_fill=255)
    a = np.asarray(im, np.float32) / 255
    cols = np.where(a.max(0) > 0.3)[0]
    return a[:, cols[0]:cols[-1] + 1], p - t


_sw_cache = {}
def font_stroke(name, cap):
    k = (name, int(cap))
    if k not in _sw_cache:
        a, _ = render(name, "NE ZNAM ŠTA SAM RADIO", cap)
        _sw_cache[k] = stroke_w(a > 0.5)
    return _sw_cache[k]


def paste(canvas, alpha, x, y, ink):
    """Alpha-composite ink into canvas with alpha's top-left at (x, y); clipped."""
    h, w = alpha.shape; H, W = canvas.shape[:2]
    ax0, ay0 = max(0, -x), max(0, -y); cx0, cy0 = max(0, x), max(0, y)
    cx1, cy1 = min(W, x + w), min(H, y + h)
    if cx1 <= cx0 or cy1 <= cy0: return
    a = alpha[ay0:ay0 + cy1 - cy0, ax0:ax0 + cx1 - cx0][..., None]
    canvas[cy0:cy1, cx0:cx1] = (canvas[cy0:cy1, cx0:cx1] * (1 - a) + ink * a).clip(0, 255)


def interior_width(M, y, cx, margin):
    """Free width of the balloon interior on row y around cx (for reflow)."""
    row = M[min(max(0, y), M.shape[0] - 1)] > 0
    if not row[min(max(0, cx), len(row) - 1)]: return 0, cx, cx
    l = cx
    while l > 0 and row[l - 1]: l -= 1
    r = cx
    while r < len(row) - 1 and row[r + 1]: r += 1
    return max(0, r - l - 2 * margin), l + margin, r - margin


def reflow(words, M, cx, cy, cap, name, sw, pitch):
    """Greedy line breaking into the balloon shape (also the Phase 6 translation case): try cap sizes from the
    measured one down; for each line count, break words to the interior width at each line's row, block centred
    on (cx, cy). Returns (lines, cap, baselines) or None."""
    wid = {}
    def width(txt, c):
        k = (txt, round(c, 1))
        if k not in wid: wid[k] = render(name, txt, c, sw)[0].shape[1]
        return wid[k]
    for scale in np.arange(1.0, 0.49, -0.05):
        c, pt = cap * scale, pitch * scale
        for nl in range(1, len(words) + 1):
            base = [cy - (nl - 1) * pt / 2 + c / 2 + k * pt for k in range(nl)]
            avail = [interior_width(M, int(y - c / 2), cx, int(0.4 * c))[0] for y in base]
            lines, cur, ok = [], [], True
            for w in words:
                k = len(lines)
                if k >= nl: ok = False; break
                if width(" ".join(cur + [w]), c) <= avail[k]: cur.append(w)
                elif cur:
                    lines.append(" ".join(cur)); cur = [w]
                    if len(lines) >= nl or width(w, c) > avail[len(lines)]: ok = False; break
                else: ok = False; break
            if ok and cur and len(lines) < nl:
                lines.append(" ".join(cur))
                return lines, c, base[:len(lines)] if len(lines) == nl else [cy - (len(lines) - 1) * pt / 2 + c / 2 + k * pt for k in range(len(lines))]
    return None


def split_to_bands(tokens, bw, name, cap, sw):
    """Split the read tokens into len(bw) consecutive lines whose widths best match the original line widths
    (DP over relative squared error). Used when the reader's line breaks differ from the printed ones."""
    n, k = len(tokens), len(bw)
    tw = [render(name, t, cap, sw)[0].shape[1] for t in tokens]
    sp = 0.3 * cap
    tot = sum(tw) + sp * (n - 1)
    tgt = [w * tot / sum(bw) for w in bw]
    def W(i, j): return sum(tw[i:j]) + sp * (j - i - 1)
    INF = float("inf")
    D = [[INF] * (n + 1) for _ in range(k + 1)]; B = [[0] * (n + 1) for _ in range(k + 1)]
    D[0][0] = 0
    for q in range(1, k + 1):
        for j in range(q, n - (k - q) + 1):
            for i in range(q - 1, j):
                if D[q - 1][i] == INF: continue
                c = D[q - 1][i] + ((W(i, j) - tgt[q - 1]) / tgt[q - 1]) ** 2
                if c < D[q][j]: D[q][j] = c; B[q][j] = i
    out, j = [], n
    for q in range(k, 0, -1):
        i = B[q][j]; out.append(" ".join(tokens[i:j])); j = i
    return out[::-1]


def typeset(c, lines, name, f):
    """Draw the read text into the cleaned region.
    Band mode: each printed line of the original (ink bands) gets one line of text on its original baseline,
    centred on the original line's ink centre, cap height = original core height (damped to the balloon median),
    width matched with a clamped horizontal scale. If the reader's line breaks differ from the bands, the tokens
    are re-split to the band widths (DP). Reflow mode (bands not usable): greedy breaking into the balloon shape.
    If nothing fits, the original pixels stay."""
    canvas = c["filled"].astype(np.float32)
    bs = bands(c["text"], c["tbs"], c["plab"])
    ink = c["ink_bgr"].astype(np.float32)
    orig_sw = stroke_w(c["text"] > 0)
    caps = [b["y1"] - b["y0"] + 1 for b in bs] or [int(8 * f)]
    capm = float(np.median(caps))
    sw = max(0, int(round((orig_sw - font_stroke(name, capm)) / 2)))
    tokens = " ".join(lines).split()
    lay = {"bands": len(bs), "lines": len(lines), "cap": capm, "orig_stroke": orig_sw, "faux_bold": sw, "lines_meta": []}
    usable = bs and max(caps) <= 2.5 * min(caps) and 0.5 * len(lines) <= len(bs) <= len(tokens)
    if usable:
        if len(bs) == len(lines): lay["mode"] = "band"; use = lines
        else: lay["mode"] = "band-split"; use = split_to_bands(tokens, [b["x1"] - b["x0"] + 1 for b in bs], name, capm, sw)
        for b, line in zip(bs, use):
            cap = 0.5 * (b["y1"] - b["y0"] + 1) + 0.5 * capm      # damp per-line noise toward the balloon median
            a, base = render(name, line, cap, sw)
            want = b["x1"] - b["x0"] + 1
            sx = float(np.clip(want / a.shape[1], 0.75, 1.3))
            a = cv2.resize(a, (max(1, int(a.shape[1] * sx)), a.shape[0]), interpolation=cv2.INTER_AREA)
            x = int((b["x0"] + b["x1"]) / 2 - a.shape[1] / 2); y = b["y1"] + 1 - base
            paste(canvas, a, x, y, ink)
            lay["lines_meta"].append({"sx": sx, "w_ratio": a.shape[1] / want})
        lay["typeset_lines"] = use
    else:
        lay["mode"] = "reflow"
        ys, xs = np.where(c["text"] > 0)
        if len(ys) == 0: ys, xs = np.where(c["lbm"] > 0)
        cx, cy = int(np.median(xs)), int((ys.min() + ys.max()) / 2)
        pitch = float(np.median(np.diff([b["y1"] for b in bs]))) if len(bs) > 1 else 1.6 * capm
        pitch = pitch if 1.1 * capm < pitch < 2.5 * capm else 1.6 * capm
        words = " ".join(lines).replace("- ", "").split()   # rejoin hyphenated splits, re-break to the balloon
        r = reflow(words, c["interior"], cx, cy, capm, name, sw, pitch)
        if r is None:
            lay["mode"] = "failed"; return c["orig"], lay
        rl, cap, bls = r
        for line, bl in zip(rl, bls):
            a, base = render(name, line, cap, sw)
            paste(canvas, a, int(cx - a.shape[1] / 2), int(bl) - base, ink)
        lay["typeset_lines"] = rl; lay["reflow_scale"] = cap / capm
    out = canvas.clip(0, 255).astype(np.uint8)
    # Layout fidelity: IoU of original text ink bbox vs new text ink bbox, centre offset in cap heights.
    g0 = c["text"] > 0
    g1 = (cv2.absdiff(out, c["filled"]).max(2) > 60)
    if g0.any() and g1.any():
        def bb(m): ys, xs = np.where(m); return xs.min(), ys.min(), xs.max(), ys.max()
        A, B = bb(g0), bb(g1)
        ix = max(0, min(A[2], B[2]) - max(A[0], B[0])); iy = max(0, min(A[3], B[3]) - max(A[1], B[1]))
        u = (A[2] - A[0]) * (A[3] - A[1]) + (B[2] - B[0]) * (B[3] - B[1]) - ix * iy
        lay["bbox_iou"] = ix * iy / u if u else 0
        lay["centre_off_caps"] = float(np.hypot((A[0] + A[2] - B[0] - B[2]) / 2, (A[1] + A[3] - B[1] - B[3]) / 2) / capm)
        lay["new_stroke"] = stroke_w(g1)
    return out, lay


# ---------------------------------------------------------------- build variants
def lanczos(i): return cv2.imread(str(enhance.LANCZOS_DIR / f"{i}.png"))


def cmd_build(args):
    reads = json.loads((OUT / "reads.json").read_text(encoding="utf-8"))
    fonts = args or list(FONTS)
    best = fonts[0]
    layout = {}
    variants = [f"rl-{n}" for n in fonts] + [f"rl-{best}-low", f"rl-{best}-conf", f"rl-{best}-lama", "clean"]
    for v in variants: (OUT / "cand" / v).mkdir(parents=True, exist_ok=True)
    (OUT / "crops").mkdir(exist_ok=True)
    import os
    for i in os.environ.get("ONLY", ",".join(IDS)).split(","):
        t = TARGETS[i]; fx, fy = t["DstW"] / t["SrcW"], t["DstH"] / t["SrcH"]
        base = lanczos(i)
        raw = cv2.imread(str(bake.INP / f"{i}.png"))
        tb_src = enhance.text_boxes(t, raw)
        cap_src = float(np.median([b[3] - b[1] for b in tb_src])) * 0.7 * fy if tb_src else 8 * fy
        pages = {v: base.copy() for v in variants}
        t0 = time.perf_counter()
        for key, r in sorted((k, r) for k, r in reads.items() if r["id"] == i):
            bx = r["box"]
            tbs = [scale_box(b, fx, fy) for b in tb_src
                   if min(b[2], bx[2]) - max(b[0], bx[0]) > 0.5 * (b[2] - b[0]) and min(b[3], bx[3]) - max(b[1], bx[1]) > 0.5 * (b[3] - b[1])]
            why = gate(r, tbs)
            ent = {"key": key, "id": i, "text": r["text"], "agree": r["agree"], "support": r["support"], "gate": why,
                   "low": r["agree"] is not None and r["agree"] < LOW_AGREE}
            blk = scale_box(bx, fx, fy)
            X0, Y0, X1, Y1 = int(blk[0]), int(blk[1]), int(np.ceil(blk[2])), int(np.ceil(blk[3]))
            cv2.imwrite(str(OUT / "crops" / f"{key}_lanczos.png"), base[Y0:Y1, X0:X1])
            cv2.imwrite(str(OUT / "crops" / f"{key}_raw.png"), cv2.resize(raw[bx[1]:bx[3], bx[0]:bx[2]], (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST))
            if why:
                layout[key] = ent; print(f"{key} SKIP {why}"); continue
            c = clean_block(base, blk, tbs, cap_src, fy)
            x0, y0, x1, y1 = c["xy"]
            lines = [l for l in r["text"].splitlines() if l.strip()]
            ent["clean"] = {"residue": c["residue"]}
            pages["clean"][y0:y1, x0:x1] = c["filled"]
            tl = time.perf_counter(); lam = lama_fill(c); ent["lama_ms"] = (time.perf_counter() - tl) * 1000
            for n in fonts:
                out, lay = typeset(c, lines, n, fy)
                ent[n] = lay
                pages[f"rl-{n}"][y0:y1, x0:x1] = out
                if n == best:
                    pages[f"rl-{best}-low" if ent["low"] else f"rl-{best}-conf"][y0:y1, x0:x1] = out
                    out2, _ = typeset(dict(c, filled=lam), lines, n, fy)
                    pages[f"rl-{best}-lama"][y0:y1, x0:x1] = out2
            for v in variants:
                cv2.imwrite(str(OUT / "crops" / f"{key}_{v}.png"), pages[v][Y0:Y1, X0:X1])
            layout[key] = ent
            L = ent[best]
            print(f"{key} {L['mode']:<6} bands {L['bands']} lines {L['lines']} iou {L.get('bbox_iou', 0):.2f} residue {c['residue']:.2f} "
                  f"stroke {L['orig_stroke']:.1f}->{L.get('new_stroke', 0):.1f} fb{L['faux_bold']} agree {r['agree']:.2f}", flush=True)
        ms = (time.perf_counter() - t0) * 1000
        for v in variants:
            cv2.imwrite(str(OUT / "cand" / v / f"{i}.png"), pages[v])
        layout[f"{i}_ms"] = ms
        print(i, f"{ms/1000:.1f}s")
    if os.environ.get("ONLY"): return
    (OUT / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def cmd_vlm(names):
    """005b read-back protocol (qwen3.5:9b on the archival page INTER_AREA'd to 2x raw, + dict) on our variants."""
    enhance.OUT = OUT
    enhance.cmd_vlm(names or ["rl-comicneue", "rl-shantell", "rl-patrick", "rl-comicneue-low", "rl-comicneue-conf", "rl-comicneue-lama"])


def cmd_summary(_):
    """Join PP-OCR (SrJudge score/results.json), VLM read-back (vlm.json), reader errors and layout into summary.json."""
    lay = json.loads((OUT / "layout.json").read_text(encoding="utf-8"))
    pp = {r["Method"]: r for r in json.loads((OUT / "score" / "results.json").read_text(encoding="utf-8"))["summary"]}
    vlm = json.loads((OUT / "vlm.json").read_text(encoding="utf-8"))
    ents = [e for e in lay.values() if isinstance(e, dict)]
    done = [e for e in ents if not e["gate"]]
    nb = {"lanczos": 0, "clean": len(done), "rl-comicneue-low": sum(e["low"] for e in done), "rl-comicneue-conf": sum(not e["low"] for e in done)}
    rows = []
    for v in ["raw"] + VAR_ORDER:
        P, V = pp.get(v, {}), vlm.get(v, {})
        rows.append([v, nb.get(v, len(done)) if v != "raw" else "-", P.get("HrRecall", "-"), P.get("HrDia", "-"), P.get("HrRegressions", "-"),
                     f"{V['plain']['recall']:.1%}" if V else "-", f"{V['dict']['recall']:.1%}" if V else "-", V["dict"]["dia"] if V else "-", V["dict"]["invented"] if V else "-"])
    # Reader errors carried into the lettering: typeset words that are not in the page GT (GT pages only).
    carried, typeset_words = [], 0
    for e in done:
        if not bake.gt_lines(e["id"]): continue
        g = set(bake.words(bake.gt_lines(e["id"])))
        w = bake.words(e["text"].splitlines()); typeset_words += len(w)
        carried += [(e["key"], x) for x in w if x not in g]
    L = [e["comicneue"] for e in done]
    modes = {}
    for l in L: modes[l["mode"]] = modes.get(l["mode"], 0) + 1
    sx = [m["sx"] for l in L for m in l.get("lines_meta", [])]
    out = {"cols": ["variant", "balloons relettered", "PP-OCRv6m HR recall", "PP dia", "PP pages < raw", "VLM recall", "VLM+dict recall", "VLM+dict dia", "VLM invented"],
           "rows": rows, "balloons": len(ents), "relettered": len(done), "gates": {g: sum(e["gate"] == g for e in ents) for g in {e["gate"] for e in ents}},
           "carried": carried, "typeset_words_gt_pages": typeset_words, "modes": modes,
           "bbox_iou_mean": float(np.mean([l["bbox_iou"] for l in L if "bbox_iou" in l])),
           "sx_clamped": sum(1 for x in sx if x in (0.75, 1.3)), "sx_n": len(sx), "sx_mean": float(np.mean(sx)),
           "faux_bold_mean": float(np.mean([l["faux_bold"] for l in L])), "ms_page": {k: v for k, v in lay.items() if k.endswith("_ms")}}
    (OUT / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows: print(r)
    print({k: v for k, v in out.items() if k not in ("rows", "cols", "carried")}, "carried", len(carried))


# ---------------------------------------------------------------- viewer
VAR_ORDER = ["lanczos", "rl-comicneue", "rl-shantell", "rl-patrick", "rl-comicneue-low", "rl-comicneue-conf", "rl-comicneue-lama", "clean"]


def colour_words(text, gtset):
    import html as H
    return re.sub(r"\w+", lambda m: m.group(0) if m.group(0) in gtset else f'<b class="x">{m.group(0)}</b>', H.escape(text)).replace("\n", "<br>")


def cmd_viewer(_):
    import html as H
    lay = json.loads((OUT / "layout.json").read_text(encoding="utf-8"))
    vlm = json.loads((OUT / "vlm.json").read_text(encoding="utf-8")) if (OUT / "vlm.json").exists() else {}
    summ = json.loads((OUT / "summary.json").read_text(encoding="utf-8")) if (OUT / "summary.json").exists() else {}
    css = """body{font:14px system-ui;margin:16px;background:#f4f4f4} table{border-collapse:collapse;background:#fff;margin:8px 0}
td,th{border:1px solid #ccc;padding:3px 6px;vertical-align:top} .x{color:#c60} .sk{color:#999} img.c{max-width:260px;max-height:260px;image-rendering:pixelated}
.pair{display:flex;gap:6px} .pane{flex:1;overflow:auto;height:80vh;border:1px solid #999;background:#fff} .pane img{width:var(--z,100%)}"""
    h = [f"<!doctype html><meta charset=utf-8><title>005c relettering</title><style>{css}</style><h1>005c re-lettering: look vs faithfulness</h1>",
         "<p>Variants: <b>lanczos</b> = original pixels (003a). <b>rl-&lt;font&gt;</b> = full re-letter. <b>-low</b> = only balloons where the 3 readers agree on &lt; 85% of words; <b>-conf</b> = only the others. <b>-lama</b> = LaMa inpaint instead of paper fill. <b>clean</b> = text erased, nothing typeset (mask check). Orange words = not in the page GT (reader error carried into the lettering, or GT-less text such as page numbers).</p>"]
    if summ:
        h.append("<h2>Summary (6 HR GT pages, 540 words, 84 diacritic words)</h2><table><tr>" + "".join(f"<th>{k}</th>" for k in summ["cols"]) + "</tr>")
        for r in summ["rows"]: h.append("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>")
        h.append("</table>")
    opts = "".join(f"<option>{v}</option>" for v in VAR_ORDER)
    h.append(f"<h2>Pages (synced scroll)</h2>zoom <input type=range min=50 max=400 value=100 oninput=\"document.querySelectorAll('.pane').forEach(p=>p.style.setProperty('--z',this.value+'%'))\">")
    for i in IDS:
        h.append(f"<h3>{i}</h3><div class=pair>")
        for side, v0 in (("L", "lanczos"), ("R", "rl-comicneue")):
            src = (enhance.LANCZOS_DIR / f"{i}.png").as_uri() if v0 == "lanczos" else f"cand/{v0}/{i}.png"
            h.append(f"<div style='flex:1'><select onchange=\"var im=this.parentNode.querySelector('img');im.src=this.value=='lanczos'?'{(enhance.LANCZOS_DIR / f'{i}.png').as_uri()}':'cand/'+this.value+'/{i}.png'\">"
                     + opts.replace(f"<option>{v0}</option>", f"<option selected>{v0}</option>") + f"</select><div class=pane onscroll=sync(this)><img src='{src}' loading=lazy></div></div>")
        h.append("</div>")
        if i in vlm.get("rl-comicneue", {}).get("pages", {}):
            h.append("<p>VLM read-back of rl-comicneue (+dict): " + colour_words(vlm["rl-comicneue"]["pages"][i]["dict"], set(bake.words(bake.gt_lines(i) or []))) + "</p>")
        gtset = set(bake.words(bake.gt_lines(i) or []))
        h.append("<table><tr><th>balloon</th><th>raw (nearest)</th><th>lanczos</th><th>clean</th><th>comicneue</th><th>shantell</th><th>patrick</th><th>lama+comicneue</th><th>read (fused, guarded, dict)</th><th>3 reader inputs</th></tr>")
        for key, e in sorted((k, e) for k, e in lay.items() if isinstance(e, dict) and e.get("id") == i):
            imgs = ["raw", "lanczos"] + ([] if e["gate"] else ["clean", "rl-comicneue", "rl-shantell", "rl-patrick", "rl-comicneue-lama"])
            cells = "".join(f"<td><img class=c src='crops/{key}_{v}.png'></td>" for v in imgs)
            if e["gate"]: cells += f"<td colspan=5 class=sk>not relettered: {H.escape(e['gate'])}</td>"
            L = e.get("comicneue", {})
            meta = f"agree {e['agree']:.2f}{' LOW' if e['low'] else ''}<br>mode {L.get('mode', '-')} bands {L.get('bands', '-')} / read lines {L.get('lines', '-')}" if e["agree"] is not None else ""
            cands = "<hr>".join(colour_words(c, gtset) for c in json.loads((OUT / "reads.json").read_text(encoding="utf-8"))[key]["cands"])
            h.append(f"<tr><td>{key}<br><small>{meta}</small></td>{cells}<td>{colour_words(e['text'], gtset)}</td><td><small>{cands}</small></td></tr>")
        h.append("</table>")
    h.append("<script>let busy=0;function sync(p){if(busy)return;busy=1;p.closest('.pair').querySelectorAll('.pane').forEach(o=>{if(o!==p){o.scrollTop=p.scrollTop;o.scrollLeft=p.scrollLeft}});busy=0}</script>")
    (OUT / "viewer.html").write_text("\n".join(h), encoding="utf-8")
    print("wrote", OUT / "viewer.html")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    {"read": cmd_read, "build": cmd_build, "vlm": cmd_vlm, "viewer": cmd_viewer, "summary": cmd_summary}[a[0]](a[1:])
