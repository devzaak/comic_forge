# Spike 010: glyph-reletter. Re-letter ONLY verified words with the letterer's own fused prototypes (009 bank_1),
# laid on the 009 template-DP cells (original baseline / spacing); every other pixel stays the 003a Lanczos page.
#   python reletter.py selftest           -> render / composite asserts on a synthetic block
#   python reletter.py build [variant..]  -> OUT/cand/<variant>/HR_*.png (GT pages) + OUT/build.json (words, timings)
#   python reletter.py vlm [variant..]    -> 005b read-back protocol (qwen3.5:9b on the page at 2x raw + dict) -> OUT/vlm.json
#   python reletter.py crops [variant..]  -> balloon-crop read-back of the blocks holding re-lettered words -> OUT/crops.json
#   python reletter.py score              -> OUT/results.json (read-back, diacritics, words changed / printed wrong / broken)
#   python reletter.py viewer             -> OUT/viewer.html
# GT (shared SrJudge, git-ignored) is read only in score and viewer.
import json, os, pickle, sys, time, base64
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
S = HERE.parent
for p in ("005a-ocr-readers", "005b-segment-enhance", "007a-tta-consensus-read", "008-glyph-bank", "009-synth-verify", "007b-grounded-correction"):
    sys.path.insert(0, str(S / p))
import bake, correct  # noqa: E402
import glyphbank as gb  # noqa: E402
import synth  # noqa: E402
import tta  # noqa: E402
import enhance  # noqa: E402

OUT = Path(r"C:\dev\tmp\comics\spikes\010-glyph-reletter"); OUT.mkdir(parents=True, exist_ok=True)
V9 = synth.OUT / "verify.pkl"
A7B = Path(r"C:\dev\tmp\comics\spikes\007b-grounded-correction\answers")
LZ = enhance.LANCZOS_DIR
TG = {t["Id"]: t for t in enhance.TARGETS}
GT_IDS = synth.GT_IDS
CAP, CW, CH, TOP = gb.CAP, gb.CW, gb.CH, gb.TOP
SAFE = ("qwen3.5_9b", "gemma4_26b", "qwen3.6_35b")   # 007b 0-broken setting: 3 models agree, lexicon word, H > 0.5
SAFE_H = 0.5
PSF_SRC = 0.6
INK_SOLID = 1.2     # solid stroke ink in paper units (block ink 90th pct 1.24; 1 = 2nd-pct colour inside text boxes)

# variant -> (word selection, glyph style)
VARIANTS = {
    "h0-soft":      ("h0", "soft"),       # unanimous 007a words, prototypes as fused (scan blur)
    "h0c-soft":     ("h0c", "soft"),      # + 007b agreed corrections
    "h0c-unsharp":  ("h0c", "unsharp"),
    "h0c-rl":       ("h0c", "rl"),        # Richardson-Lucy with the page PSF
    "h0c-pen":      ("h0c", "pen"),       # anti-aliased mass-preserving level set of the prototype (pen line)
    "h0c-erase":    ("h0c", "erase"),     # mask check: verified words erased, nothing drawn
    "h03c-rl":      ("h03c", "rl"),       # H <= 0.3 + corrections
    "all-rl":       ("all", "rl"),        # control: every located word, verified or not
}


# ---------------------------------------------------------------- word selection
def safe_corrections():
    """007b: pick changes a word only if all three models agree (forward order), pick is a lexicon word, H > 0.5."""
    As = []
    for m in SAFE:
        d = A7B / m
        As.append({f.stem: json.loads(f.read_text(encoding="utf-8")) for f in d.glob("*.json")})
    out = {}
    for k, a in As[0].items():
        if not all(k in B and B[k]["pick"] == a["pick"] for B in As[1:]): continue
        if a["pick"] == a["word"] or not (correct.freq(a["pick"]) > 0 or correct.known(a["pick"])): continue
        out[k] = a["pick"]
    return out


def lex(w): return correct.freq(w) > 0 or correct.known(w)


def selection(i, P, mode, corr):
    """Word index -> text to letter, for words on a located printed line (009 segs with a template-DP fit)."""
    sel = {}
    for sg in P["segs"]:
        if sg["fit"] is None: continue
        for j in sg["widx"]:
            w = P["words"][j]; k = f"{i}_{j:03d}"
            if mode == "all": sel[j] = corr.get(k, w[0]) if w[1] > SAFE_H else w[0]
            elif k in corr and w[1] > SAFE_H and mode.endswith("c"): sel[j] = corr[k]
            elif w[1] <= (0.0 if mode.startswith("h0") and not mode.startswith("h03") else 0.3) and lex(w[0]): sel[j] = w[0]
    return sel


# ---------------------------------------------------------------- glyph styles (never adds shape: all are monotone maps
# of the fused prototype, or a deconvolution with the scan PSF the bank was fused under)
def gauss(P, s): return cv2.GaussianBlur(P, (0, 0), s) if s > 0 else P


def style(P, kind, psf_canvas):
    Q = np.clip(P, 0, None).astype(np.float32)                   # ink units: 0 paper, 1 = lettering ink colour
    if kind == "soft": A = Q
    elif kind == "erase": A = 0 * Q
    elif kind == "unsharp": A = Q + 1.0 * (Q - gauss(Q, psf_canvas))
    elif kind == "rl":    # Richardson-Lucy with the scan PSF: mass-preserving, converges toward the pen line
        X = Q.copy() + 1e-3
        for _ in range(20): X = X * gauss(Q / np.maximum(gauss(X, psf_canvas), 1e-4), psf_canvas)
        A = X
    elif kind == "pen":   # level set of the prototype whose area equals its ink mass / solid-ink density (mass-preserving)
        area = Q.sum() / INK_SOLID
        t = np.sort(Q.ravel())[::-1][min(int(area), Q.size - 1)]
        A = 1 / (1 + np.exp(-(Q - t) / (0.08 * max(t, 0.05))))
    return np.clip(A, 0, 1).astype(np.float32)


# ---------------------------------------------------------------- render one line's selected words onto the archival page
def arch_grid(reg, F, X0, Y0):
    """Archival pixel grid of an archival-px region (x0, y0, x1, y1) -> block coords (cv2.resize centre convention)."""
    x0, y0, x1, y1 = reg
    U, Vv = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    return (U + 0.5) / F - 0.5 - X0, (Vv + 0.5) / F - 0.5 - Y0


def render_arch(glyphs, protos, reg, F, X0, Y0):
    """Max-composite of each glyph's styled prototype through its canvas->block map, sampled on the archival grid."""
    u, v = arch_grid(reg, F, X0, Y0)
    A = np.zeros(u.shape, np.float32)
    for c, M in glyphs:
        if c == " ": continue
        Mi = cv2.invertAffineTransform(M)
        X = (Mi[0, 0] * u + Mi[0, 1] * v + Mi[0, 2]).astype(np.float32)
        Y = (Mi[1, 0] * u + Mi[1, 1] * v + Mi[1, 2]).astype(np.float32)
        A = np.maximum(A, cv2.remap(protos(c) if callable(protos) else protos[c], X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    return np.clip(A, 0, 1)


def paper_fill(img, mask, k, paper_ok=None):
    """Fill masked pixels by a normalised blur of the surrounding *paper* pixels (005c paper fill, no grain); where no
    paper is near, the box's paper median."""
    keep = (1 - mask.astype(np.float32)) * (1 if paper_ok is None else paper_ok.astype(np.float32))
    out = img.astype(np.float32).copy()
    med = np.median(out[keep > 0], 0) if (keep > 0).any() else np.percentile(out.reshape(-1, 3), 90, 0)
    num = cv2.GaussianBlur(out * keep[..., None], (0, 0), k); den = cv2.GaussianBlur(keep, (0, 0), k)[..., None]
    fill = (num + 0.05 * med) / (den + 0.05)
    return np.where(mask[..., None] > 0, fill, out)


def letter_line(page, blk, s, f, ws_line, sel_pos, chars_override, protos, F, ink_bgr, refine_obs=os.environ.get("REFINE", "1") == "1", bank=None):
    """Re-letter the selected words (positions in ws_line) of one printed line. Returns per-word info."""
    X0, Y0 = blk["x0"], blk["y0"]; cap = s["yb"] - s["yt"]
    chars = synth.line_chars(chars_override)
    G = list(zip(chars, synth.glyph_maps(f, s, chars)))
    spans = synth.word_spans(chars_override)
    info = []
    H, W = page.shape[:2]
    for wpos in sel_pos:
        a, b = spans[wpos]
        xl, xr = f["cuts_src"][a], f["cuts_src"][b]
        yt = s["yt"] + f["dy"] * cap
        # pose refinement of this word's glyphs against the observed ink (009 refine, soft bank prototypes)
        if refine_obs and bank is not None:
            reg_b = synth.region_of(f, s, a, b, blk)
            obs = synth.obs_of(blk, s, reg_b)
            near = [k for k, (ch, M) in enumerate(G) if reg_b[0] - cap <= M[0, 2] + CW / 2 * M[0, 0] <= reg_b[2] + cap]
            mov = [q for q, k in enumerate(near) if a <= k < b]
            prot = synth.blurred(bank.proto, 0.5, cap, bank.width)
            _, Gr = synth.refine(obs, reg_b, [G[k] for k in near], mov, prot)
            for q, k in enumerate(near): G[k] = tuple(Gr[q])
        # erase box: the word's cells +-0.12 cap, accent zone .. just below baseline, letter ink only, never into the
        # neighbouring printed lines' cap bands
        ex0, ex1 = xl - 0.12 * cap, xr + 0.12 * cap
        ey0, ey1 = yt - 0.42 * cap, yt + 1.18 * cap
        for o in blk["slots"]:   # slot bands are cap+margin and nearly touch (pitch ~1.04 slot cap on dense balloons)
            if o is s or min(o["x1"], ex1) <= max(o["x0"], ex0): continue
            if o["yb"] <= s["yt"] + 0.5 * cap: ey0 = max(ey0, o["yb"])
            if o["yt"] >= s["yb"] - 0.5 * cap: ey1 = min(ey1, o["yt"] + 0.1 * cap)
        R = (max(0, int(np.floor((ex0 + X0) * F))), max(0, int(np.floor((ey0 + Y0) * F))),
             min(W, int(np.ceil((ex1 + X0) * F))), min(H, int(np.ceil((ey1 + Y0) * F))))
        if R[2] - R[0] < 4 or R[3] - R[1] < 4: continue
        # letter-ink mask at block res (removes outline / art) -> archival, dilated by ~0.4 src px
        # window = whole printed line +-1 cap, so an outline touching the word is seen at its full width (> 3 cap)
        lm = gb.letter_ink(blk["ink"], max(0, int(s["x0"] - cap)), min(blk["ink"].shape[1], int(np.ceil(s["x1"] + cap))), s["yt"], s["yb"])
        u, v = arch_grid(R, F, X0, Y0)
        lm_a = cv2.remap(lm, u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
        roi = page[R[1]:R[3], R[0]:R[2]].astype(np.float32)
        # erase = source letter ink > 0.3 (block ink units), bilinear to archival, grown ~0.5 src px; outline/art kept
        ink_a = cv2.remap(blk["ink"].astype(np.float32), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # ... restricted to the support of this word's own glyphs at the refined pose (soft prototypes > 0.08, grown
        # ~0.6 src px), so punctuation / neighbour-word ink the reader text does not contain is kept
        sup = render_arch([G[k] for k in range(a, b)], synth.blurred(bank.proto, 0.0, cap, bank.width), R, F, X0, Y0) > 0.08
        sup = cv2.dilate(sup.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.6 * F) + 1,) * 2))
        dark = ((ink_a > 0.3) & (lm_a > 0) & (sup > 0)).astype(np.uint8)
        dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.5 * F) + 1,) * 2)) & (lm_a > 0)
        filled = paper_fill(roi, dark, max(1.5, 0.6 * F), paper_ok=ink_a < 0.2)
        # glyphs of this word only
        A = render_arch([G[k] for k in range(a, b)], protos, R, F, X0, Y0)
        A = A * (lm_a > 0)                       # never paint over outline/art pixels
        new = filled * (1 - A[..., None]) + ink_bgr[None, None, :] * A[..., None]
        page[R[1]:R[3], R[0]:R[2]] = np.clip(new, 0, 255).astype(np.uint8)
        info.append({"wpos": wpos, "box": R})
    return info


def ink_colour(page, P, i):
    """Lettering ink colour: 2nd percentile (by gray) of archival pixels inside the page's located line bands."""
    F = TG[i]["Factor"]; px = []
    for sg in P["segs"]:
        blk = P["blocks"][sg["key"]]; s = blk["slots"][sg["sj"]]
        x0, x1 = int((s["x0"] + blk["x0"]) * F), int((s["x1"] + blk["x0"]) * F)
        y0, y1 = int((s["yt"] + blk["y0"]) * F), int((s["yb"] + blk["y0"]) * F)
        px.append(page[y0:y1, x0:x1].reshape(-1, 3))
    px = np.concatenate(px) if px else page.reshape(-1, 3)
    g = px.astype(np.float32).mean(1); return px[g <= np.percentile(g, 2)].astype(np.float32).mean(0)


def build_page(i, P, sel, kind, bank, protos_cache):
    t0 = time.perf_counter()
    page = cv2.imread(str(LZ / f"{i}.png")); F = TG[i]["Factor"]
    ink = ink_colour(page, P, i)
    words = P["words"]; done = []
    for sg in P["segs"]:
        f = sg["fit"]
        if f is None: continue
        blk = P["blocks"][sg["key"]]; s = blk["slots"][sg["sj"]]
        orig = [words[j][0] for j in sg["widx"]]
        new = [sel.get(j, w) for j, w in zip(sg["widx"], orig)]
        pos = [q for q, j in enumerate(sg["widx"]) if j in sel and all(c in bank.p for c in sel[j])]
        if not pos: continue
        if new != orig:   # a corrected word changes the cell layout: re-fit the line at the original pose (009 fit_line)
            f = synth.fit_line(blk, s, synth.line_chars(new), bank, dys=(f["dy"],), scales=(f["scale"],)) or f
        cap = s["yb"] - s["yt"]
        psf_c = PSF_SRC * CAP / cap    # scan PSF in canvas px (009 per-page PSF 0.5-0.75 src px)
        protos = {c: protos_cache.setdefault((c, kind), style(synth.clean_proto(bank.proto(c), bank.width(c)), kind, psf_c)) for c in set("".join(new))
                  if c in bank.p}
        for d in letter_line(page, blk, s, f, new, pos, new, protos, F, ink, bank=bank):
            j = sg["widx"][d["wpos"]]
            done.append({"j": j, "text": new[d["wpos"]], "orig": words[j][0], "H": float(words[j][1]), "box": d["box"]})
    return page, done, (time.perf_counter() - t0)


def cmd_build(names):
    V = pickle.load(open(V9, "rb")); bank = synth.load_bank(2); corr = safe_corrections()
    print(f"007b safe corrections: {len(corr)}", flush=True)
    names = names or list(VARIANTS)
    B = json.loads((OUT / "build.json").read_text(encoding="utf-8")) if (OUT / "build.json").exists() else {}
    cache = {}
    for name in names:
        mode, kind = VARIANTS[name]
        d = OUT / "cand" / name; d.mkdir(parents=True, exist_ok=True); B[name] = {}
        for i in GT_IDS:
            sel = selection(i, V[i], mode, corr)
            page, done, sec = build_page(i, V[i], sel, kind, bank, cache)
            cv2.imwrite(str(d / f"{i}.png"), page, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            B[name][i] = {"words": done, "s": sec, "n_words": len(V[i]["words"])}
            print(f"{name} {i}: {len(done)} words re-lettered ({sum(w['text'] != w['orig'] for w in done)} corrected) {sec:.1f}s", flush=True)
    (OUT / "build.json").write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_vlm(names):
    enhance.OUT = OUT
    enhance.cmd_vlm(names or list(VARIANTS))


# ---------------------------------------------------------------- scoring (GT only here)
def cmd_score(_):
    B = json.loads((OUT / "build.json").read_text(encoding="utf-8")); Vl = json.loads((OUT / "vlm.json").read_text(encoding="utf-8"))
    res = {}
    base = Vl["lanczos"]
    for name in ["lanczos", "jpeg90"] + [n for n in VARIANTS if n in Vl]:
        v = Vl[name]; r = {"vlm_dict": v["dict"]["recall"], "vlm_dict_dia": v["dict"]["dia"], "vlm_plain": v["plain"]["recall"], "invented": v["dict"]["invented"]}
        if name in B:
            ws = [(i, w) for i, p in B[name].items() for w in p["words"]]
            gts = {i: set(bake.words(bake.gt_lines(i))) for i in GT_IDS}
            r["lettered"] = len(ws); r["corrected"] = sum(w["text"] != w["orig"] for _, w in ws)
            r["printed_wrong"] = [w["text"] for i, w in ws if w["text"] not in gts[i]]
            r["printed_dia"] = sum(any(c in "ČĆŽŠĐ" for c in w["text"]) for _, w in ws)
            r["s_page"] = float(np.mean([p["s"] for p in B[name].values()]))
            # broken: GT words the read-back hit on the original page but misses on this one (per page, multiset)
            br, gain = [], []
            for i in GT_IDS:
                m0 = set(base["pages"][i]["dict_s"]["missed"]); m1 = set(v["pages"][i]["dict_s"]["missed"])
                br += [(i, x) for x in m1 - m0]; gain += [(i, x) for x in m0 - m1]
            r["broken"] = br; r["gained"] = gain
        res[name] = r
        print(f"{name:<12} VLM+dict {r['vlm_dict']:.1%} dia {r['vlm_dict_dia']} inv {r['invented']}"
              + (f" | lettered {r['lettered']} corr {r['corrected']} printed-wrong {len(r['printed_wrong'])} dia-words {r['printed_dia']}"
                 f" | read-back broken {len(r['broken'])} gained {len(r['gained'])} | {r['s_page']:.1f} s/page" if "lettered" in r else ""), flush=True)
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- balloon-crop read-back (local, no page-level chaos)
CROP_VARS = ["lanczos", "jpeg90", "h0c-soft", "h0c-unsharp", "h0c-pen", "h0c-rl"]


def var_page(name, i):
    if name == "lanczos": return cv2.imread(str(LZ / f"{i}.png"))
    if name == "jpeg90":   # noise control: same content, a tiny pixel perturbation
        return cv2.imdecode(cv2.imencode(".jpg", cv2.imread(str(LZ / f"{i}.png")), [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1)
    return cv2.imread(str(OUT / "cand" / name / f"{i}.png"))


def cmd_crops(names):
    """Each balloon block holding h0c re-lettered words: crop (block box + 0.5 cap) from each variant, INTER_AREA to 2x raw,
    qwen3.5:9b with 005a PROMPT_CROP, + dict. Score (GT used here only): of the re-lettered words that are page-GT words,
    how many the crop read contains (multiset), and the same for every other GT-page word in the crop read."""
    V = pickle.load(open(V9, "rb")); B = json.loads((OUT / "build.json").read_text(encoding="utf-8"))
    names = names or CROP_VARS
    d = OUT / "crops"; d.mkdir(exist_ok=True)
    res = {n: {"hit": 0, "n": 0, "dia_hit": 0, "dia_n": 0, "ms": []} for n in names}
    rows = []
    for i in GT_IDS:
        P = V[i]; F = TG[i]["Factor"]; gt = set(bake.words(bake.gt_lines(i)))
        key_of = {j: sg["key"] for sg in P["segs"] if sg["fit"] for j in sg["widx"]}
        by = {}
        for w in B["h0c-soft"][i]["words"]: by.setdefault(key_of[w["j"]], []).append(w["text"])
        pages = {n: var_page(n, i) for n in names}
        for key, ws in by.items():
            blk = P["blocks"][key]; h, wd = blk["ink"].shape; cap = np.median([s["yb"] - s["yt"] for s in blk["slots"]])
            x0, y0 = max(0, blk["x0"] - 0.5 * cap), max(0, blk["y0"] - 0.5 * cap)
            x1, y1 = blk["x0"] + wd + 0.5 * cap, blk["y0"] + h + 0.5 * cap
            want = [w for w in ws if w in gt]
            row = {"key": key, "words": ws}
            for n in names:
                im = pages[n][int(y0 * F):int(np.ceil(y1 * F)), int(x0 * F):int(np.ceil(x1 * F))]
                im = cv2.resize(im, (max(8, int(2 * (x1 - x0))), max(8, int(2 * (y1 - y0)))), interpolation=cv2.INTER_AREA)
                png = d / f"{n}_{key}.png"; cv2.imwrite(str(png), im)
                c = png.with_suffix(".qwen35-9b.json")
                if c.exists(): j = json.loads(c.read_text(encoding="utf-8"))
                else:
                    t0 = time.perf_counter(); txt = bake.clean(bake.ollama_read("qwen3.5:9b", png, bake.PROMPT_CROP))
                    j = {"text": txt, "ms": (time.perf_counter() - t0) * 1000}; c.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
                got = bake.words(correct.fix_text(j["text"], correct.fix_word_dict).splitlines())
                pool = list(got); hit = []
                for w in want:
                    if w in pool: pool.remove(w); hit.append(w)
                r = res[n]; r["hit"] += len(hit); r["n"] += len(want); r["ms"].append(j["ms"])
                dw = [w for w in want if any(ch in "ČĆŽŠĐ" for ch in w)]; r["dia_n"] += len(dw); r["dia_hit"] += sum(w in hit for w in dw)
                row[n] = {"text": j["text"], "missed": [w for w in want if w not in hit]}
            rows.append(row)
        print(i, {n: f"{r['hit']}/{r['n']}" for n, r in res.items()}, flush=True)
    for n, r in res.items():
        r["rate"] = r["hit"] / max(r["n"], 1); r["ms"] = float(np.median(r["ms"]))
        print(f"CROP {n:<12} re-lettered GT words read {r['hit']}/{r['n']} ({r['rate']:.1%}) dia {r['dia_hit']}/{r['dia_n']}", flush=True)
    (OUT / "crops.json").write_text(json.dumps({"res": res, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- viewer
def cmd_viewer(_):
    import html as Hh
    R = json.loads((OUT / "results.json").read_text(encoding="utf-8")); B = json.loads((OUT / "build.json").read_text(encoding="utf-8"))
    Vl = json.loads((OUT / "vlm.json").read_text(encoding="utf-8"))
    names = [n for n in VARIANTS if n in B]
    def b64(img, q=88): return base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1]).decode()
    s = ["<html><meta charset=utf-8><title>010 glyph-reletter</title><style>body{font:13px sans-serif;margin:16px;background:#f4f4f4}"
         "table{border-collapse:collapse;background:#fff}td,th{border:1px solid #ccc;padding:2px 6px}.w{color:#c60;font-weight:bold}"
         ".pair{display:flex;gap:6px;overflow:auto}.pair div{flex:1}.pair img{width:100%;image-rendering:auto}.card{display:inline-block;background:#fff;"
         "border:1px solid #aaa;margin:3px;padding:3px;vertical-align:top}.card img{height:90px;image-rendering:pixelated}</style>"
         "<h1>Spike 010: glyph re-letter (verified words, letterer's own prototypes)</h1>"]
    s.append("<table><tr><th>variant</th><th>VLM+dict</th><th>dia /84</th><th>VLM plain</th><th>invented</th><th>lettered</th><th>corrected</th>"
             "<th>printed not in GT</th><th>read-back broken / gained</th><th>s/page</th></tr>")
    for n, r in R.items():
        s.append(f"<tr><td>{n}</td><td><b>{r['vlm_dict']:.1%}</b></td><td>{r['vlm_dict_dia']}</td><td>{r['vlm_plain']:.1%}</td><td>{r['invented']}</td>"
                 + (f"<td>{r['lettered']}</td><td>{r['corrected']}</td><td class=w>{len(r['printed_wrong'])}: {Hh.escape(' '.join(r['printed_wrong'][:25]))}</td>"
                    f"<td>{len(r['broken'])} / {len(r['gained'])}</td><td>{r['s_page']:.1f}</td>" if "lettered" in r else "<td colspan=5>original pixels</td>") + "</tr>")
    s.append("</table><p>jpeg90 = noise control (Lanczos page re-encoded JPEG q90: no visible change). Page-level read-back moves single pages by +-7-9 words on it.</p>")
    if (OUT / "crops.json").exists():
        C = json.loads((OUT / "crops.json").read_text(encoding="utf-8"))["res"]
        s.append("<h2>Balloon-crop read-back (blocks holding h0c re-lettered words; qwen3.5:9b PROMPT_CROP at 2x raw + dict)</h2><table><tr><th>variant</th><th>re-lettered GT words read</th><th>dia</th><th>s/crop</th></tr>"
                 + "".join(f"<tr><td>{n}</td><td><b>{r['hit']}/{r['n']} ({r['rate']:.1%})</b></td><td>{r['dia_hit']}/{r['dia_n']}</td><td>{r['ms'] / 1000:.1f}</td></tr>" for n, r in C.items()) + "</table>")
    s.append("<p>Side by side: original Lanczos, then each variant at the same place (archival px).</p>")
    for i in GT_IDS:
        lz = cv2.imread(str(LZ / f"{i}.png")); F = TG[i]["Factor"]
        s.append(f"<h2>{i}</h2>")
        # side-by-side of the densest region: bounding box of lettered words of the first variant, clipped to 1400 px
        ws = B[names[1] if len(names) > 1 else names[0]][i]["words"]
        if ws:
            bx = np.array([w["box"] for w in ws]); x0, y0 = bx[:, 0].min(), bx[:, 1].min(); x1, y1 = bx[:, 2].max(), bx[:, 3].max()
            y1 = min(y1, y0 + 900); x1 = min(x1, x0 + 1600)
            imgs = [("original (Lanczos)", lz)] + [(n, cv2.imread(str(OUT / "cand" / n / f"{i}.png"))) for n in names]
            s.append("<div class=pair>" + "".join(f"<div><b>{n}</b><br><img src='data:image/jpeg;base64,{b64(im[y0:y1, x0:x1])}'></div>" for n, im in imgs[:4]) + "</div>")
            s.append("<div class=pair>" + "".join(f"<div><b>{n}</b><br><img src='data:image/jpeg;base64,{b64(im[y0:y1, x0:x1])}'></div>" for n, im in imgs[4:]) + "</div>")
        gt = set(bake.words(bake.gt_lines(i)))
        s.append("<p>Word cards (original | h0c-soft | h0c-pen); orange = printed word not in page GT</p>")
        cs = cv2.imread(str(OUT / "cand" / "h0c-soft" / f"{i}.png")); cp = cv2.imread(str(OUT / "cand" / "h0c-pen" / f"{i}.png"))
        for w in B.get("h0c-pen", {}).get(i, {}).get("words", [])[:60]:
            x0, y0, x1, y1 = w["box"]
            strip = np.hstack([im[y0:y1, x0:x1] for im in (lz, cs, cp) if im is not None])
            cl = "" if w["text"] in gt else " class=w"
            s.append(f"<div class=card><img src='data:image/jpeg;base64,{b64(strip)}'><br><span{cl}>{Hh.escape(w['text'])}</span>"
                     + (f" (was {Hh.escape(w['orig'])})" if w["text"] != w["orig"] else "") + f" H={w['H']:.2f}</div>")
        s.append("<details><summary>read-back text: original vs h0c-pen</summary><table><tr><td><pre>"
                 + Hh.escape(Vl["lanczos"]["pages"][i]["dict"]) + "</pre></td><td><pre>" + Hh.escape(Vl.get("h0c-pen", Vl["lanczos"])["pages"][i]["dict"]) + "</pre></td></tr></table></details>")
    (OUT / "viewer.html").write_text("".join(s), encoding="utf-8")
    print("viewer", OUT / "viewer.html")


# ---------------------------------------------------------------- selftest
def _selftest():
    P = np.zeros((CH, CW), np.float32); P[TOP:TOP + CAP, CW // 2 - 4:CW // 2 + 4] = INK_SOLID
    for k in ("soft", "unsharp", "rl", "pen", "erase"):
        A = style(gauss(P, 3), k, 3.0)
        assert A.max() <= 1 and A.min() >= 0, k
        assert k == "erase" or A[TOP + CAP // 2, CW // 2] > 0.7, (k, A[TOP + CAP // 2, CW // 2])   # stroke centre is ink
        assert A[TOP + CAP // 2, 2] < 0.05, k                                        # far paper stays paper
    pen = style(gauss(P, 3), "pen", 3.0)
    w = (pen[TOP + CAP // 2] > 0.5).sum()
    assert 6 <= w <= 11, w            # mass-preserving level set keeps a solid 8 px stroke 8 px wide
    img = np.full((20, 20, 3), 200, np.uint8); img[8:12, 8:12] = 20
    m = np.zeros((20, 20), np.uint8); m[7:13, 7:13] = 1
    f = paper_fill(img, m, 3)
    assert abs(f[10, 10].mean() - 200) < 2
    print("selftest ok")


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("selftest", [])
    {"selftest": lambda a: _selftest(), "build": cmd_build, "vlm": cmd_vlm, "crops": cmd_crops, "score": cmd_score, "viewer": cmd_viewer}[cmd](args)
