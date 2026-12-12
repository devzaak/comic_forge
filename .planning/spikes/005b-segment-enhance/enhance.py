# Spike 005b: segment-wise text enhancement. Text regions get a text-specific treatment, art stays Lanczos.
#   python enhance.py cand [names...]        -> OUT/cand/<name>/<Id>.png at DstW x DstH (SrJudge contract) + timing.json
#   python enhance.py vlm  [names...]        -> qwen3.5:9b (005a best) page read at l2 scale + dict pass, OUT/vlm.json
#   python enhance.py ink  [names...]        -> added/removed ink vs Lanczos inside text regions, OUT/ink.json
#   python enhance.py guard <name>           -> OCR-before-upscale guard: per balloon, keep <name> only if the VLM
#                                               reads it the same as the raw crop (005a cache), else Lanczos
#   python enhance.py viewer                 -> OUT/viewer.html (summary + balloon crop gallery + VLM text)
# Segmentation is classical: union of PP-OCR line boxes (8 cached detector runs from 003a, via 005a bake.line_boxes),
# padded and feathered. Text-SR models: Swin2SR x2 (generic) and a text fine-tune of it (both Apache-2.0, HF).
import json, os, sys, time
from pathlib import Path
import cv2, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "005a-ocr-readers"))
import bake, correct  # noqa: E402  (005a reader + dictionary code)

OUT = Path(r"C:\dev\tmp\comics\spikes\005b-segment-enhance")
INP = bake.INP
LANCZOS_DIR = Path(r"C:\dev\tmp\comics\spikes\003a-sr-classical\cand\lanczos")
TARGETS = json.loads((INP / "targets.json").read_text())
L4 = cv2.INTER_LANCZOS4


# ---------------------------------------------------------------- segmentation
def text_mask(t, img):
    """Soft text-region mask at source res (float 0..1): padded line boxes, feathered. Returns mask, boxes, med h."""
    H, W = img.shape[:2]
    boxes = text_boxes(t, img)
    m = np.zeros((H, W), np.uint8)
    hs = [b[3] - b[1] for b in boxes] or [10]
    h = float(np.median(hs))
    for x0, y0, x1, y1 in boxes:
        p = 0.35 * (y1 - y0)
        cv2.rectangle(m, (int(x0 - p), int(y0 - p)), (int(np.ceil(x1 + p)), int(np.ceil(y1 + p))), 255, -1)
    soft = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), max(1.0, 0.25 * h))
    return np.clip(soft * 1.5, 0, 1), boxes, h


def text_boxes(t, img):
    """005a line boxes minus detector false positives on art: a lettering box must be confirmed by a second detector
    run (IoU > 0.5) and be mostly paper (lettering sits in white balloons/captions; hatching does not)."""
    boxes = bake.line_boxes(t["Id"], t["Factor"])
    g = gray(img); paper = np.percentile(g, 95)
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


def blocks(t, img):
    H, W = img.shape[:2]
    return [[max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])] for b in bake.cluster_lines(bake.line_boxes(t["Id"], t["Factor"]))]


# ---------------------------------------------------------------- text treatments (return full-size BGR at target)
def up(img, t): return cv2.resize(img, (t["DstW"], t["DstH"]), interpolation=L4)


def gray(img): return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def sauvola(g, win, k=0.2, R=128.0):
    win = int(win) | 1
    m = cv2.boxFilter(g, -1, (win, win)); m2 = cv2.boxFilter(g * g, -1, (win, win))
    s = np.sqrt(np.maximum(m2 - m * m, 0))
    return m * (1 + k * (s / R - 1))


def soft_bin(g, T, width):
    """Anti-aliased binarisation: ink 0 / paper 255 with a smooth ramp of +-width grey levels around T."""
    return np.clip(127.5 + (g - T) * (127.5 / width), 0, 255)


def to_bgr(g): return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def t_levels(img, t, h):
    """Local levels stretch on Lanczos: paper -> white, ink -> black, colour of paper removed (LAB L stretch)."""
    u = up(img, t)
    lab = cv2.cvtColor(u, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]; win = int(6 * h * t["Factor"]) | 1
    hi = cv2.dilate(L, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win // 3 | 1, win // 3 | 1)))  # local paper level
    hi = cv2.blur(hi, (win, win))
    lo = np.percentile(L, 2)
    lab[..., 0] = np.clip((L - lo) / np.maximum(hi - lo, 30) * 255, 0, 255)
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 0.3
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def t_clahe(img, t, h):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return up(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), t)


def t_bin_up(img, t, h):
    """Sauvola at source, then Lanczos upscale of the binary (binarise-then-upscale)."""
    g = gray(img)
    b = np.where(g > sauvola(g, 2 * h), 255.0, 0.0).astype(np.float32)
    return to_bgr(cv2.resize(b, (t["DstW"], t["DstH"]), interpolation=L4))


def up_bin_gray(img, t, h, k=0.2):
    g = cv2.resize(gray(img), (t["DstW"], t["DstH"]), interpolation=L4)
    return g, sauvola(g, 2 * h * t["Factor"], k)


def t_up_bin(img, t, h):
    """Lanczos upscale, then Sauvola at target with an anti-aliased ramp (upscale-then-binarise)."""
    g, T = up_bin_gray(img, t, h)
    return to_bgr(soft_bin(g, T, 12))


def t_vector(img, t, h, mask=None, art=False, s=2.0):
    """Potrace (potracer, pure-Python port) of an s x source binary, rendered anti-aliased at the archival size."""
    import potrace
    g = cv2.resize(gray(img), None, fx=s, fy=s, interpolation=L4)
    T = sauvola(g, 2 * h * s)
    ink = g < T
    if mask is not None:  # trace only inside text regions (speed); outside is replaced by Lanczos anyway
        ink &= cv2.resize(mask, (ink.shape[1], ink.shape[0])) > 0.01
    plist = potrace.Bitmap(~ink).trace(  # potracer traces falsy pixels
        turdsize=2 if not art else 4, alphamax=1.0, opticurve=True, opttolerance=0.2)
    S = 8  # 3 fractional bits for fillPoly
    sc = t["DstW"] / ink.shape[1] * S
    polys = []
    for curve in plist:
        P = lambda q: np.array([q.x, q.y])  # x = column, y = row
        pts, p0 = [], P(curve.start_point)
        for seg in curve:
            p1 = P(seg.end_point)
            if seg.is_corner:
                pts += [P(seg.c), p1]
            else:
                c1, c2 = P(seg.c1), P(seg.c2)
                for u in np.linspace(0, 1, 12)[1:]:
                    pts.append((1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * c1 + 3 * (1 - u) * u * u * c2 + u ** 3 * p1)
            p0 = p1
        polys.append(np.round(np.array(pts) * sc).astype(np.int32))
    out = np.full((t["DstH"], t["DstW"]), 255, np.uint8)
    if polys: cv2.fillPoly(out, polys, 0, cv2.LINE_AA, shift=3)  # even-odd over all curves gives holes
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


_sr = {}
def swin(img, repo, passes=1):
    import torch
    from transformers import Swin2SRForImageSuperResolution
    if repo not in _sr:
        _sr[repo] = Swin2SRForImageSuperResolution.from_pretrained(str(OUT / "models" / repo)).cuda().eval()
    m = _sr[repo]
    x = img
    for _ in range(passes):
        x = swin_tiled(m, x)
    return x


def swin_tiled(m, x, T=96, O=16):
    """x2 on fixed 96 px tiles with 16 px overlap (full-page attention overflows 12 GB); centre crops are stitched."""
    import torch
    H, W = x.shape[:2]
    xp = cv2.copyMakeBorder(x, O, O + T, O, O + T, cv2.BORDER_REFLECT)
    out = np.zeros((2 * H, 2 * W, 3), np.uint8)
    for y in range(0, H, T):
        for xx in range(0, W, T):
            tile = xp[y:y + T + 2 * O, xx:xx + T + 2 * O]
            ten = torch.from_numpy(tile[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(255).cuda()
            with torch.no_grad():
                r = m(pixel_values=ten).reconstruction.clamp(0, 1)  # range guard (003b)
            r = (r[0].permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).round().astype(np.uint8)
            c = r[2 * O:2 * O + 2 * T, 2 * O:2 * O + 2 * T]
            hh, ww = min(2 * T, 2 * H - 2 * y), min(2 * T, 2 * W - 2 * xx)
            out[2 * y:2 * y + hh, 2 * xx:2 * xx + ww] = c[:hh, :ww]
    return out


def t_swin(repo, passes):
    def f(img, t, h): return up(swin(img, repo, passes), t)
    return f


TEXT_SR = "clark-swin2sr-lightweight-x2-textstudy"
GEN_SR = "swin2SR-lightweight-x2-64"
METHODS = {
    "seg-levels": t_levels,
    "seg-clahe": t_clahe,
    "seg-bin-up": t_bin_up,
    "seg-up-bin": t_up_bin,
    "seg-vector": t_vector,
    "seg-textsr": t_swin(TEXT_SR, 1),
    "seg-textsr4": t_swin(TEXT_SR, 2),
    "seg-gensr": t_swin(GEN_SR, 1),
    "seg-textsr+up-bin": None,  # composed below
}


def t_textsr_upbin(img, t, h):
    g = cv2.resize(gray(swin(img, TEXT_SR, 1)), (t["DstW"], t["DstH"]), interpolation=L4)
    return to_bgr(soft_bin(g, sauvola(g, 2 * h * t["Factor"]), 12))


METHODS["seg-textsr+up-bin"] = t_textsr_upbin


def composite(art, text, mask, t):
    a = cv2.resize(mask, (t["DstW"], t["DstH"]), interpolation=cv2.INTER_LINEAR)[..., None]
    return (art.astype(np.float32) * (1 - a) + text.astype(np.float32) * a).round().astype(np.uint8)


def cmd_cand(names):
    names = names or list(METHODS) + ["vector-all"]
    for name in names:
        d = OUT / "cand" / name; d.mkdir(parents=True, exist_ok=True)
        timing = {}
        for t in TARGETS:
            img = cv2.imread(str(INP / f"{t['Id']}.png"))
            t0 = time.perf_counter()
            mask, _, h = text_mask(t, img)
            art = up(img, t)
            if name == "vector-all":  # side check: line-art vectorisation of the whole page, no segmentation
                out = t_vector(img, t, h, art=True)
            else:
                out = composite(art, t_vector(img, t, h, mask, s=4.0 if name.endswith("4") else 2.0) if name.startswith("seg-vector") else METHODS[name](img, t, h), mask, t)
            timing[t["Id"]] = (time.perf_counter() - t0) * 1000
            cv2.imwrite(str(d / f"{t['Id']}.png"), out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            print(f"{name} {t['Id']} {timing[t['Id']]:.0f} ms", flush=True)
        (d / "timing.json").write_text(json.dumps(timing, indent=1))
    # mask overlay for the viewer
    md = OUT / "masks"; md.mkdir(exist_ok=True)
    for t in TARGETS:
        img = cv2.imread(str(INP / f"{t['Id']}.png"))
        mask, _, _ = text_mask(t, img)
        ov = img.copy(); ov[..., 2] = np.maximum(ov[..., 2], (mask * 255).astype(np.uint8))
        cv2.imwrite(str(md / f"{t['Id']}.png"), ov)


# ---------------------------------------------------------------- VLM judge (005a best: qwen3.5:9b l2 page + dict)
def cand_dir(name):
    """003a dirs (lanczos, linear, cubic, ...) serve as baseline and noise controls."""
    d = OUT / "cand" / name
    return d if d.exists() else LANCZOS_DIR.parent / name


def l2_page(name, i):
    """Archival page -> 2x raw (005a's best input scale for qwen3.5:9b), INTER_AREA so nothing is added."""
    p = OUT / "vlm_imgs" / f"{name}_{i}_l2.png"
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        t = next(t for t in TARGETS if t["Id"] == i)
        cv2.imwrite(str(p), cv2.resize(cv2.imread(str(cand_dir(name) / f"{i}.png")), (2 * t["SrcW"], 2 * t["SrcH"]), interpolation=cv2.INTER_AREA))
    return p


def vlm_read(png, prompt=bake.PROMPT_PAGE):
    c = png.with_suffix(".qwen35-9b.json")
    if c.exists(): return json.loads(c.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    text = bake.clean(bake.ollama_read("qwen3.5:9b", png, prompt))
    j = {"text": text, "ms": (time.perf_counter() - t0) * 1000}
    c.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    return j


GT_IDS = [i for i in bake.IDS if bake.gt_lines(i)]


def cmd_vlm(names):
    names = ["lanczos"] + [n for n in (names or sorted(p.name for p in (OUT / "cand").iterdir())) if n != "lanczos"]
    res = json.loads((OUT / "vlm.json").read_text(encoding="utf-8")) if (OUT / "vlm.json").exists() else {}
    for name in names:
        rows = {}
        for i in GT_IDS:
            j = vlm_read(l2_page(name, i))
            gt = bake.gt_lines(i)
            fixed = correct.fix_text(j["text"], correct.fix_word_dict)
            rows[i] = {"text": j["text"], "dict": fixed, "ms": j["ms"],
                       "plain": {k: v for k, v in bake.score_text(j["text"].splitlines(), gt).items() if k in ("hits", "gt_words", "dia_hits", "dia_total", "invented", "cer")},
                       "dict_s": {k: v for k, v in bake.score_text(fixed.splitlines(), gt).items() if k in ("hits", "gt_words", "dia_hits", "dia_total", "invented", "cer", "missed")}}
        def agg(k):
            G = sum(r[k]["gt_words"] for r in rows.values()); Hh = sum(r[k]["hits"] for r in rows.values())
            D = sum(r[k]["dia_total"] for r in rows.values()); Dh = sum(r[k]["dia_hits"] for r in rows.values())
            return {"recall": Hh / G, "hits": Hh, "dia": f"{Dh}/{D}", "invented": sum(len(r[k]["invented"]) for r in rows.values())}
        res[name] = {"plain": agg("plain"), "dict": agg("dict_s"), "s_page": np.mean([r["ms"] for r in rows.values()]) / 1000,
                     "per_page": {i: [r["plain"]["hits"], r["dict_s"]["hits"], r["dict_s"]["gt_words"]] for i, r in rows.items()}, "pages": rows}
        print(f"VLM {name:<20} plain {res[name]['plain']['recall']:.1%} dia {res[name]['plain']['dia']} inv {res[name]['plain']['invented']} | "
              f"+dict {res[name]['dict']['recall']:.1%} dia {res[name]['dict']['dia']} inv {res[name]['dict']['invented']} | "
              + " ".join(f"{i[3:]}:{v[1]}/{v[2]}" for i, v in res[name]["per_page"].items()), flush=True)
    (OUT / "vlm.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- invented / erased ink inside text regions
def ink_of(bgr, t, h):
    g = gray(bgr)
    return g < np.minimum(sauvola(g, 2 * h * t["Factor"]), 200)


def cmd_ink(names):
    names = names or sorted(p.name for p in (OUT / "cand").iterdir())
    res = {}
    for name in ["lanczos"] + names:
        add = rem = base = 0; cc = []
        for t in TARGETS:
            if t["Kind"] != "HR": continue
            img = cv2.imread(str(INP / f"{t['Id']}.png"))
            mask, _, h = text_mask(t, img)
            m = cv2.resize(mask, (t["DstW"], t["DstH"])) > 0.5
            ref = ink_of(cv2.imread(str(LANCZOS_DIR / f"{t['Id']}.png")), t, h) & m
            c = ink_of(cv2.imread(str(cand_dir(name) / f"{t['Id']}.png")), t, h) & m
            r = max(1, int(round(0.5 * t["Factor"])))  # half a source pixel of tolerance
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            add += int((c & ~cv2.dilate(ref.astype(np.uint8), k).astype(bool)).sum())
            rem += int((ref & ~cv2.dilate(c.astype(np.uint8), k).astype(bool)).sum())
            base += int(ref.sum())
            n1 = cv2.connectedComponents(ref.astype(np.uint8))[0]; n2 = cv2.connectedComponents(c.astype(np.uint8))[0]
            cc.append((n2 - n1) / max(n1, 1))
        res[name] = {"added_pct": 100 * add / base, "removed_pct": 100 * rem / base, "cc_delta_pct": 100 * float(np.mean(cc))}
        print(f"INK {name:<20} added {res[name]['added_pct']:.1f}% removed {res[name]['removed_pct']:.1f}% components {res[name]['cc_delta_pct']:+.1f}%", flush=True)
    (OUT / "ink.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- OCR-before-upscale guard
def cmd_guard(name):
    """Read each balloon of the raw page first (005a cache: qwen3.5:9b, l2 crop). Read the same balloon of <name>
    (archival crop resized to l2). Keep <name> for the balloon only if every raw-read word is still read and no new
    word appears; otherwise the balloon falls back to Lanczos. Non-HR targets have no reads and stay unguarded."""
    crops = json.loads((bake.OUT / "crops.json").read_text())
    d = OUT / "cand" / f"{name}+guard"; d.mkdir(parents=True, exist_ok=True)
    timing = json.loads((cand_dir(name) / "timing.json").read_text())
    log = {}
    for t in TARGETS:
        i = t["Id"]; f = t["Factor"]
        out = cv2.imread(str(cand_dir(name) / f"{i}.png"))
        t0 = time.perf_counter()
        if i in crops:
            lz = cv2.imread(str(LANCZOS_DIR / f"{i}.png"))
            for k, (x0, y0, x1, y1) in enumerate(crops[i]["crops"]):
                raw = json.loads((bake.OUT / "reads" / "qwen35-9b" / f"{i}_l2_c{k:02d}.json").read_text(encoding="utf-8"))["text"]
                X0, Y0, X1, Y1 = (int(round(v * f)) for v in (x0, y0, x1, y1))
                p = OUT / "guard_imgs" / f"{name}_{i}_c{k:02d}.png"; p.parent.mkdir(exist_ok=True)
                if not p.exists():
                    cv2.imwrite(str(p), cv2.resize(out[Y0:Y1, X0:X1], (2 * (x1 - x0), 2 * (y1 - y0)), interpolation=cv2.INTER_AREA))
                enh = vlm_read(p, bake.PROMPT_CROP)["text"]
                a, b = bake.words(raw.splitlines()), bake.words(enh.splitlines())
                _, lost, new = bake.match(a, b)
                keep = not lost and not new
                if not keep:  # feathered fallback to Lanczos over this balloon
                    m = np.zeros(out.shape[:2], np.float32); m[Y0:Y1, X0:X1] = 1
                    m = cv2.GaussianBlur(m, (0, 0), 0.3 * f)[..., None]
                    out = (out * (1 - m) + lz * m).round().astype(np.uint8)
                log[f"{i}_c{k:02d}"] = {"keep": keep, "raw": raw, "enh": enh, "lost": lost, "new": new}
                print(f"guard {name} {i} c{k:02d} {'KEEP' if keep else 'FALLBACK'} lost={lost} new={new}", flush=True)
        timing[i] = timing.get(i, 0) + (time.perf_counter() - t0) * 1000
        cv2.imwrite(str(d / f"{i}.png"), out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    (d / "timing.json").write_text(json.dumps(timing, indent=1))
    (d / "guard.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"guard {name}: kept {sum(v['keep'] for v in log.values())}/{len(log)} balloons")


# ---------------------------------------------------------------- viewer
def cmd_viewer(_):
    import html as H
    vlm = json.loads((OUT / "vlm.json").read_text(encoding="utf-8"))
    ink = json.loads((OUT / "ink.json").read_text()) if (OUT / "ink.json").exists() else {}
    judge = {s["Method"]: s for s in json.loads((OUT / "score" / "results.json").read_text(encoding="utf-8"))["summary"]} if (OUT / "score" / "results.json").exists() else {}
    names = list(vlm)
    crops = json.loads((bake.OUT / "crops.json").read_text())
    gd = OUT / "gallery"; gd.mkdir(exist_ok=True)
    rows = []
    for n in ["raw"] + names:
        j = judge.get(n) or {}; v = vlm.get(n); k = ink.get(n)
        cells = [n, j.get("HrRecall", ""), j.get("HrDia", ""), j.get("HrRegressions", ""), j.get("SyFalseDia", ""), j.get("ItF1", ""),
                 f"{v['plain']['recall']:.1%}" if v else "", f"<b>{v['dict']['recall']:.1%}</b>" if v else "",
                 v["dict"]["dia"] if v else "", v["dict"]["invented"] if v else "",
                 f"{k['added_pct']:.1f}% / {k['removed_pct']:.1f}%" if k else "", f"{j['UpMsHr']:.0f}" if j.get("UpMsHr") else ""]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    gal = []
    for i in GT_IDS + ["HR_001"]:
        t = next(t for t in TARGETS if t["Id"] == i); f = t["Factor"]
        gal.append(f"<h2>{i}</h2><p><img class=m src='masks/{i}.png'> text mask (red)</p>")
        for k, (x0, y0, x1, y1) in enumerate(crops[i]["crops"][:6]):
            cells = []
            for n in names:
                p = gd / f"{i}_c{k:02d}_{n}.jpg"
                if not p.exists():
                    im = cv2.imread(str(cand_dir(n) / f"{i}.png"))
                    cv2.imwrite(str(p), im[int(y0 * f):int(y1 * f), int(x0 * f):int(x1 * f)], [cv2.IMWRITE_JPEG_QUALITY, 92])
                cells.append(f"<figure><img src='gallery/{p.name}'><figcaption>{n}</figcaption></figure>")
            raw = gd / f"{i}_c{k:02d}_raw.png"
            if not raw.exists(): cv2.imwrite(str(raw), cv2.imread(str(INP / f"{i}.png"))[y0:y1, x0:x1])
            gal.append(f"<div class=row><figure><img class=px src='gallery/{raw.name}' style='width:{int((x1-x0)*f/3)}px'><figcaption>raw (pixels)</figcaption></figure>{''.join(cells)}</div>")
        if i in vlm.get("lanczos", {}).get("pages", {}):
            gal.append("<details><summary>VLM (qwen3.5:9b l2 page + dict) text per method</summary><div class=row>" + "".join(
                f"<pre><b>{n}</b> {vlm[n]['pages'][i]['dict_s']['hits']}/{vlm[n]['pages'][i]['dict_s']['gt_words']}\n{H.escape(vlm[n]['pages'][i]['dict'])}\n<i>missed: {H.escape(' '.join(vlm[n]['pages'][i]['dict_s']['missed']))}</i></pre>"
                for n in names if i in vlm[n]["pages"]) + "</div></details>")
    page = f"""<!doctype html><meta charset=utf-8><title>005b segment-enhance</title><style>
body{{font:13px sans-serif;margin:16px;background:#ddd}} table{{border-collapse:collapse;background:#fff}} td,th{{border:1px solid #999;padding:3px 6px}}
.row{{display:flex;flex-wrap:wrap;gap:6px;align-items:flex-start}} figure{{margin:0;background:#fff;padding:3px}} figure img{{width:{{w}}px;display:block}}
img.px{{image-rendering:pixelated}} img.m{{width:420px}} pre{{background:#fff;padding:4px;max-width:330px;white-space:pre-wrap;font-size:11px}} </style>
<h1>005b segment-enhance: text regions enhanced, art Lanczos</h1>
<p>Synced zoom panes + PP-OCR text per page: <a href='score/viewer.html'>SrJudge viewer</a>. Crops below are balloon blocks at archival size, shown at 1/3 (click-zoom with the browser).
Width: <input type=range min=150 max=1200 value=420 oninput="document.querySelectorAll('figure img').forEach(i=>i.style.width=this.value+'px')"></p>
<table><tr><th>method</th><th>PP-OCRv6m HR recall</th><th>HR dia</th><th>pages &lt; raw</th><th>SY false dia</th><th>IT F1</th><th>VLM recall</th><th>VLM+dict recall</th><th>VLM+dict dia</th><th>VLM invented</th><th>ink added / removed</th><th>ms/HR page</th></tr>{''.join(rows)}</table>
{''.join(gal)}"""
    (OUT / "viewer.html").write_text(page.replace("{w}", "420"), encoding="utf-8")
    print("wrote", OUT / "viewer.html")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    {"cand": lambda: cmd_cand(a[1:]), "vlm": lambda: cmd_vlm(a[1:]), "ink": lambda: cmd_ink(a[1:]),
     "guard": lambda: cmd_guard(a[1]), "viewer": lambda: cmd_viewer(a[1:])}[a[0]]()
