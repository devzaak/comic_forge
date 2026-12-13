# Spike 011 hybrid-dense-align: warp the Italian master (IT) onto the Croatian scan (HR) for HybridComposite.
#   python align.py selftest      -> synthetic line-art page with known homographies + smooth warp; asserts conventions
#   python align.py pair          -> OUT/pairs.json  (HR page halves <-> IT pages, RootSIFT + MAGSAC inliers)
#   python align.py run [ids...] [--sweep]  (--sweep: also score sigma 12 and 48) -> OUT/results.json + OUT/viz/  (all methods on every confident pair)
#   python align.py viewer        -> OUT/viewer.html
#   python align.py summary       -> README tables (stdout)
# Canvas = HR page half x3 Lanczos (~IT master resolution). All distances are canvas px (1 HR px = 3 canvas px).
# Methods (each refines the per-panel homography "P" with a residual field d: W(x) = W_P(x + d(x))):
#   G      global page homography          P        per-panel homography (IT panels traced, SIFT + MAGSAC; HYB-02)
#   dis    OpenCV DIS optical flow on degraded pair       lgh   LightGlue+ALIKED matches -> per-panel residual homography
#   lg_aliked / lg_disk  LightGlue matches -> smooth field    roma1 / roma2  RoMa v1 / RoMaV2 dense warp -> smooth field
# Fields are fitted by per-panel normalized convolution (Gaussian sigma), lettering masked (HR and IT text differ).
# Scoring is held-out: checkerboard cells of 128 px, the field in a cell is fitted only from the other parity's cells.
import json, math, os, sys, time
from pathlib import Path
import cv2, numpy as np

OUT = Path(r"C:\dev\tmp\comics\spikes\011-hybrid-dense-align")
os.environ.setdefault("TORCH_HOME", str(OUT / "models"))
ROOT = Path(r"C:\dev\tmp\comics\Dylan Dog Episode 1")
HR_DIR = ROOT / "Dylan Dog - ZS 1 - Doktor Ksabaras (1987)" / "01 Doktor Ksabaras"
IT_DIR = ROOT / "001 - L.Alba.Dei.Morti.Viventi" / "Dylan.Dog.L.Alba.Dei.Morti.Viventi.L3G"
DET = Path(r"C:\dev\tmp\comics\spikes\002-ocr-judge\mdl\models\v5\ch_PP-OCRv5_mobile_det.onnx")
S = 3            # canvas scale over HR
CELL = 128       # held-out checkerboard cell (canvas px)
SIGMAS = (12, 24, 48)
SIG = 24         # primary field smoothing sigma
CAP = 24         # max residual |d| (canvas px)
TRUNC = 15       # chamfer truncation (canvas px)
L4 = cv2.INTER_LANCZOS4
METHODS = ["G", "P", "dis", "lgh", "lg_aliked", "lg_disk", "roma1", "roma2"]


def imread(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)


def gray(b): return cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32) if b.ndim == 3 else b.astype(np.float32)


def norm8(g):
    lo, hi = np.percentile(g, (2, 98))
    return np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


def degrade(g):
    """Bring a crisp master-resolution image to the HR scan's information level (down x3, Lanczos back up)."""
    h, w = g.shape[:2]
    return cv2.resize(cv2.resize(g, (max(1, w // S), max(1, h // S)), interpolation=cv2.INTER_AREA), (w, h), interpolation=L4)


# ---------------------------------------------------------------- pages
def hr_pages():
    out = []
    for f in sorted(HR_DIR.glob("*.jpg")):
        w = imread(f).shape[1]
        out += [(f.stem + "L", f.name, 0, w // 2), (f.stem + "R", f.name, w // 2, w)] if w > 600 else [(f.stem, f.name, 0, w)]
    return out


def it_pages():
    return sorted(p.name for p in IT_DIR.iterdir() if p.suffix.lower() == ".jpg")


def hr_half(name, x0, x1): return imread(HR_DIR / name)[:, x0:x1]


# ---------------------------------------------------------------- features
SIFT = None


def rootsift(g, n):
    global SIFT
    SIFT = SIFT or {}
    if n not in SIFT: SIFT[n] = cv2.SIFT_create(nfeatures=n)
    k, d = SIFT[n].detectAndCompute(norm8(g), None)
    if d is None: return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
    return np.float32([p.pt for p in k]), d


def ratio_match(dA, dB, r=0.8):
    if len(dA) < 2 or len(dB) < 2: return np.zeros((0, 2), int)
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dA, dB, k=2)
    return np.array([(a.queryIdx, a.trainIdx) for a, b in m if a.distance < r * b.distance], int).reshape(-1, 2)


def homog(src, dst, thr):
    """MAGSAC homography src->dst; returns H, inlier mask (or None, None)."""
    if len(src) < 8: return None, None
    H, m = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, thr, maxIters=20000, confidence=0.9999)
    if H is None: return None, None
    return H, m.ravel().astype(bool)


def ph(H, p):
    p = np.c_[p, np.ones(len(p))] @ H.T
    return (p[:, :2] / p[:, 2:3]).astype(np.float32)


# ---------------------------------------------------------------- pairing
def cmd_pair(_):
    import torch
    dev = "cuda"
    hrs, its = hr_pages(), it_pages()
    def feats(g):
        k, d = rootsift(g, 3000); return k, torch.from_numpy(d).to(dev)
    IT = []
    for n in its:
        g = gray(imread(IT_DIR / n)); f = 1100 / g.shape[0]
        k, d = feats(cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)); IT.append((k, d))
    rows = []
    for hid, name, x0, x1 in hrs:
        g = gray(hr_half(name, x0, x1)); f = 1100 / g.shape[0]
        kA, dA = feats(cv2.resize(g, None, fx=f, fy=f, interpolation=L4))
        raw = []
        for j, (kB, dB) in enumerate(IT):
            if len(dB) < 2 or len(dA) < 2: raw.append((0, None)); continue
            dist = torch.cdist(dA, dB); v, i = dist.topk(2, largest=False)
            ok = v[:, 0] < 0.8 * v[:, 1]
            raw.append((int(ok.sum()), torch.stack([torch.nonzero(ok)[:, 0], i[ok, 0]], 1).cpu().numpy()))
        cand = sorted(range(len(its)), key=lambda j: -raw[j][0])[:5]
        sc = []
        for j in cand:
            m = raw[j][1]
            if m is None or len(m) < 8: sc.append((0, j)); continue
            H, inl = homog(kA[m[:, 0]], IT[j][0][m[:, 1]], 8.0)
            sc.append((int(inl.sum()) if inl is not None else 0, j))
        sc.sort(reverse=True)
        (b, j), (b2, j2) = sc[0], sc[1]
        flag = "ok" if b >= 40 and b2 < 0.35 * b else ("ambiguous" if b >= 40 else "nomatch")
        rows.append(dict(hr=hid, hr_file=name, x0=x0, x1=x1, it=its[j], inliers=b, second=its[j2], second_inliers=b2, flag=flag))
        print(f"{hid:5s} -> {its[j]:9s} inl {b:4d} | 2nd {its[j2]:9s} {b2:4d}  {flag}", flush=True)
    (OUT / "pairs.json").write_text(json.dumps(rows, indent=1))


# ---------------------------------------------------------------- text detection (PP-OCRv5 mobile det, CPU)
DET_SESS = None


def text_boxes(bgr):
    """Union of DBNet runs at scale 1 and 0.66 (one run misses whole balloons on these scans)."""
    b = text_boxes1(bgr)
    s = cv2.resize(bgr, None, fx=0.66, fy=0.66, interpolation=cv2.INTER_AREA)
    return b + [[int(v / 0.66) for v in q] for q in text_boxes1(s)]


def text_boxes1(bgr):
    """DBNet text-line boxes (x0,y0,x1,y1), kept only if mostly paper (lettering sits on balloons/captions)."""
    global DET_SESS
    import onnxruntime as ort
    if DET_SESS is None: DET_SESS = ort.InferenceSession(str(DET), providers=["CPUExecutionProvider"])
    h, w = bgr.shape[:2]; f = min(1.0, 1920 / max(h, w))
    H, W = max(32, int(round(h * f / 32)) * 32), max(32, int(round(w * f / 32)) * 32)
    x = cv2.resize(bgr, (W, H)).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    prob = DET_SESS.run(None, {DET_SESS.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    prob = cv2.resize(prob, (w, h))
    g = gray(bgr); paper = np.percentile(g, 95)
    cs, _ = cv2.findContours((prob > 0.3).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        x0, y0, bw, bh = cv2.boundingRect(c)
        if bh < 8 or bw < 8: continue
        p = int(0.4 * bh); x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(w, x0 + bw + p), min(h, y0 + bh + p)
        if (g[y0:y1, x0:x1] > 0.75 * paper).mean() >= 0.5: out.append([x0, y0, x1, y1])
    return out


def box_mask(shape, boxes, pad=0):
    m = np.zeros(shape[:2], np.uint8)
    for x0, y0, x1, y1 in boxes: cv2.rectangle(m, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), 1, -1)
    return m


def letter_blocks(shape, boxes):
    """Lettering blocks: text-line boxes dilated and closed into one region per balloon/caption."""
    m = cv2.dilate(box_mask(shape, boxes), np.ones((9, 9), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))


# ---------------------------------------------------------------- panels (traced on the clean IT master)
def it_panels(g):
    h, w = g.shape
    ink = (g < 0.55 * np.percentile(g, 95)).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(1 - ink, connectivity=4)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    content = (~np.isin(lab, list(border))).astype(np.uint8)
    content = cv2.morphologyEx(content, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cs, _ = cv2.findContours(content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cs:
        if cv2.contourArea(c) < 0.02 * h * w: continue
        hull = cv2.convexHull(c)
        polys.append(cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32))
    if not polys: polys = [np.float32([[0, 0], [w, 0], [w, h], [0, h]])]
    return polys


# ---------------------------------------------------------------- base alignment (G and P)
def base(C, IT, polys=None):
    """C: HR canvas BGR, IT: master BGR. Returns ctx with global H, per-panel H, label map and map0 (canvas -> IT)."""
    gC, gI = gray(C), gray(IT)
    kC, dC = rootsift(gC, 8000); kI, dI = rootsift(gI, 8000)
    m = ratio_match(dI, dC)
    pI, pC = kI[m[:, 0]], kC[m[:, 1]]
    Hg, inl = homog(pI, pC, 6.0)
    if Hg is None: raise RuntimeError("no global homography")
    polys = it_panels(gI) if polys is None else polys
    lab_it = np.zeros(gI.shape, np.uint8)
    for k, p in enumerate(polys): cv2.fillPoly(lab_it, [p.astype(np.int32)], k + 1)
    lab_it_d = cv2.dilate(lab_it, np.ones((31, 31), np.uint8))
    li = lab_it_d[np.clip(pI[:, 1].astype(int), 0, gI.shape[0] - 1), np.clip(pI[:, 0].astype(int), 0, gI.shape[1] - 1)]
    panels = []
    hC, wC = gC.shape
    for k, p in enumerate(polys):
        sel = li == k + 1
        Hp, pin = homog(pI[sel], pC[sel], 4.0)
        n_in = int(pin.sum()) if pin is not None else 0
        ratio = n_in / max(1, int(sel.sum()))
        flag = "ok"
        if Hp is None or n_in < 20 or ratio < 0.25: flag = "fallback"
        else:
            dev = np.abs(ph(Hp, p) - ph(Hg, p)).max()
            if dev > 90: flag = "fallback"
        if flag == "fallback":
            Hp = Hg
            if mirrored(gI, gC, p, Hg, n_in): flag = "mirrored"
        q = ph(Hp, p)
        inside = cv2.contourArea(clip_poly(q, wC, hC)) / max(1, cv2.contourArea(q))
        if inside < 0.9 and flag == "ok": flag = "cropped"
        panels.append(dict(k=k, poly_it=p.tolist(), H=Hp.tolist(), inliers=n_in, ratio=round(ratio, 3), flag=flag,
                           poly_c=q.tolist(), inside=round(inside, 3)))
    ctx = dict(C=C, IT=IT, Hg=Hg, g_inliers=int(inl.sum()), panels=panels)
    ctx["lab"] = np.zeros((hC, wC), np.uint8)
    for pn in panels: cv2.fillPoly(ctx["lab"], [np.array(pn["poly_c"]).astype(np.int32)], pn["k"] + 1)
    ctx["mapG"] = hmap(Hg, hC, wC)
    ctx["map0"] = ctx["mapG"].copy()
    for pn in panels:
        sel = ctx["lab"] == pn["k"] + 1
        ctx["map0"][sel] = hmap(np.array(pn["H"]), hC, wC)[sel]
    return ctx


def clip_poly(q, w, h):
    r, inter = cv2.intersectConvexConvex(np.float32(q), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return inter if inter is not None and len(inter) else np.zeros((3, 1, 2), np.float32)


def mirrored(gI, gC, p, Hg, n_in):
    """Does the IT panel match much better when flipped left-right?"""
    x0, y0, bw, bh = cv2.boundingRect(p.astype(np.int32))
    crop = gI[y0:y0 + bh, x0:x0 + bw]
    q = ph(Hg, p); X0, Y0, BW, BH = cv2.boundingRect(q.astype(np.int32))
    X0, Y0 = max(0, X0), max(0, Y0)
    tgt = gC[Y0:Y0 + BH, X0:X0 + BW]
    if crop.size < 100 or tgt.size < 100: return False
    def inl(a):
        k1, d1 = rootsift(a, 3000); k2, d2 = rootsift(tgt, 3000)
        m = ratio_match(d1, d2)
        if len(m) < 8: return 0
        _, i = homog(k1[m[:, 0]], k2[m[:, 1]], 6.0)
        return 0 if i is None else int(i.sum())
    return inl(crop[:, ::-1].copy()) >= max(20, 2 * max(n_in, inl(crop)))


def hmap(H, h, w):
    """Canvas pixel -> IT coords for homography H (IT -> canvas)."""
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    Hi = np.linalg.inv(H)
    d = Hi[2, 0] * X + Hi[2, 1] * Y + Hi[2, 2]
    return np.dstack([(Hi[0, 0] * X + Hi[0, 1] * Y + Hi[0, 2]) / d, (Hi[1, 0] * X + Hi[1, 1] * Y + Hi[1, 2]) / d]).astype(np.float32)


def warp(IT, mp, interp=cv2.INTER_CUBIC):
    return cv2.remap(IT, mp[..., 0], mp[..., 1], interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def compose(mp, d):
    """New map W(x) = W0(x + d(x)): sample the old map at x + d."""
    h, w = d.shape[:2]
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(mp, X + d[..., 0], Y + d[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def prepare(C, IT, polys=None):
    ctx = base(C, IT, polys)
    hC, wC = C.shape[:2]
    ctx["W0"] = warp(IT, ctx["map0"])
    bC = text_boxes(C); bW = text_boxes(ctx["W0"])
    ctx["boxes_C"], ctx["boxes_IT"] = bC, text_boxes(IT)
    ctx["blk_C"] = letter_blocks(C.shape, bC)
    ctx["blk_IT"] = letter_blocks(IT.shape, ctx["boxes_IT"])
    ctx["letters"] = cv2.dilate(ctx["blk_C"] | letter_blocks(C.shape, bW), np.ones((15, 15), np.uint8))
    Y, X = np.mgrid[0:hC, 0:wC]
    ctx["parity"] = ((X // CELL + Y // CELL) % 2).astype(np.uint8)
    valid = (ctx["map0"][..., 0] >= 0) & (ctx["map0"][..., 0] < IT.shape[1] - 1) & (ctx["map0"][..., 1] >= 0) & (ctx["map0"][..., 1] < IT.shape[0] - 1)
    ctx["eval"] = (ctx["lab"] > 0) & valid & (ctx["letters"] == 0)
    ctx["E_C"] = edges(gray(C))
    ctx["crops"] = []
    for pn in ctx["panels"]:
        ys, xs = np.nonzero(ctx["lab"] == pn["k"] + 1)
        if len(xs) == 0: continue
        x0, y0, x1, y1 = max(0, xs.min() - 24), max(0, ys.min() - 24), min(wC, xs.max() + 25), min(hC, ys.max() + 25)
        ctx["crops"].append((pn["k"], x0, y0, x1, y1))
    return ctx


# ---------------------------------------------------------------- metrics
def edges(g): return cv2.Canny(cv2.GaussianBlur(norm8(g), (0, 0), 1.5), 30, 80)


def chamfer(eA, eB, mask):
    """Symmetric truncated chamfer between two edge maps inside mask: (mean px, fraction within 3 px)."""
    dA = cv2.distanceTransform((eA == 0).astype(np.uint8), cv2.DIST_L2, 3)
    dB = cv2.distanceTransform((eB == 0).astype(np.uint8), cv2.DIST_L2, 3)
    a = np.minimum(dA[(eB > 0) & mask], TRUNC); b = np.minimum(dB[(eA > 0) & mask], TRUNC)
    if len(a) < 50 or len(b) < 50: return float("nan"), float("nan")
    return float((a.mean() + b.mean()) / 2), float(((a <= 3).mean() + (b <= 3).mean()) / 2)


def tile_shift(gC, gW, mask, T=96):
    """Independent residual estimate: phase correlation of 96-px tiles (Hann window) between the HR canvas and the
    degraded warped master. Returns (median |shift|, p90 |shift|, n tiles) in canvas px."""
    h, w = gC.shape; win = cv2.createHanningWindow((T, T), cv2.CV_32F); out = []
    a8, b8 = norm8(gC).astype(np.float32), norm8(gW).astype(np.float32)
    for y in range(0, h - T + 1, T):
        for x in range(0, w - T + 1, T):
            if mask[y:y + T, x:x + T].mean() < 0.7: continue
            a, b = a8[y:y + T, x:x + T], b8[y:y + T, x:x + T]
            if a.std() < 25 or b.std() < 25: continue
            (dx, dy), r = cv2.phaseCorrelate(a, b, win)
            if r > 0.08 and math.hypot(dx, dy) < 12: out.append(math.hypot(dx, dy))
    if len(out) < 5: return float("nan"), float("nan"), len(out)
    return float(np.median(out)), float(np.percentile(out, 90)), len(out)


def near_edge(eA, eB, mask, band=6):
    """Mean distance of corresponding edges only (edge pixels within `band` px of the other map), both directions."""
    dA = cv2.distanceTransform((eA == 0).astype(np.uint8), cv2.DIST_L2, 3)
    dB = cv2.distanceTransform((eB == 0).astype(np.uint8), cv2.DIST_L2, 3)
    a = dA[(eB > 0) & mask]; b = dB[(eA > 0) & mask]
    a, b = a[a <= band], b[b <= band]
    return float((a.mean() + b.mean()) / 2) if len(a) > 50 and len(b) > 50 else float("nan")


def score(ctx, mp):
    """Metrics of a final map (canvas -> IT): chamfer, near-edge distance, tile phase-correlation shift (page and
    per panel), lettering-block IoU and HR-lettering coverage by IT lettering."""
    W = warp(ctx["IT"], mp)
    gW = degrade(gray(W)); eW = edges(gW)
    ev = ctx["eval"]
    ch, w3 = chamfer(ctx["E_C"], eW, ev)
    ts, ts90, nt = tile_shift(gray(ctx["C"]), gW, ev)
    per = {}
    for pn in ctx["panels"]:
        pm = ev & (ctx["lab"] == pn["k"] + 1)
        per[pn["k"]] = dict(chamfer=round(chamfer(ctx["E_C"], eW, pm)[0], 3), shift=round(tile_shift(gray(ctx["C"]), gW, pm)[0], 3))
    bW = (cv2.remap(ctx["blk_IT"].astype(np.float32), mp[..., 0], mp[..., 1], cv2.INTER_LINEAR) > 0.5)
    bC = ctx["blk_C"] > 0
    reg = ctx["lab"] > 0
    inter, uni = (bW & bC & reg).sum(), ((bW | bC) & reg).sum()
    iou = float(inter / uni) if uni else float("nan")
    cov = float(inter / max(1, (bC & reg).sum())) if (bC & reg).sum() else float("nan")
    return dict(chamfer=round(ch, 3), within3=round(w3, 4), near=round(near_edge(ctx["E_C"], eW, ev), 3),
                shift=round(ts, 3), shift90=round(ts90, 3), tiles=nt, letter_iou=round(iou, 4), letter_cov=round(cov, 4), panels=per), W


# ---------------------------------------------------------------- residual fields
def blur(a, s): return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_CONSTANT)


def fit_nconv(ctx, D, Wt, keep, sigma):
    """Per-panel robust normalized convolution of samples (D, Wt) restricted to `keep`; returns field (h,w,2)."""
    F = np.zeros_like(D)
    for k, x0, y0, x1, y1 in ctx["crops"]:
        M = (ctx["lab"][y0:y1, x0:x1] == k + 1)
        d = D[y0:y1, x0:x1]
        w = Wt[y0:y1, x0:x1] * M * keep[y0:y1, x0:x1] * (np.linalg.norm(d, axis=2) <= CAP)
        if w.sum() <= 0: continue
        for it in range(2):
            den = blur(w, sigma)
            tau = 0.05 * max(np.percentile(den[M], 90), 1e-9)
            f = np.dstack([blur(w * d[..., c], sigma) for c in (0, 1)]) / (den + tau)[..., None]
            if it == 0: w = w * (np.linalg.norm(d - f, axis=2) <= 6)
        F[y0:y1, x0:x1][M] = f[M]
    return np.clip(F, -CAP, CAP)


def fit_homog(ctx, D, Wt, keep, sigma=None):
    """Per-panel residual homography fitted to the samples (for sparse matches)."""
    F = np.zeros_like(D)
    for k, x0, y0, x1, y1 in ctx["crops"]:
        M = (ctx["lab"][y0:y1, x0:x1] == k + 1)
        ys, xs = np.nonzero((Wt[y0:y1, x0:x1] > 0) & M & (keep[y0:y1, x0:x1] > 0))
        if len(xs) < 12: continue
        p0 = np.float32(np.c_[xs, ys]); p1 = p0 + D[y0:y1, x0:x1][ys, xs]
        H, inl = homog(p0, p1, 3.0)
        if H is None or inl.sum() < 12: continue
        Y, X = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(np.float32)
        q = ph(H, np.c_[X.ravel(), Y.ravel()]).reshape(y1 - y0, x1 - x0, 2) - np.dstack([X, Y])
        F[y0:y1, x0:x1][M] = q[M]
    return np.clip(F, -CAP, CAP)


def fields(ctx, D, Wt, fitter, sigma):
    """(in-sample field, held-out field). Held-out: each checkerboard parity is filled from the other parity only."""
    keep_all = (ctx["letters"] == 0).astype(np.float32)
    Fin = fitter(ctx, D, Wt, keep_all, sigma)
    Fho = np.zeros_like(Fin)
    for par in (0, 1):
        Fp = fitter(ctx, D, Wt, keep_all * (ctx["parity"] != par), sigma)
        Fho[ctx["parity"] == par] = Fp[ctx["parity"] == par]
    return Fin, Fho


# ---------------------------------------------------------------- matchers -> samples (D: displacement C->W0, Wt: weight)
class Models:
    def __init__(self, names):
        import torch
        self.t = torch; self.dev = "cuda"; self.m = {}; self.weights_mb = {}
        torch.set_float32_matmul_precision("highest")
        for n in names:
            base_alloc = torch.cuda.memory_allocated()
            if n in ("lg_aliked", "lgh"):
                if "aliked" not in self.m:
                    from lightglue import LightGlue, ALIKED
                    self.m["aliked"] = (ALIKED(max_num_keypoints=4096, detection_threshold=0.005).eval().to(self.dev),
                                        LightGlue(features="aliked").eval().to(self.dev))
            elif n == "lg_disk":
                from lightglue import LightGlue, DISK
                self.m["disk"] = (DISK(max_num_keypoints=4096).eval().to(self.dev), LightGlue(features="disk").eval().to(self.dev))
            elif n == "roma1":
                from romatch import roma_outdoor
                self.m["roma1"] = roma_outdoor(self.dev, coarse_res=560, upsample_res=864, amp_dtype=torch.float16)
            elif n == "roma2":
                from romav2 import RoMaV2
                self.m["roma2"] = RoMaV2(RoMaV2.Cfg(setting="precise"))
            self.weights_mb[n] = (torch.cuda.memory_allocated() - base_alloc) / 2**20

    def samples(self, n, ctx):
        t = self.t if self else None
        h, w = ctx["C"].shape[:2]
        D = np.zeros((h, w, 2), np.float32); Wt = np.zeros((h, w), np.float32)
        for k, x0, y0, x1, y1 in ctx["crops"]:
            A = ctx["C"][y0:y1, x0:x1]; B = ctx["W0"][y0:y1, x0:x1]
            ch, cw = A.shape[:2]
            if n == "dis":
                gA = norm8(gray(A)); gB = norm8(degrade(gray(B)))
                fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(gA, gB, None)
                gm = cv2.magnitude(cv2.Sobel(gA.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(gA.astype(np.float32), cv2.CV_32F, 0, 1))
                wt = np.minimum(blur(gm, 2) / max(np.percentile(gm, 95), 1e-6), 1)
                D[y0:y1, x0:x1], Wt[y0:y1, x0:x1] = fl, np.maximum(Wt[y0:y1, x0:x1], wt)
            elif n in ("lg_aliked", "lgh", "lg_disk"):
                ext, lg = self.m["disk" if n == "lg_disk" else "aliked"]
                with t.inference_mode():
                    ta = t.from_numpy(cv2.cvtColor(A, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().to(self.dev) / 255
                    tb = t.from_numpy(cv2.cvtColor(B, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().to(self.dev) / 255
                    fa = ext.extract(ta, resize=None); fb = ext.extract(tb, resize=None)
                    o = lg({"image0": fa, "image1": fb})
                mm = o["matches"][0].cpu().numpy(); sc = o["scores"][0].cpu().numpy()
                p0 = fa["keypoints"][0].cpu().numpy()[mm[:, 0]]; p1 = fb["keypoints"][0].cpu().numpy()[mm[:, 1]]
                xi = np.clip(np.round(p0[:, 0]).astype(int), 0, cw - 1); yi = np.clip(np.round(p0[:, 1]).astype(int), 0, ch - 1)
                D[y0 + yi, x0 + xi] = p1 - p0; Wt[y0 + yi, x0 + xi] = sc
            elif n == "roma1":
                from PIL import Image
                m = self.m["roma1"]
                m.upsample_res = (min(1344, -(-ch // 16) * 16), min(1344, -(-cw // 16) * 16))
                wp, cert = m.match(Image.fromarray(cv2.cvtColor(A, cv2.COLOR_BGR2RGB)), Image.fromarray(cv2.cvtColor(B, cv2.COLOR_BGR2RGB)), device=self.dev)
                wp, cert = (wp[0], cert[0]) if wp.dim() == 4 else (wp, cert); Wu = wp.shape[1] // 2
                wp = wp[:, :Wu].float().cpu().numpy(); cert = cert[:, :Wu].float().cpu().numpy()
                d = np.dstack([(wp[..., 2] - wp[..., 0]) / 2 * cw, (wp[..., 3] - wp[..., 1]) / 2 * ch])
                D[y0:y1, x0:x1] = cv2.resize(d, (cw, ch)); Wt[y0:y1, x0:x1] = cv2.resize(np.clip(cert, 0, 1), (cw, ch))
            elif n == "roma2":
                m = self.m["roma2"]
                m.H_hr, m.W_hr = min(1280, -(-ch // 16) * 16), min(1280, -(-cw // 16) * 16)
                p = m.match(cv2.cvtColor(A, cv2.COLOR_BGR2RGB).copy(), cv2.cvtColor(B, cv2.COLOR_BGR2RGB).copy())
                wb = p["warp_AB"][0].float().cpu().numpy(); cf = p["overlap_AB"][0].float().cpu().numpy().squeeze()
                gh, gw = wb.shape[:2]
                ys, xs = (np.arange(gh) + 0.5) / gh * 2 - 1, (np.arange(gw) + 0.5) / gw * 2 - 1
                d = np.dstack([(wb[..., 0] - xs[None, :]) / 2 * cw, (wb[..., 1] - ys[:, None]) / 2 * ch])
                D[y0:y1, x0:x1] = cv2.resize(d, (cw, ch)); Wt[y0:y1, x0:x1] = cv2.resize(np.clip(cf, 0, 1), (cw, ch))
        return D, Wt


def run_methods(ctx, models, methods, sigmas=SIGMAS):
    res, maps = {}, {}
    for n in ["G", "P"]:
        if n in methods:
            mp = ctx["mapG"] if n == "G" else ctx["map0"]
            r, _ = score(ctx, mp); r["t_s"] = 0.0; res[n] = r; maps[n] = mp
    for n in methods:
        if n in ("G", "P"): continue
        t = models.t if models else None
        if t is not None and t.cuda.is_available(): t.cuda.synchronize(); t.cuda.reset_peak_memory_stats(); a0 = t.cuda.memory_allocated()
        t0 = time.perf_counter()
        D, Wt = models.samples(n, ctx) if models else Models.samples(None, n, ctx)
        if t is not None and t.cuda.is_available(): t.cuda.synchronize()
        t_match = time.perf_counter() - t0
        vram = (t.cuda.max_memory_allocated() - a0) / 2**20 if t is not None and t.cuda.is_available() else 0
        fitter = fit_homog if n == "lgh" else fit_nconv
        r = {"t_match_s": round(t_match, 3), "peak_act_mb": round(vram, 1), "sig": {}}
        for s in (sigmas if fitter is fit_nconv else (SIG,)):
            t1 = time.perf_counter()
            Fin, Fho = fields(ctx, D, Wt, fitter, s)
            t_fit = time.perf_counter() - t1
            ho, _ = score(ctx, compose(ctx["map0"], Fho))
            r["sig"][s] = dict(ho=ho["chamfer"], near=ho["near"], shift=ho["shift"])
            if s == SIG:
                mp = compose(ctx["map0"], Fin)
                ins, _ = score(ctx, mp)
                r.update({k: ho[k] for k in ("chamfer", "within3", "near", "shift", "shift90", "tiles", "panels")},
                         chamfer_in=ins["chamfer"], near_in=ins["near"], shift_in=ins["shift"],
                         letter_iou=ins["letter_iou"], letter_cov=ins["letter_cov"], t_fit_s=round(t_fit / 3, 3),
                         field_p95=round(float(np.percentile(np.linalg.norm(Fin, axis=2)[ctx["lab"] > 0], 95)), 2))
                maps[n] = mp
        r["t_s"] = round(t_match + r["t_fit_s"], 3)
        res[n] = r
    return res, maps


# ---------------------------------------------------------------- selftest (synthetic, no scans)
def synth_page(seed=0, h=1650, w=1200):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 245, np.uint8)
    polys = []
    for r in range(3):
        for c in range(2):
            x0, y0 = 40 + c * 570, 40 + r * 530; x1, y1 = x0 + 540, y0 + 500
            polys.append(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
            cv2.rectangle(img, (x0, y0), (x1, y1), 0, 5)
            for _ in range(60):
                pts = rng.integers([x0 + 10, y0 + 10], [x1 - 10, y1 - 10], (4, 2)).astype(np.int32)
                cv2.polylines(img, [pts], False, int(rng.integers(0, 80)), int(rng.integers(1, 4)), cv2.LINE_AA)
            for _ in range(10):
                cv2.circle(img, tuple(int(v) for v in rng.integers([x0 + 40, y0 + 40], [x1 - 40, y1 - 40])), int(rng.integers(8, 40)), 0, 2, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), polys


def cmd_selftest(_):
    IT, polys = synth_page()
    h, w = IT.shape[:2]
    # truth: per-panel homography jitter + smooth sinusoid (amplitude 5 canvas px) ; HR canvas(x) = IT(true_map(x))
    rng = np.random.default_rng(1)
    Hg = np.array([[0.98, 0.01, 12], [-0.008, 0.985, 20], [0, 0, 1]])
    lab = np.zeros((h, w), np.uint8); true = hmap(Hg, h, w)
    for k, p in enumerate(polys):
        J = np.eye(3); J[0, 2], J[1, 2] = rng.uniform(-6, 6, 2); J[0, 1] = rng.uniform(-0.004, 0.004)
        q = ph(J @ Hg, p); cv2.fillPoly(lab, [q.astype(np.int32)], k + 1)
        true[lab == k + 1] = hmap(J @ Hg, h, w)[lab == k + 1]
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    s = np.dstack([5 * np.sin(X / 160) * np.cos(Y / 210), 5 * np.cos(X / 190) * np.sin(Y / 170)]).astype(np.float32)
    true = compose(true, s)
    hr = warp(IT, true, cv2.INTER_LINEAR)
    hr = cv2.resize(cv2.GaussianBlur(hr, (0, 0), 1.2), (w // S, h // S), interpolation=cv2.INTER_AREA)
    hr = imread_buf(cv2.imencode(".jpg", hr, [cv2.IMWRITE_JPEG_QUALITY, 70])[1])
    C = cv2.resize(hr, (w // S * S, h // S * S), interpolation=L4)
    IT = IT.copy()
    ctx = prepare(C, IT, polys)
    assert chamfer(ctx["E_C"], ctx["E_C"], np.ones(C.shape[:2], bool))[0] == 0
    meth = ["G", "P", "dis"]
    try:
        import torch
        gpu = torch.cuda.is_available() and "--gpu" in sys.argv
    except ImportError: gpu = False
    models = Models(["lg_aliked", "roma1", "roma2"]) if gpu else None
    if gpu: meth += ["lgh", "lg_aliked", "roma1", "roma2"]
    res, maps = run_methods(ctx, models, meth, sigmas=(SIG,))
    ev = ctx["eval"] & (np.abs(true[..., 0]) < 1e5)
    true_c = true[:C.shape[0], :C.shape[1]]
    for n in meth:
        err = np.linalg.norm(maps[n] - true_c, axis=2)[ev]
        res[n]["map_rmse"] = round(float(np.sqrt((err ** 2).mean())), 3)
        print(f"{n:10s} chamfer(ho) {res[n]['chamfer']:.3f}  near {res[n]['near']:.3f}  shift {res[n]['shift']:.3f}  map RMSE {res[n]['map_rmse']:.3f} px  t {res[n]['t_s']:.2f}s")
    assert res["P"]["map_rmse"] < res["G"]["map_rmse"], "per-panel H must beat global H"
    assert res["dis"]["map_rmse"] < 0.6 * res["P"]["map_rmse"], "dense residual must recover the smooth warp (sign convention)"
    assert res["dis"]["chamfer"] < res["P"]["chamfer"], "held-out chamfer must drop when the field is right"
    if gpu:
        for n in ("lg_aliked", "roma1", "roma2"): assert res[n]["map_rmse"] < res["P"]["map_rmse"], n
    print("selftest ok")


def imread_buf(b): return cv2.imdecode(b, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- run on real pairs
def cmd_run(ids):
    pairs = [p for p in json.loads((OUT / "pairs.json").read_text()) if p["flag"] == "ok"]
    if ids: pairs = [p for p in pairs if p["hr"] in ids]
    resf = OUT / ("results_sweep.json" if "--sweep" in sys.argv else "results.json")
    allres = json.loads(resf.read_text()) if resf.exists() and ids else {}
    models = Models([m for m in METHODS if m not in ("G", "P", "dis")])
    print("weights MB", {k: round(v) for k, v in models.weights_mb.items()}, flush=True)
    (OUT / "viz").mkdir(exist_ok=True)
    for p in pairs:
        t0 = time.perf_counter()
        hr = hr_half(p["hr_file"], p["x0"], p["x1"])
        C = cv2.resize(hr, (hr.shape[1] * S, hr.shape[0] * S), interpolation=L4)
        IT = imread(IT_DIR / p["it"])
        try:
            ctx = prepare(C, IT)
        except Exception as e:
            print(p["hr"], "prepare failed", e, flush=True); allres[p["hr"]] = {"error": str(e)}; continue
        t_prep = time.perf_counter() - t0
        res, maps = run_methods(ctx, models, METHODS, sigmas=SIGMAS if "--sweep" in sys.argv else (SIG,))
        allres[p["hr"]] = dict(it=p["it"], t_prep_s=round(t_prep, 2), g_inliers=ctx["g_inliers"], n_boxes=len(ctx["boxes_C"]),
                               panels=[{k: v for k, v in pn.items() if k != "poly_it"} for pn in ctx["panels"]], methods=res)
        viz(p["hr"], ctx, maps)
        print(p["hr"], p["it"], f"prep {t_prep:.1f}s", " ".join(f"{n}:{res[n]['chamfer']:.2f}" for n in METHODS), flush=True)
        resf.write_text(json.dumps(allres, indent=1))
    resf.write_text(json.dumps(allres, indent=1))


def viz(hid, ctx, maps):
    d = OUT / "viz"; h, w = ctx["C"].shape[:2]; f = 0.5
    sm = lambda im: cv2.resize(im, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(d / f"{hid}_HR.jpg"), sm(ctx["C"]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    eC = cv2.dilate(ctx["E_C"], np.ones((2, 2), np.uint8))
    for n, mp in maps.items():
        W = warp(ctx["IT"], mp)
        cv2.imwrite(str(d / f"{hid}_{n}.jpg"), sm(W), [cv2.IMWRITE_JPEG_QUALITY, 85])
        eW = cv2.dilate(edges(degrade(gray(W))), np.ones((2, 2), np.uint8))
        base_g = (0.35 * gray(ctx["C"]) + 160).clip(0, 255).astype(np.uint8)
        ov = cv2.merge([base_g, base_g, base_g])
        ov[eC > 0] = (40, 40, 230); ov[eW > 0] = (60, 190, 60); ov[(eC > 0) & (eW > 0)] = (20, 20, 20)
        for pn in ctx["panels"]:
            col = (0, 160, 255) if pn["flag"] != "ok" else (200, 120, 0)
            cv2.polylines(ov, [np.array(pn["poly_c"]).astype(np.int32)], True, col, 3)
        cv2.imwrite(str(d / f"{hid}_{n}_edges.jpg"), sm(ov), [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- viewer
def cmd_viewer(_):
    R = json.loads((OUT / "results.json").read_text())
    pairs = json.loads((OUT / "pairs.json").read_text())
    pages = [k for k, v in R.items() if "methods" in v]
    def agg(n, key):
        v = [R[p]["methods"][n].get(key) for p in pages if R[p]["methods"][n].get(key) is not None]
        v = [x for x in v if x == x]
        return float(np.median(v)) if v else float("nan"), float(np.mean(v)) if v else float("nan")
    rows = "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{agg(n, k)[0]:.3f}</td>" for k in ("chamfer", "near", "shift", "shift90", "letter_iou", "letter_cov", "t_s")) + "</tr>" for n in METHODS)
    flags = "".join(f"<li>{p}: panel {pn['k']} {pn['flag']} (inl {pn['inliers']}, inside {pn['inside']})</li>" for p in pages for pn in R[p]["panels"] if pn["flag"] != "ok")
    pr = "".join(f"<tr><td>{q['hr']}</td><td>{q['it']}</td><td>{q['inliers']}</td><td>{q['second']} ({q['second_inliers']})</td><td>{q['flag']}</td></tr>" for q in pairs)
    data = json.dumps({p: {"it": R[p]["it"], "m": {n: {k: R[p]["methods"][n].get(k) for k in ("chamfer", "near", "shift", "shift90", "letter_iou", "letter_cov", "t_s")} for n in METHODS}} for p in pages})
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>011 hybrid-dense-align</title><style>
body{{font:13px system-ui;margin:12px;background:#f4f4f4}} table{{border-collapse:collapse;margin:6px 0}} td,th{{border:1px solid #bbb;padding:2px 6px;text-align:right}}
.stage{{position:relative;display:inline-block}} .stage img{{display:block;max-height:88vh}} .stage img.top{{position:absolute;left:0;top:0}}
.ctl{{position:sticky;top:0;background:#f4f4f4;padding:6px 0;z-index:2}} details{{margin:8px 0}}</style></head><body>
<h2>Spike 011: IT master warped onto HR scan</h2>
<p>Held-out symmetric chamfer on line art , near-edge distance and tile phase-correlation shift (canvas px; 3 canvas px = 1 HR px; lettering masked; residual fields scored held-out). Medians over {len(pages)} pages.</p>
<table><tr><th>method</th><th>chamfer</th><th>near-edge px</th><th>tile shift med</th><th>tile shift p90</th><th>letter IoU</th><th>HR letters on IT letters</th><th>s/page</th></tr>{rows}</table>
<div class="ctl">page <select id="pg"></select> method <select id="me">{''.join(f'<option>{n}</option>' for n in METHODS)}</select>
view <select id="vw"><option value="edges">edges (red HR, green IT, black agree)</option><option value="diff">difference blend</option><option value="blend">opacity blend</option><option value="it">IT warped</option><option value="hr">HR only</option></select>
opacity <input id="op" type="range" min="0" max="1" step="0.05" value="0.5"> <span id="info"></span></div>
<div class="stage"><img id="a"><img id="b" class="top"></div>
<details><summary>Flagged panels</summary><ul>{flags}</ul></details>
<details><summary>Page pairing</summary><table><tr><th>HR</th><th>IT</th><th>inliers</th><th>2nd</th><th>flag</th></tr>{pr}</table></details>
<script>const D={data};const pg=document.getElementById('pg'),me=document.getElementById('me'),vw=document.getElementById('vw'),op=document.getElementById('op');
for(const p in D){{const o=document.createElement('option');o.text=p;pg.add(o)}}
function upd(){{const p=pg.value,m=me.value,v=vw.value,a=document.getElementById('a'),b=document.getElementById('b');
b.style.mixBlendMode='normal';b.style.opacity=op.value;b.style.display='block';
if(v=='edges'){{a.src=`viz/${{p}}_${{m}}_edges.jpg`;b.style.display='none'}}
else if(v=='it'){{a.src=`viz/${{p}}_${{m}}.jpg`;b.style.display='none'}}
else if(v=='hr'){{a.src=`viz/${{p}}_HR.jpg`;b.style.display='none'}}
else{{a.src=`viz/${{p}}_HR.jpg`;b.src=`viz/${{p}}_${{m}}.jpg`;if(v=='diff'){{b.style.mixBlendMode='difference';b.style.opacity=1}}}}
const r=D[p].m[m];document.getElementById('info').textContent=`IT ${{D[p].it}} | chamfer ${{r.chamfer}} | near ${{r.near}} | shift ${{r.shift}} / p90 ${{r.shift90}} | letters IoU ${{r.letter_iou}} cov ${{r.letter_cov}} | ${{r.t_s}} s`}}
[pg,me,vw,op].forEach(e=>e.oninput=upd);document.onkeydown=e=>{{const s=e.key=='ArrowRight'||e.key=='ArrowLeft'?pg:(e.key=='ArrowDown'||e.key=='ArrowUp'?me:null);if(!s)return;e.preventDefault();s.selectedIndex=Math.max(0,Math.min(s.length-1,s.selectedIndex+(e.key=='ArrowRight'||e.key=='ArrowDown'?1:-1)));upd()}};upd()</script></body></html>"""
    (OUT / "viewer.html").write_text(html, encoding="utf-8")
    print("viewer", OUT / "viewer.html")


def cmd_summary(_):
    """Markdown tables for the README: per-method medians, paired wins vs P, timing/VRAM, panel flags, worst pages."""
    R = json.loads((OUT / "results.json").read_text())
    pages = [k for k, v in R.items() if "methods" in v]
    med = lambda n, k: np.nanmedian([R[p]["methods"][n].get(k, np.nan) if R[p]["methods"][n].get(k) is not None else np.nan for p in pages])
    mean = lambda n, k: np.nanmean([R[p]["methods"][n].get(k, np.nan) if R[p]["methods"][n].get(k) is not None else np.nan for p in pages])
    print(f"pages {len(pages)}\n")
    print("| method | chamfer med | near-edge med | tile shift med | tile shift p90 (median over pages) | shift p90 mean | in-sample near | letter IoU | HR letters on IT letters | pages better than P (shift p90) | s/page | peak act. MB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in METHODS:
        win = sum(R[p]["methods"][n]["shift90"] < R[p]["methods"]["P"]["shift90"] for p in pages if R[p]["methods"][n]["shift90"] == R[p]["methods"][n]["shift90"])
        print(f"| {n} | {med(n,'chamfer'):.3f} | {med(n,'near'):.3f} | {med(n,'shift'):.3f} | {med(n,'shift90'):.3f} | {mean(n,'shift90'):.3f} | {med(n,'near_in'):.3f} | {med(n,'letter_iou'):.3f} | {med(n,'letter_cov'):.3f} | {win}/{len(pages)} | {med(n,'t_s'):.2f} | {np.nanmax([R[p]['methods'][n].get('peak_act_mb') or 0 for p in pages]):.0f} |")
    fl = {}
    for p in pages:
        for pn in R[p]["panels"]: fl.setdefault(pn["flag"], []).append(f"{p}#{pn['k']}")
    print("\npanel flags:", {k: len(v) for k, v in fl.items()})
    for k, v in fl.items():
        if k != "ok": print(k, v)
    print("panels per page:", np.bincount([len(R[p]["panels"]) for p in pages]).tolist(), "prep s med", np.median([R[p]["t_prep_s"] for p in pages]))
    best = "roma2"
    worst = sorted(pages, key=lambda p: -(R[p]["methods"][best]["shift90"] if R[p]["methods"][best]["shift90"] == R[p]["methods"][best]["shift90"] else 99))[:8]
    print("worst pages (roma2 shift p90):", [(p, R[p]["it"], R[p]["methods"]["P"]["shift90"], R[p]["methods"][best]["shift90"]) for p in worst])
    pw = [(p, k, v["shift"]) for p in pages for k, v in R[p]["methods"][best]["panels"].items() if v["shift"] == v["shift"]]
    print("worst panels (roma2 tile shift med):", sorted(pw, key=lambda t: -t[2])[:10])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    {"selftest": cmd_selftest, "pair": cmd_pair, "run": cmd_run, "viewer": cmd_viewer, "summary": cmd_summary}[cmd]([a for a in sys.argv[2:] if not a.startswith("--")])
