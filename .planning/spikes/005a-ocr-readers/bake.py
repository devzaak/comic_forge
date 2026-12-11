# Spike 005a: OCR/VLM reader bake-off on the shared SrJudge HR GT pages.
#   python bake.py prep                      -> OUT/imgs/<Id>_<var>_page.png + <Id>_<var>_c<k>.png, OUT/crops.json
#   python bake.py ollama <model> [--vars raw,l2,l4] [--modes page,crops] [--ids HR_002,...]
#   python bake.py score [--title ...]       -> OUT/results.json + OUT/viewer.html
# Reader outputs are cached as OUT/reads/<reader>/<image>.json = {"text", "ms", "vram_peak_mb"}.
# Python is allowed in text-legibility spikes; the product path is Ollama's HTTP API (reachable from .NET).
import base64, json, os, re, subprocess, sys, threading, time, unicodedata
from pathlib import Path

OUT = Path(os.environ.get("BAKE_OUT", r"C:\dev\tmp\comics\spikes\005a-ocr-readers"))
INP = Path(r"C:\dev\tmp\comics\spikes\003a-sr-classical\inputs")
GT = Path(__file__).resolve().parent.parent / "shared" / "SrJudge" / "gt"
IDS = ["HR_001", "HR_002", "HR_003", "HR_010", "HR_012", "HR_025", "HR_049"]  # HR_001 = tiny cover, no GT
VARS = {"raw": 1, "l2": 2, "l3": 3, "l4": 4}
CRO = set("ČĆŽŠĐ")

PROMPT_PAGE = ("This is a scanned page from a Croatian/Serbian comic book (Latin script). Transcribe every piece of "
               "lettered text (speech balloons, captions, sound effects, titles) exactly as printed, one printed line "
               "per output line. Keep the original language and the diacritics Č Ć Ž Š Đ where they are printed. "
               "Do not translate, do not summarise, do not describe the image, do not add words that are not visible. "
               "Output only the transcription.")
PROMPT_CROP = ("This is a crop of one speech balloon or caption from a Croatian/Serbian comic book (Latin script). "
               "Transcribe the lettered text exactly as printed, one printed line per output line. Keep the original "
               "language and the diacritics Č Ć Ž Š Đ where they are printed. Do not translate, do not describe the "
               "image, do not add words that are not visible. If there is no text, output nothing. "
               "Output only the transcription.")
PROMPT_TILE = ("This is a cut-out part of a scanned page from a Croatian/Serbian comic book (Latin script). Transcribe "
               "every piece of lettered text that is fully or mostly visible (speech balloons, captions, sound effects), "
               "exactly as printed, one printed line per output line. Keep the original language and the diacritics "
               "Č Ć Ž Š Đ where they are printed. Skip text cut off at the edge. Do not translate, do not describe the "
               "image, do not add words that are not visible. If there is no text, output nothing. "
               "Output only the transcription.")
# Dedicated OCR models expect their own task prompts.
MODEL_PROMPT = {"glm-ocr": "Text Recognition:", "deepseek-ocr": "Free OCR."}


def gt_lines(i):
    p = GT / f"{i}.txt"
    return [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else None


# ---------------------------------------------------------------- prep
CAND = Path(r"C:\dev\tmp\comics\spikes\003a-sr-classical\cand")


def line_boxes(i, factor):
    """Union of text-line boxes (raw px) from every cached PP-OCR run of 003a (v5 + v6m, raw + 3 upscales).
    One detector run misses whole balloons on these pages; the union recovers most of them."""
    boxes = []
    srcs = [(INP, 1.0)] + [(CAND / m, factor) for m in ("linear", "cubic", "lanczos")]
    for d, f in srcs:
        for model in ("v6m", "v5"):
            p = d / f"{i}.{model}.ocr.json"
            if not p.exists(): continue
            for l in json.loads(p.read_text(encoding="utf-8"))["Lines"]:
                if len(re.sub(r"\W", "", l["Text"])) < 2: continue  # drop specks/page-number noise
                xs = [q[0] / f for q in l["Box"]]; ys = [q[1] / f for q in l["Box"]]
                boxes.append([min(xs), min(ys), max(xs), max(ys)])
    return boxes


def cluster_lines(boxes):
    """Group line boxes into balloon/caption blocks: overlapping boxes, or vertically adjacent lines that share
    most of their horizontal extent (balloon lines are centred; neighbouring panels are not)."""
    par = list(range(len(boxes)))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            A, B = boxes[a], boxes[b]
            h = max(min(A[3] - A[1], B[3] - B[1]), 5)
            vgap = max(B[1] - A[3], A[1] - B[3])
            xov = min(A[2], B[2]) - max(A[0], B[0])
            minw = min(A[2] - A[0], B[2] - B[0])
            inter = max(0, xov) * max(0, -vgap)
            small = min((A[2] - A[0]) * (A[3] - A[1]), (B[2] - B[0]) * (B[3] - B[1]))
            if inter > 0.3 * small or (vgap < 0.7 * h and xov > 0.3 * minw): par[f(a)] = f(b)
    groups = {}
    for k, b in enumerate(boxes): groups.setdefault(f(k), []).append(b)
    out = []
    for g in groups.values():
        x0 = min(b[0] for b in g); y0 = min(b[1] for b in g); x1 = max(b[2] for b in g); y1 = max(b[3] for b in g)
        h = sorted(b[3] - b[1] for b in g)[len(g) // 2]
        p = max(4, int(0.6 * h))
        out.append([int(x0 - p), int(y0 - p), int(x1 + p), int(y1 + p)])
    return sorted(out, key=lambda b: (b[1] // 40, b[0]))


def tiles(W, H):
    """Detector-free coverage: overlapping grid (2 cols per page side x 3 rows), 12% overlap."""
    cols = 4 if W > 1.1 * H else 2; rows = 3
    tw, th = W / cols, H / rows; ox, oy = 0.12 * tw, 0.12 * th
    return [[int(max(0, c * tw - ox)), int(max(0, r * th - oy)), int(min(W, (c + 1) * tw + ox)), int(min(H, (r + 1) * th + oy))]
            for r in range(rows) for c in range(cols)]


def prep():
    import cv2
    d = OUT / "imgs"; d.mkdir(parents=True, exist_ok=True)
    crops = {}
    for i in IDS:
        raw = cv2.imread(str(INP / f"{i}.png"))
        H, W = raw.shape[:2]
        factor = next(t["Factor"] for t in json.loads((INP / "targets.json").read_text()) if t["Id"] == i)
        blocks = [[max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])] for b in cluster_lines(line_boxes(i, factor))]
        crops[i] = {"crops": blocks, "tiles": tiles(W, H)}
        for v, s in VARS.items():
            img = raw if s == 1 else cv2.resize(raw, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
            cv2.imwrite(str(d / f"{i}_{v}_page.png"), img)
            # Crops/tiles: "raw" stays at source pixels; l<s> are Lanczos-enlarged by s.
            for kind, pre in (("crops", "c"), ("tiles", "t")):
                for k, (x0, y0, x1, y1) in enumerate(crops[i][kind]):
                    c = raw[y0:y1, x0:x1]
                    cv2.imwrite(str(d / f"{i}_{v}_{pre}{k:02d}.png"), c if s == 1 else cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4))
        print(i, f"{W}x{H}", len(blocks), "blocks")
    (OUT / "crops.json").write_text(json.dumps(crops, indent=1))


# ---------------------------------------------------------------- readers
class VramSampler:
    def __init__(self): self.peak = 0; self._stop = False; self.t = threading.Thread(target=self.run, daemon=True)
    def run(self):
        while not self._stop:
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                self.peak = max(self.peak, int(o.strip().splitlines()[0]))
            except Exception: pass
            time.sleep(0.5)
    def __enter__(self): self.t.start(); return self
    def __exit__(self, *a): self._stop = True; self.t.join()


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|.*?\|>", "", text)
    text = text.replace("```", "")
    # Cut degenerate repetition loops (same line 4+ times in a row).
    out = []
    for l in text.splitlines():
        if len(out) >= 3 and all(o == l for o in out[-3:]) and l.strip(): continue
        out.append(l)
    return unicodedata.normalize("NFC", "\n".join(out)).strip()


def ollama_read(model, png, prompt, num_ctx=16384, extra=None, think=False, num_predict=2048):
    import requests
    body = {"model": model, "stream": False, "think": think, "keep_alive": "30m",
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(png.read_bytes()).decode()]}],
            "options": {"temperature": 0, "seed": 1, "num_ctx": num_ctx, "num_predict": num_predict, **(extra or {})}}
    r = requests.post("http://127.0.0.1:11434/api/chat", json=body, timeout=3600)
    if r.status_code == 400 and "think" in r.text:  # models without a thinking switch reject the field
        body.pop("think"); r = requests.post("http://127.0.0.1:11434/api/chat", json=body, timeout=3600)
    r.raise_for_status()
    m = r.json()["message"]
    if not m.get("content", "").strip() and m.get("thinking"):
        raise RuntimeError("no answer, thinking ran out of tokens: " + m["thinking"][-120:])
    return m["content"]


def ollama_read_text(model, prompt, num_ctx=8192):
    import requests
    body = {"model": model, "stream": False, "think": False, "keep_alive": "30m",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 1, "num_ctx": num_ctx, "num_predict": 2048}}
    r = requests.post("http://127.0.0.1:11434/api/chat", json=body, timeout=3600)
    if r.status_code == 400 and "think" in r.text:
        body.pop("think"); r = requests.post("http://127.0.0.1:11434/api/chat", json=body, timeout=3600)
    r.raise_for_status()
    return r.json()["message"]["content"]


def images_for(ids, vars_, modes):
    d = OUT / "imgs"
    for i in ids:
        for v in vars_:
            if "page" in modes: yield i, v, "page", [d / f"{i}_{v}_page.png"]
            if "crops" in modes: yield i, v, "crops", sorted(d.glob(f"{i}_{v}_c*.png"))
            if "tiles" in modes: yield i, v, "tiles", sorted(d.glob(f"{i}_{v}_t*.png"))


def run_reader(name, read_fn, ids, vars_, modes):
    rd = OUT / "reads" / name; rd.mkdir(parents=True, exist_ok=True)
    for i, v, mode, pngs in images_for(ids, vars_, modes):
        for png in pngs:
            cache = rd / (png.stem + ".json")
            if cache.exists(): continue
            with VramSampler() as vs:
                t = time.perf_counter()
                try: text, err = clean(read_fn(png, mode)), None
                except Exception as e: text, err = "", repr(e)[:300]
                ms = (time.perf_counter() - t) * 1000
            cache.write_text(json.dumps({"text": text, "ms": ms, "vram_peak_mb": vs.peak, "err": err}, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{name} {png.stem} {ms/1000:.1f}s vram={vs.peak} {'ERR ' + err if err else ''} | {text[:90]!r}", flush=True)


def opt(args, k, d):
    return args[args.index("--" + k) + 1] if "--" + k in args else d


def cmd_ollama(args):
    model = args[0]
    base = model.split(":")[0]
    prompt_override = MODEL_PROMPT.get(base)
    name = opt(args, "name", model.replace(":", "_").replace("/", "_"))
    ctx = int(opt(args, "ctx", "16384"))
    think = opt(args, "think", "0") == "1"
    npred = int(opt(args, "predict", "8192" if think else "2048"))
    def fn(png, mode): return ollama_read(model, png, prompt_override or ({"page": PROMPT_PAGE, "crops": PROMPT_CROP, "tiles": PROMPT_TILE}[mode]), ctx, think=think, num_predict=npred)
    # Warm-up so the first timed image does not pay model load.
    try: ollama_read(model, OUT / "imgs" / "HR_002_raw_c00.png", prompt_override or PROMPT_CROP, ctx, think=think, num_predict=64)
    except RuntimeError: pass
    run_reader(name, fn, opt(args, "ids", ",".join(IDS)).split(","), opt(args, "vars", "raw,l2,l4").split(","), opt(args, "modes", "page,crops").split(","))


# ---------------------------------------------------------------- scoring
def words(lines):
    return [w for l in lines for w in re.split(r"[^\w]+|_", unicodedata.normalize("NFC", l).upper()) if w]


def match(want, have):
    pool = {}
    for w in have: pool[w] = pool.get(w, 0) + 1
    hit, miss = [], []
    for w in want:
        if pool.get(w, 0) > 0: hit.append(w); pool[w] -= 1
        else: miss.append(w)
    return hit, miss, [w for w, c in pool.items() for _ in range(c)]


def aligned_cer(gt_words, ocr_words):
    """Order-free char error rate: greedy 1:1 pairing of GT words to OCR words by edit distance (unpaired GT words
    cost their full length). VLMs reorder spread pages, so plain sequence CER would mostly measure reading order."""
    from rapidfuzz.distance import Levenshtein
    if not gt_words: return None
    pairs = sorted(((Levenshtein.distance(g, o), gi, oi) for gi, g in enumerate(gt_words) for oi, o in enumerate(ocr_words)
                    if abs(len(g) - len(o)) <= max(2, len(g) // 2)), key=lambda t: t[0])
    used_g, used_o, cost = set(), set(), 0
    for dist, gi, oi in pairs:
        if gi in used_g or oi in used_o or dist >= len(gt_words[gi]): continue
        used_g.add(gi); used_o.add(oi); cost += dist
    cost += sum(len(g) for gi, g in enumerate(gt_words) if gi not in used_g)
    return cost / sum(len(g) for g in gt_words)


def has_dia(w): return any(c.isalpha() and ord(c) > 127 for c in w)
def has_cro(w): return any(c in CRO for c in w)


def score_text(text_lines, gt):
    g, o = words(gt), words(text_lines)
    hit, miss, extra = match(g, o)
    return {"gt_words": len(g), "hits": len(hit), "recall": len(hit) / len(g), "ocr_words": len(o),
            "precision": len(hit) / len(o) if o else 0.0,
            "dia_total": sum(map(has_cro, g)), "dia_hits": sum(map(has_cro, hit)),
            "false_dia": [w for w in extra if has_dia(w)], "extra": extra,
            # Set-based, immune to tile-overlap duplicates: distinct output words that appear nowhere in the page GT.
            "invented": sorted({w for w in o if w not in set(g)}), "invented_dia": sorted({w for w in o if w not in set(g) and has_dia(w)}), "missed": miss, "cer": aligned_cer(g, o)}


def collect(reader_dir, i, v, mode):
    pngs = [f"{i}_{v}_page"] if mode == "page" else sorted(p.stem for p in (OUT / "imgs").glob(f"{i}_{v}_{mode[0]}*.png"))
    parts, ms, vram, errs = [], 0.0, 0, 0
    for s in pngs:
        c = reader_dir / (s + ".json")
        if not c.exists(): return None
        j = json.loads(c.read_text(encoding="utf-8"))
        parts.append(j["text"]); ms += j["ms"]; vram = max(vram, j.get("vram_peak_mb", 0)); errs += bool(j.get("err"))
    return {"text": "\n".join(p for p in parts if p), "ms": ms, "vram": vram, "errs": errs, "n": len(pngs)}


def baseline_v6m():
    """PP-OCRv6 medium raw-page reads from the 003a judge cache, as a pseudo reader."""
    d = OUT / "reads" / "ppocrv6m"; d.mkdir(parents=True, exist_ok=True)
    for i in IDS:
        j = json.loads((INP / f"{i}.v6m.ocr.json").read_text(encoding="utf-8"))
        (d / f"{i}_raw_page.json").write_text(json.dumps({"text": "\n".join(l["Text"] for l in j["Lines"]), "ms": j["Ms"], "vram_peak_mb": 0}, ensure_ascii=False), encoding="utf-8")


def cmd_score(args):
    baseline_v6m()
    rows = []
    for rdir in sorted((OUT / "reads").iterdir()):
        for v in VARS:
            for mode in ("page", "crops", "tiles"):
                per = {}
                for i in IDS:
                    c = collect(rdir, i, v, mode)
                    if c is None: continue
                    gt = gt_lines(i)
                    per[i] = {**c, **(score_text(c["text"].splitlines(), gt) if gt else {})}
                gtp = [p for i, p in per.items() if "recall" in p]
                if len(gtp) < 6: continue  # only fully covered conditions are ranked
                G = sum(p["gt_words"] for p in gtp); Hh = sum(p["hits"] for p in gtp); O = sum(p["ocr_words"] for p in gtp)
                D = sum(p["dia_total"] for p in gtp); Dh = sum(p["dia_hits"] for p in gtp)
                cer = sum(p["cer"] * sum(len(w) for w in words(gt_lines(i))) for i, p in per.items() if "cer" in p) / \
                      sum(sum(len(w) for w in words(gt_lines(i))) for i in per if gt_lines(i))
                rows.append({"reader": rdir.name, "var": v, "mode": mode, "recall": Hh / G, "hits": Hh, "gt": G,
                             "precision": Hh / O if O else 0, "dia": f"{Dh}/{D}", "dia_recall": Dh / D,
                             "false_dia": sum(len(p["false_dia"]) for p in gtp), "cer": cer,
                             "invented": sum(len(p["invented"]) for p in gtp), "invented_dia": sum(len(p["invented_dia"]) for p in gtp),
                             "ms_page": sum(p["ms"] for p in gtp) / len(gtp), "vram": max(p["vram"] for p in per.values()),
                             "errs": sum(p["errs"] for p in per.values()), "pages": per})
    rows.sort(key=lambda r: (-r["recall"], r["cer"]))
    for r in rows:
        print(f"{r['reader']:<22} {r['var']:<3} {r['mode']:<5} recall {r['recall']:.1%} ({r['hits']}/{r['gt']}) prec {r['precision']:.1%} "
              f"dia {r['dia']} inv {r['invented']} invDia {r['invented_dia']} CER {r['cer']:.1%} {r['ms_page']/1000:.1f}s/page vram {r['vram']} errs {r['errs']}")
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    import viewer
    (OUT / "viewer.html").write_text(viewer.html(rows, OUT, IDS, gt_lines, opt(args, "title", "005a OCR/VLM reader bake-off")), encoding="utf-8")
    print("wrote", OUT / "viewer.html")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    {"prep": lambda: prep(), "ollama": lambda: cmd_ollama(a[1:]), "score": lambda: cmd_score(a[1:])}[a[0]]()
