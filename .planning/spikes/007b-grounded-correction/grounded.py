"""Spike 007b: grounded correction. For 007a-flagged words, a VLM picks one of the word's candidates (8 TTA readings +
005a Hunspell diacritic variants), shown the balloon crop with the word boxed, as a constrained multiple-choice answer
(Ollama JSON-schema enum: never free text). Scored on the shared SrJudge GT (git-ignored) per entropy threshold.

  grounded.py selftest | ask <model> [--max N] | score | viewer
"""
import base64, hashlib, json, math, pickle, re, sys, time
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
S = HERE.parent
sys.path[:0] = [str(S / d) for d in ("005a-ocr-readers", "007a-tta-consensus-read", "008-glyph-bank", "009-synth-verify")]
import bake, correct, tta  # noqa: E402

OUT = Path(r"C:\dev\tmp\comics\spikes\007b-grounded-correction"); OUT.mkdir(parents=True, exist_ok=True)
V9 = Path(r"C:\dev\tmp\comics\spikes\009-synth-verify\verify.pkl")      # 007a fused words + candidate sets + locations
IMGS = Path(r"C:\dev\tmp\comics\spikes\007a-tta-consensus-read\imgs")   # l4 = 4x Lanczos of the raw page
GT_IDS = ["HR_002", "HR_003", "HR_010", "HR_012", "HR_025", "HR_049"]
UP = 4      # l4 scale vs the raw page (009 block coords are raw px)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

PROMPT = """This is a crop of a hand-lettered comic book speech balloon in Serbian/Croatian (Latin script, mostly ekavian Serbian).
{where}
OCR read the text around it as:
{context}
The word marked [[ ]] above is uncertain. Look closely at the printed letters, especially the accents above C, S, Z and the bar of Đ.
Which option is exactly the word as printed?
{options}
Answer with the option letter only."""
# neutral variant: no accent hint (the hint above may prime the diacritic option)
PROMPT_NEUTRAL = PROMPT.replace("The word marked [[ ]] above is uncertain. Look closely at the printed letters, especially the accents above C, S, Z and the bar of Đ.\n",
                                "The word marked [[ ]] above is uncertain. Read it from the image, letter by letter.\n")
WHERE_BOX = "The uncertain word is inside the red box."
WHERE_NONE = "The uncertain word is somewhere in this balloon."


def load():
    return pickle.load(open(V9, "rb"))


def cands_of(w):
    return sorted(set([w[0]] + [c for c in w[5] if c]))


def locate(P, j):
    """(block key, word region in block px or None) for word j: 009's own location, else the block of the nearest located
    word on the same reader line, else None (the page)."""
    r = P["rec"][j]
    if r is not None: return r["key"], r["region"]
    line = P["words"][j][4]
    near = [(abs(k - j), P["rec"][k]["key"]) for k in range(len(P["words"])) if P["rec"][k] is not None and P["words"][k][4] == line]
    return (min(near)[1], None) if near else (None, None)


_l4 = {}
def crop_png(i, P, j):
    """Balloon crop from the l4 page (1 cap margin), word region boxed in red when known. Returns (png path, mode)."""
    key, reg = locate(P, j)
    f = OUT / "crops" / f"{i}_{j:03d}.png"; f.parent.mkdir(exist_ok=True)
    if i not in _l4: _l4[i] = cv2.imread(str(IMGS / f"{i}_l4_page.png"))
    im = _l4[i]
    if key is None:
        mode = "page"; c = cv2.imread(str(IMGS / f"{i}_l2_page.png"))
    else:
        b = P["blocks"][key]; h, w = b["ink"].shape; m = 10
        x0, y0 = max(0, (b["x0"] - m) * UP), max(0, (b["y0"] - m) * UP)
        c = im[y0:(b["y0"] + h + m) * UP, x0:(b["x0"] + w + m) * UP].copy()
        mode = "balloon"
        if reg is not None:
            mode = "box"
            p = (np.array(reg) + [b["x0"], b["y0"], b["x0"], b["y0"]]) * UP - [x0, y0, x0, y0]
            cv2.rectangle(c, (int(p[0]) - 3, int(p[1]) - 3), (int(p[2]) + 3, int(p[3]) + 3), (0, 0, 255), 2)
    if not f.exists(): cv2.imwrite(str(f), c)
    return f, mode


def context(P, j):
    line = P["words"][j][4]
    return " ".join(f"[[{w[0]}]]" if k == j else w[0] for k, w in enumerate(P["words"]) if w[4] == line)


def ask_one(model, png, prompt, opts):
    import requests
    schema = {"type": "object", "properties": {"choice": {"type": "string", "enum": list(LETTERS[:len(opts)])}}, "required": ["choice"]}
    body = {"model": model, "stream": False, "think": False, "keep_alive": "30m", "format": schema, "logprobs": True, "top_logprobs": 8,
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(png.read_bytes()).decode()]}],
            "options": {"temperature": 0, "seed": 1, "num_ctx": 8192, "num_predict": 32}}
    t0 = time.perf_counter()
    r = requests.post("http://127.0.0.1:11434/api/chat", json=body, timeout=3600)
    if r.status_code == 400 and "think" in r.text:
        body.pop("think"); r = requests.post("http://127.0.0.1:11434/api/chat", json=body, timeout=3600)
    r.raise_for_status(); js = r.json()
    ch = json.loads(js["message"]["content"])["choice"]
    # probability of the chosen letter: the logprob entry whose token is the letter (renormalised over the option letters)
    p = None
    for lp in js.get("logprobs") or []:
        if lp["token"].strip('"') == ch:
            alts = {t["token"].strip('"'): math.exp(t["logprob"]) for t in lp.get("top_logprobs", []) if t["token"].strip('"') in LETTERS[:len(opts)]}
            p = alts.get(ch, math.exp(lp["logprob"])) / max(sum(alts.values()), 1e-12) if alts else math.exp(lp["logprob"])
            break
    return opts[LETTERS.index(ch)], p, (time.perf_counter() - t0) * 1000


def cmd_ask(model, maxn=None, rev=False, neutral=False):
    """rev: options in reverse order (position-bias control), cached under answers/<model>[_neutral]_rev."""
    V = load(); d = OUT / "answers" / (model.replace(":", "_") + ("_neutral" if neutral else "") + ("_rev" if rev else "")); d.mkdir(parents=True, exist_ok=True)
    n = 0
    for i in GT_IDS:
        P = V[i]
        for j, w in enumerate(P["words"]):
            cs = cands_of(w)
            if len(cs) < 2: continue
            if rev: cs = cs[::-1]
            f = d / f"{i}_{j:03d}.json"
            if f.exists(): continue
            if maxn is not None and n >= maxn: return
            png, mode = crop_png(i, P, j)
            prompt = (PROMPT_NEUTRAL if neutral else PROMPT).format(where=WHERE_BOX if mode == "box" else WHERE_NONE, context=context(P, j),
                                   options="\n".join(f"{LETTERS[k]}) {c}" for k, c in enumerate(cs)))
            try: pick, p, ms = ask_one(model, png, prompt, cs); err = None
            except Exception as e: pick, p, ms, err = w[0], None, 0, repr(e)
            f.write_text(json.dumps({"word": w[0], "cands": cs, "pick": pick, "p": p, "ms": ms, "mode": mode, "err": err}, ensure_ascii=False), encoding="utf-8")
            n += 1
            print(f"{i} {j:3d} {mode:<7} H {w[1]:.2f} {w[0]:<14} -> {pick:<14} p {p if p is None else round(p, 3)} {ms:.0f} ms {err or ''}", flush=True)


def answers(model):
    if "+" in model:   # cross-model agreement: change only when every listed answer set picks the same word
        As = [answers(m) for m in model.split("+")]
        return {k: dict(a, pick=a["pick"] if all(B[k]["pick"] == a["pick"] for B in As[1:]) else a["word"], p=None)
                for k, a in As[0].items() if all(k in B for B in As[1:])}
    if model.endswith("_both"):   # forward and reversed option order: change only when both orders pick the same word
        F, R = answers(model[:-5]), answers(model[:-5] + "_rev")
        return {k: dict(a, pick=a["pick"] if R[k]["pick"] == a["pick"] else a["word"], p=None if R[k]["pick"] != a["pick"] or a["p"] is None
                        or R[k]["p"] is None else (a["p"] + R[k]["p"]) / 2) for k, a in F.items() if k in R}
    d = OUT / "answers" / model.replace(":", "_")
    return {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in d.glob("*.json")} if d.exists() else {}


THRS = [-1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]   # flag a word if entropy > thr (-1 = every multi-candidate word)


_lex = {}
def lex_ok(w):
    """005a lexicon (OpenSubtitles sr/hr/bs frequency list or Hunspell sr/hr/bs)."""
    if w not in _lex: _lex[w] = correct.freq(w) > 0 or correct.known(w)
    return _lex[w]


def evaluate(V, A, thr, pmin=0.0, dia_only=False, lex=False):
    """Final words with the VLM's pick replacing the 007a word on flagged words. Returns metrics + fixed/broken counts."""
    per, nf, fixed, broken, changed, nw = {}, 0, 0, 0, 0, 0
    for i in GT_IDS:
        W = V[i]["words"]; gt = bake.gt_lines(i)
        out = []
        for j, w in enumerate(W):
            a = A.get(f"{i}_{j:03d}")
            o = w[0]
            if a and w[1] > thr:
                nf += 1
                ok = ((a["p"] is None or a["p"] >= pmin) and (not dia_only or fold(a["pick"]) == fold(w[0]))
                      and (not lex or lex_ok(a["pick"])))
                if ok: o = a["pick"]
            out.append(o)
        l0, l1 = tta.label([w[0] for w in W], gt), tta.label(out, gt)
        fixed += sum(a == 1 and b == 0 for a, b in zip(l0, l1)); broken += sum(a == 0 and b == 1 for a, b in zip(l0, l1))
        changed += sum(o != w[0] for o, w in zip(out, W)); nw += len(W)
        per[i] = dict(tta.page_score(out, i), wrong=sum(l1), n=len(out))
    r = tta.agg(per)
    r.update(thr=thr, pmin=pmin, dia_only=dia_only, lex=lex, flagged=nf, flagged_frac=nf / nw, fixed=fixed, broken=broken, changed=changed,
             n_wrong=sum(p["wrong"] for p in per.values()), n_words=nw)
    return r


def fold(w):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", w.replace("Đ", "D")) if not unicodedata.combining(c))


def cmd_score():
    V = load(); res = {"models": {}}
    base = evaluate(V, {}, 9)
    res["baseline"] = base
    print(f"007a baseline: recall {base['recall']:.1%} dia {base['dia']} wrong {base['n_wrong']}/{base['n_words']}")
    # oracle: GT word in candidate set of a flagged word
    names = sorted(p.name for p in (OUT / "answers").iterdir())
    both = [n[:-4] + "_both" for n in names if n.endswith("_rev") and n[:-4] in names]
    fwd = [n for n in names if not n.endswith("_rev") and "neutral" not in n]
    import itertools
    combos = ["+".join(c) for r in (2, 3) for c in itertools.combinations(fwd, r)] + (["+".join(both)] if len(both) > 1 else [])
    for m in names + both + combos:
        A = answers(m); rows = []
        ms = [a["ms"] for a in A.values() if not a["err"]]
        for thr in THRS:
            for pmin in (0.0, 0.5, 0.6, 0.7):
                for dia_only in (False, True):
                    for lex in (False, True):
                        rows.append(evaluate(V, A, thr, pmin, dia_only, lex))
        res["models"][m] = {"rows": rows, "n_answers": len(A), "errs": sum(bool(a["err"]) for a in A.values()),
                            "ms_median": float(np.median(ms)) if ms else None,
                            "modes": {k: sum(a["mode"] == k for a in A.values()) for k in ("box", "balloon", "page")}}
        print(f"\n{m}: {len(A)} answers, median {res['models'][m]['ms_median']:.0f} ms, modes {res['models'][m]['modes']}")
        for r in rows:
            if r["pmin"] == 0.0 and not r["dia_only"]:
                print(f"  H>{r['thr']:>4} {'lex' if r['lex'] else 'all'} flagged {r['flagged']:3d} ({r['flagged_frac']:.0%})"
                      f" recall {r['recall']:.1%} dia {r['dia']} wrong {r['n_wrong']}/{r['n_words']} fixed {r['fixed']} broken {r['broken']} changed {r['changed']}")
    # oracle per thr
    ora = {}
    for thr in THRS:
        n = 0
        for i in GT_IDS:
            gtset = set(bake.words(bake.gt_lines(i))); W = V[i]["words"]
            lab = tta.label([w[0] for w in W], bake.gt_lines(i))
            n += sum(1 for w, y in zip(W, lab) if y and w[1] > thr and len(cands_of(w)) > 1 and any(c in gtset for c in cands_of(w)))
        ora[thr] = n
    res["oracle_fixable"] = ora; print("\noracle (wrong 007a words, flagged, GT in candidates):", ora)
    json.dump(res, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def cmd_viewer():
    import html as H
    V = load(); R = json.load(open(OUT / "results.json", encoding="utf-8"))
    models = list(R["models"])
    As = {m: answers(m) for m in models}
    s = ["<html><meta charset=utf-8><style>body{font:13px sans-serif;margin:20px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 6px}"
         ".ok{background:#cfc}.bad{background:#fcc}.card{display:inline-block;vertical-align:top;border:1px solid #aaa;margin:4px;padding:4px;max-width:420px}"
         "img{max-width:400px;max-height:220px}</style><h1>007b grounded correction</h1>"]
    b = R["baseline"]
    s.append(f"<p>007a baseline: recall {b['recall']:.1%}, dia {b['dia']}, wrong {b['n_wrong']}/{b['n_words']}. Oracle fixable per threshold: {R['oracle_fixable']}</p>")
    for m in models:
        M = R["models"][m]
        s.append(f"<h2>{H.escape(m)}</h2><p>{M['n_answers']} answers, median {M['ms_median']:.0f} ms, crop modes {M['modes']}</p><table><tr>"
                 + "".join(f"<th>{k}</th>" for k in ("H &gt;", "p &ge;", "dia-only", "lex", "flagged", "frac", "recall", "dia", "wrong", "fixed", "broken")) + "</tr>")
        for r in M["rows"]:
            s.append("<tr>" + "".join(f"<td>{v}</td>" for v in (r["thr"], r["pmin"], r["dia_only"], r["lex"], r["flagged"], f"{r['flagged_frac']:.0%}", f"{r['recall']:.1%}",
                                                               r["dia"], f"{r['n_wrong']}/{r['n_words']}", r["fixed"], r["broken"])) + "</tr>")
        s.append("</table>")
    s.append("<h2>Words (flagged H &gt; 0 or with variants): green = pick in page GT, red = not</h2>")
    for i in GT_IDS:
        P = V[i]; gtset = set(bake.words(bake.gt_lines(i)))
        s.append(f"<h3>{i}</h3>")
        for j, w in enumerate(P["words"]):
            k = f"{i}_{j:03d}"
            if not any(k in A for A in As.values()): continue
            png = OUT / "crops" / f"{k}.png"
            im = cv2.imread(str(png)) if png.exists() else None
            if im is not None and im.shape[1] > 900: im = cv2.resize(im, (900, im.shape[0] * 900 // im.shape[1]), interpolation=cv2.INTER_AREA)
            img = base64.b64encode(cv2.imencode(".jpg", im)[1]).decode() if im is not None else ""
            cl = lambda x: "ok" if x in gtset else "bad"
            rows = "".join(f"<tr><td>{H.escape(m)}</td><td class={cl(A[k]['pick'])}>{H.escape(A[k]['pick'])}</td><td>{A[k]['p'] if A[k]['p'] is None else round(A[k]['p'], 2)}</td></tr>"
                           for m, A in As.items() if k in A)
            s.append(f"<div class=card><b>{j}</b> H {w[1]:.2f} · 007a <span class={cl(w[0])}>{H.escape(w[0])}</span> · cands "
                     + ", ".join(f"<span class={cl(c)}>{H.escape(c)}</span>" for c in cands_of(w))
                     + f"<br><small>{H.escape(context(P, j))}</small><br><img src='data:image/jpeg;base64,{img}'><table>{rows}</table></div>")
    (OUT / "viewer.html").write_text("".join(s), encoding="utf-8")
    print(OUT / "viewer.html")


def _selftest():
    assert fold("ŠĐČĆŽ") == "SDCCZ"
    assert cands_of(["VAS", 0, 1, 8, 1, ["VAŠ", "VAS", ""]]) == ["VAS", "VAŠ"]
    P = {"words": [["A", 0, 1, 8, 0, []], ["B", 0, 1, 8, 0, []], ["C", 0, 1, 8, 1, []]],
         "rec": [{"key": "k1", "region": (0, 0, 1, 1)}, None, None]}
    assert locate(P, 1) == ("k1", None) and locate(P, 2) == (None, None)
    assert context(P, 1) == "A [[B]]"
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "selftest": _selftest()
    elif a[0] == "ask": cmd_ask(a[1], int(a[a.index("--max") + 1]) if "--max" in a else None, "--rev" in a, "--neutral" in a)
    elif a[0] == "score": cmd_score()
    elif a[0] == "viewer": cmd_viewer()
