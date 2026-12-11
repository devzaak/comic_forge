# Side-by-side viewer for the 005a bake-off: ranked summary, then per page the GT, the page image (pan/zoom),
# every condition's text with matched words green / invented words orange, and per balloon crop the crop image
# next to the top crop-mode readers' text.
import html as H, json, os, re


def esc(s): return H.escape(s, quote=True)


def colour(text, gt_words, words_fn):
    pool = {}
    for w in gt_words: pool[w] = pool.get(w, 0) + 1
    out = []
    for line in text.splitlines():
        parts = []
        for tok in re.split(r"(\w+)", line):
            u = tok.upper()
            if re.fullmatch(r"\w+", tok):
                if pool.get(u, 0) > 0: pool[u] -= 1; parts.append(f'<span class="ok">{esc(tok)}</span>')
                else: parts.append(f'<span class="bad">{esc(tok)}</span>')
            else: parts.append(esc(tok))
        out.append("".join(parts))
    return "<br>".join(out)


def html(rows, OUT, IDS, gt_lines, title):
    import bake
    crops = json.loads((OUT / "crops.json").read_text())
    rel = lambda p: os.path.relpath(p, OUT).replace("\\", "/")
    s = [f"""<!doctype html><meta charset="utf-8"><title>{esc(title)}</title><style>
body{{font:13px system-ui;margin:16px;background:#fafafa}} table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:2px 6px;vertical-align:top}}
th{{background:#eee;position:sticky;top:0}} .ok{{color:#070}} .bad{{color:#c50;font-weight:600}} .txt{{font:12px ui-monospace,monospace;white-space:normal;max-width:520px}}
.pane{{width:900px;height:420px;overflow:auto;border:1px solid #999;background:#fff}} .pane img{{transform-origin:0 0;image-rendering:auto}}
.crop{{max-width:420px;max-height:220px;border:1px solid #999}} h2{{margin-top:32px;border-top:3px solid #333;padding-top:8px}}
.gt{{font:12px ui-monospace,monospace;background:#fff;border:1px solid #ccc;padding:4px}}</style>
<h1>{esc(title)}</h1>
<p>Ranked by quality (GT word recall, then order-free CER). Precision = share of output words that match GT (low = invented/garbled words).
Dia = GT words with Č Ć Ž Š Đ read exactly. Invented = distinct output words that appear nowhere in the page GT (misreads + made-up words; immune to tile-overlap duplicates). Time = mean per GT page incl. all crops/tiles.
Modes: page = whole page in one call; crops = one call per detected balloon; tiles = detector-free overlapping grid. Var: raw / l2 / l4 = Lanczos factor.</p>
<table><tr><th>#</th><th>reader</th><th>var</th><th>mode</th><th>recall</th><th>precision</th><th>dia</th><th>invented (distinct non-GT words)</th><th>invented with diacritic</th><th>CER</th><th>s/page</th><th>VRAM peak MB</th><th>errors</th></tr>"""]
    for k, r in enumerate(rows):
        s.append(f"<tr><td>{k+1}</td><td>{esc(r['reader'])}</td><td>{r['var']}</td><td>{r['mode']}</td><td><b>{r['recall']:.1%}</b> ({r['hits']}/{r['gt']})</td>"
                 f"<td>{r['precision']:.1%}</td><td>{r['dia']}</td><td>{r['invented']}</td><td>{r['invented_dia']}</td><td>{r['cer']:.1%}</td><td>{r['ms_page']/1000:.1f}</td><td>{r['vram']}</td><td>{r['errs']}</td></tr>")
    s.append("</table>")
    top_crop = [r for r in rows if r["mode"] == "crops"][:5]
    for i in IDS:
        gt = gt_lines(i)
        gw = bake.words(gt) if gt else []
        s.append(f"<h2>{i}</h2><div class='pane'><img src='{rel(OUT / 'imgs' / f'{i}_l2_page.png')}' onclick=\"this.style.transform=this.style.transform?'':'scale(2)'\" title='click: 2x'></div>")
        if gt: s.append(f"<details><summary>GT ({len(gw)} words)</summary><div class='gt'>{'<br>'.join(map(esc, gt))}</div></details>")
        s.append("<table><tr><th>reader / var / mode</th><th>recall</th><th>prec</th><th>dia</th><th>CER</th><th>s</th><th>text (green = GT word, orange = not in GT)</th></tr>")
        for r in rows:
            p = r["pages"].get(i)
            if not p: continue
            m = f"{p['recall']:.0%}</td><td>{p['precision']:.0%}</td><td>{p['dia_hits']}/{p['dia_total']}</td><td>{p['cer']:.0%}" if "recall" in p else "-</td><td>-</td><td>-</td><td>-"
            s.append(f"<tr><td>{esc(r['reader'])} {r['var']} {r['mode']}</td><td>{m}</td><td>{p['ms']/1000:.1f}</td>"
                     f"<td><details><summary>{esc(p['text'][:70])}…</summary><div class='txt'>{colour(p['text'], gw, bake.words)}</div></details></td></tr>")
        s.append("</table>")
        # Per balloon: crop image (l4) + top crop-mode readers.
        s.append("<details><summary>Per-balloon crops vs top crop-mode readers</summary><table><tr><th>crop (Lanczos 4x)</th>" +
                 "".join(f"<th>{esc(r['reader'])} {r['var']}</th>" for r in top_crop) + "</tr>")
        for k in range(len(crops[i]["crops"])):
            stem = f"{i}_l4_c{k:02d}"
            cells = []
            for r in top_crop:
                c = OUT / "reads" / r["reader"] / f"{i}_{r['var']}_c{k:02d}.json"
                t = json.loads(c.read_text(encoding="utf-8"))["text"] if c.exists() else ""
                cells.append(f"<td class='txt'>{colour(t, gw, bake.words)}</td>")
            s.append(f"<tr><td><img class='crop' src='{rel(OUT / 'imgs' / (stem + '.png'))}'></td>{''.join(cells)}</tr>")
        s.append("</table></details>")
    return "\n".join(s)
