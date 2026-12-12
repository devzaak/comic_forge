# Viewer for 007a: ranked table, confidence (AUROC + catch curve), then per page the l2 image, GT, and the fused read with
# each word shaded by its consensus entropy (green = right, orange = wrong; darker background = higher entropy), plus the
# 8 raw augmented reads side by side.
import html as H, json, os
import bake


def esc(s): return H.escape(str(s), quote=True)
def fmt(x, p=3): return "-" if x is None else f"{x:.{p}f}"


def html(rows, OUT, AUGS, BEST):
    rel = lambda p: os.path.relpath(p, OUT).replace("\\", "/")
    s = [f"""<!doctype html><meta charset="utf-8"><title>007a TTA consensus read</title><style>
body{{font:13px system-ui;margin:16px;background:#fafafa}} table{{border-collapse:collapse;margin:6px 0}} td,th{{border:1px solid #ccc;padding:2px 6px;vertical-align:top}}
th{{background:#eee}} .w{{display:inline-block;margin:1px;padding:0 2px;border-radius:2px;font:12px ui-monospace,monospace}}
.ok{{color:#060}} .bad{{color:#b40;font-weight:700;text-decoration:underline}} .pane{{width:900px;height:420px;overflow:auto;border:1px solid #999;background:#fff}}
.txt{{font:11px ui-monospace,monospace;max-width:300px}} h2{{margin-top:28px;border-top:3px solid #333;padding-top:6px}} .gt{{font:12px ui-monospace,monospace;background:#fff;border:1px solid #ccc;padding:4px}}
.bar{{display:inline-block;height:10px;background:#47a}}</style>
<h1>007a: TTA consensus read (qwen3.5:9b, 8 augmented reads, Needleman-Wunsch fusion)</h1>
<p>Recall / dia / invented / CER as in 005a (6 GT pages, 540 words, 84 diacritic words). Wrong word = fused output word not matched in the page GT multiset.
AUROC = how well a score ranks wrong words above right ones (0.5 = chance). <b>entropy</b> = normalised vote entropy of the word's alignment column over the 8 reads;
<b>xreader</b> = 005a/005c agreement (how many of the 3 005a fusion readers have the word on that page); H+xr = entropy − xreader/3.</p>
<table><tr><th>config</th><th>recall</th><th>dia /84</th><th>precision</th><th>invented</th><th>CER</th><th>wrong/out words</th><th>AUROC entropy</th><th>AUROC 1-p</th><th>AUROC tta-set</th><th>AUROC xreader</th><th>AUROC H+xr</th><th>s/page</th></tr>"""]
    for r in rows:
        a = r["auroc"]
        s.append(f"<tr><td>{esc(r['name'])}</td><td><b>{r['recall']:.1%}</b> ({r['hits']}/{r['gt']})</td><td>{r['dia']}</td><td>{r['precision']:.1%}</td><td>{r['invented']}</td>"
                 f"<td>{r['cer']:.1%}</td><td>{r['n_wrong']}/{r['n_words']}</td><td>{fmt(a['entropy'])}</td><td>{fmt(a['1-p_winner'])}</td><td>{fmt(a['tta_set_support'])}</td>"
                 f"<td>{fmt(a['xreader_support'])}</td><td>{fmt(a['entropy+xreader'])}</td><td>{fmt(r.get('s_page'), 1)}</td></tr>")
    s.append("</table>")
    main = [r for r in rows if r["name"] in (BEST, "TTA N=8 page v1 centre-star over flattened read", "TTA N=8 page line-group fusion (dict before)")]
    base = rows[0]
    s.append("<h2>Catch curve: flag top k% of output words -> share of wrong words caught</h2><table><tr><th>config / signal</th>" +
             "".join(f"<th>top {k}%</th>" for k in base["curve"]["entropy"]) + "</tr>")
    for r in [base] + main:
        for sig in ("entropy", "xreader_support", "entropy+xreader"):
            if r is base and sig != "xreader_support": continue
            c = r["curve"][sig]
            s.append(f"<tr><td>{esc(r['name'])} / {sig}</td>" + "".join(f"<td>{fmt(v and v*100, 0)}% <span class='bar' style='width:{(v or 0)*60:.0f}px'></span></td>" for v in c.values()) + "</tr>")
    s.append("</table>")
    best = next((r for r in rows if r["name"] == BEST), None)
    if not best: return "\n".join(s)
    s.append(f"<h2>Per page: {esc(best['name'])}</h2><p>Each word: background darkness = entropy (white 0, dark 1). Hover for entropy, winner share, reads containing it, 005a reader support.</p>")
    for i in bake.IDS:
        gt = bake.gt_lines(i)
        ws = [w for w in best["words"] if w["page"] == i]
        s.append(f"<h2>{i}</h2><div class='pane'><img src='{rel(OUT / 'imgs' / f'{i}_l2_page.png')}' onclick=\"this.style.transform=this.style.transform?'':'scale(2)'\"></div>")
        if gt: s.append(f"<details><summary>GT</summary><div class='gt'>{'<br>'.join(map(esc, gt))}</div></details>")
        if ws:
            p = best["pages"][i]
            s.append(f"<p>recall {p['recall']:.0%}, dia {p['dia_hits']}/{p['dia_total']}, missed: <span class='txt'>{esc(' '.join(p['missed']))}</span></p><div>")
            for w in ws:
                g = int(255 - 150 * w["h"])
                s.append(f"<span class='w {'bad' if w['wrong'] else 'ok'}' style='background:rgb({g},{g},255)' title='H={w['h']:.2f} p={w['p']:.2f} reads={w['s']}/8 xr={w['xr']}/3'>{esc(w['w'])}</span>")
            s.append("</div>")
        s.append("<details><summary>8 augmented reads</summary><table><tr>" + "".join(f"<th>{a}</th>" for a in AUGS) + "</tr><tr>")
        for a in AUGS:
            f = OUT / "reads" / a / f"{i}_{a}_page.json"
            t = json.loads(f.read_text(encoding="utf-8"))["text"] if f.exists() else ""
            s.append(f"<td class='txt'>{esc(t).replace(chr(10), '<br>')}</td>")
        s.append("</tr></table></details>")
    return "\n".join(s)
