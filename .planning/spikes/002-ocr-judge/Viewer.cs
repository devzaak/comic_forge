using System.Net;
using System.Text;

static class Viewer
{
    static string Color(float c) => c >= 0.9 ? "#1a9850" : c >= 0.75 ? "#91cf60" : c >= 0.5 ? "#fc8d59" : "#d73027";

    public static string Html(List<PageRun> runs, string title)
    {
        var sb = new StringBuilder();
        sb.Append($$"""
<!DOCTYPE html><html><head><meta charset="utf-8"><title>002 ocr-judge</title><style>
body{font:13px system-ui;margin:16px;background:#fafafa} table{border-collapse:collapse} td,th{border:1px solid #ccc;padding:2px 6px;text-align:right}
td.t{text-align:left;font-family:Consolas,monospace} .row{display:flex;gap:12px;align-items:flex-start;overflow-x:auto}
.col{flex:0 0 520px} .wrap{position:relative} .wrap img{width:100%;display:block} .wrap svg{position:absolute;inset:0;width:100%;height:100%}
.col img:hover{cursor:zoom-in} h2{margin-top:28px}
</style></head><body><h1>Spike 002 ocr-judge</h1><p>{{WebUtility.HtmlEncode(title)}}. Box colour = line mean char confidence: green &ge;0.9, light green &ge;0.75, orange &ge;0.5, red &lt;0.5. Click an image to open full size.</p>
<table><tr><th>page</th><th>variant</th><th>size</th><th>ms</th><th>lines</th><th>chars</th><th>char-weighted conf</th><th>line conf</th><th>lines &lt;0.5</th><th>GT word recall</th><th>GT diacritic words</th><th>word F1 vs ref</th><th>deterministic</th></tr>
""");
        foreach (var r in runs)
            sb.Append($"<tr><td class=t>{r.Page}</td><td class=t>{r.Variant}</td><td>{r.W}x{r.H}</td><td>{r.MedianMs:F0}</td><td>{r.Lines.Count}</td><td>{r.Chars}</td><td>{r.CharConf:F3}</td><td>{r.LineConf:F3}</td><td>{r.LowFrac:P0}</td><td>{(r.GtRecall is double g ? g.ToString("P0") : "")}</td><td>{r.GtDiacritic}</td><td>{(r.RefF1 is double f ? f.ToString("P0") : "")}</td><td>{r.Deterministic}</td></tr>");
        sb.Append("</table>");
        foreach (var page in runs.GroupBy(r => r.Page))
        {
            sb.Append($"<h2>{page.Key}</h2><div class=row>");
            foreach (var r in page)
            {
                sb.Append($"<div class=col><b>{r.Variant}</b> {r.W}x{r.H}, {r.MedianMs:F0} ms, conf {r.CharConf:F3}<div class=wrap><a href=\"{r.Img}\" target=_blank><img src=\"{r.Img}\"></a>");
                sb.Append($"<svg viewBox=\"0 0 {r.W} {r.H}\" preserveAspectRatio=\"none\">");
                foreach (var l in r.Lines)
                    sb.Append($"<polygon points=\"{string.Join(" ", l.Box.Select(p => $"{p[0]},{p[1]}"))}\" fill=\"none\" stroke=\"{Color(l.Mean)}\" stroke-width=\"{Math.Max(1, r.W / 400)}\"><title>{WebUtility.HtmlEncode(l.Text)} ({l.Mean:F3})</title></polygon>");
                sb.Append("</svg></div><table><tr><th>mean</th><th>min</th><th>text</th></tr>");
                foreach (var l in r.Lines)
                    sb.Append($"<tr><td style=\"color:{Color(l.Mean)}\">{l.Mean:F3}</td><td>{l.Min:F2}</td><td class=t>{WebUtility.HtmlEncode(l.Text)}</td></tr>");
                sb.Append("</table></div>");
            }
            sb.Append("</div>");
        }
        return sb.Append("</body></html>").ToString();
    }
}
