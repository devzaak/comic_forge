using System.Net;
using System.Text;

// Side-by-side viewer: every method of one page shows the same normalised region at the same output scale,
// so zoomed crops compare like for like. Move over the thumbnail (or click a pane) to pan; the zoom is global.
static class Viewer
{
    static string Color(double c) => c >= 0.9 ? "#1a9850" : c >= 0.75 ? "#5aa02c" : c >= 0.5 ? "#e08214" : "#d73027";
    static string E(string s) => WebUtility.HtmlEncode(s);
    static string P(double? v) => v is double d ? d.ToString("P1") : "";

    public static string Html(List<Run> runs, List<Target> targets, List<Judge.Summary> summary, string title)
    {
        var sb = new StringBuilder();
        sb.Append($$"""
<!DOCTYPE html><html><head><meta charset="utf-8"><title>{{E(title)}}</title><style>
body{font:13px system-ui;margin:16px;background:#f4f4f4;color:#222} table{border-collapse:collapse;margin:6px 0} td,th{border:1px solid #ccc;padding:2px 6px;text-align:right;background:#fff}
td.t,th.t{text-align:left} .mono{font-family:Consolas,monospace} .bad{color:#d73027;font-weight:600}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:flex-start} .nav{position:relative;flex:0 0 auto} .nav img{width:240px;display:block;cursor:crosshair}
.nav .box{position:absolute;border:2px solid #e3008c;pointer-events:none}
.pane{width:var(--pw);height:var(--ph);background:#ddd no-repeat;border:1px solid #999;cursor:pointer} .pane.raw{image-rendering:pixelated}
.cap{font-size:12px;width:var(--pw)} section{margin-top:26px;border-top:2px solid #bbb;padding-top:6px} details{margin:4px 0} .ocr td{font-size:12px}
:root{--pw:420px;--ph:300px}
</style></head><body><h1>{{E(title)}}</h1>
<p>Recall = share of hand-GT words (uppercase multiset) found by the OCR judge. HR = real Croatian pages, SY = synthetic diacritic lettering (exact GT), IT = Italian page degraded to 0.33x, scored by word F1 against the OCR of its full-res original.
Diacritic = GT words with Č Ć Ž Š Đ that were read exactly. False diacritic = OCR words with a diacritic that no GT word supports: the invented-glyph signal. Regress = HR pages whose recall fell below raw.
Confidence is shown only as a collapse flag; spike 002 showed it cannot rank upscalers.</p>
<p>Zoom (output px per screen px): <select id=zoom><option>0.25</option><option selected>0.5</option><option>1</option><option>2</option></select>
Pane <select id=psize><option value="420x300" selected>420x300</option><option value="640x420">640x420</option><option value="900x560">900x560</option></select>
<label><input type=checkbox id=hideraw> hide raw</label></p>
<table><tr><th class=t>method</th><th>HR recall</th><th>HR diacritic</th><th>HR regress</th><th>SY recall</th><th>SY diacritic</th><th>SY false diacritic</th><th>IT F1</th><th>upscale ms / HR page</th><th>OCR ms / page</th><th>collapses</th><th>wrong size</th></tr>
""");
        foreach (var s in summary)
            sb.Append($"<tr><td class=t><b>{E(s.Method)}</b></td><td>{s.HrRecall}</td><td>{s.HrDia}</td><td{(s.HrRegressions > 0 ? " class=bad" : "")}>{s.HrRegressions}</td><td>{s.SyRecall}</td><td>{s.SyDia}</td><td{(s.SyFalseDia > 0 ? " class=bad" : "")}>{s.SyFalseDia}</td><td>{s.ItF1}</td><td>{s.UpMsHr:F0}</td><td>{s.OcrMs:F0}</td><td>{s.Catastrophes}</td><td>{s.WrongSize}</td></tr>");
        sb.Append("</table><p>Pages: ");
        foreach (var t in targets) sb.Append($"<a href=\"#{t.Id}\">{t.Id}</a> ");
        sb.Append("</p>");

        foreach (var t in targets)
        {
            var pr = runs.Where(r => r.Id == t.Id).ToList();
            var raw = pr.FirstOrDefault(r => r.Method == "raw");
            if (raw == null) continue;
            // Default view: centre of the first line raw OCR found, else upper middle.
            double cx = 0.5, cy = 0.3;
            if (raw.Lines.Count > 0) { var b = raw.Lines[0].Box; cx = b.Average(p => p[0]) / raw.W; cy = b.Average(p => p[1]) / raw.H; }
            sb.Append($"<section id=\"{t.Id}\" data-w=\"{t.DstW}\" data-h=\"{t.DstH}\" data-cx=\"{cx:F4}\" data-cy=\"{cy:F4}\"><h2>{t.Id} <small>{t.Kind}, source {t.SrcW}x{t.SrcH}, factor x{t.Factor:F2}, target {t.DstW}x{t.DstH}</small></h2>");
            sb.Append("<table><tr><th class=t>method</th><th>size</th><th>upscale ms</th><th>OCR ms</th><th>lines</th><th>char conf</th><th>GT recall</th><th>diacritic</th><th>false diacritic</th><th>F1 vs full-res</th></tr>");
            foreach (var r in pr)
            {
                bool regress = r.Method != "raw" && r.GtRecall < raw.GtRecall;
                sb.Append($"<tr><td class=t>{E(r.Method)}</td><td{(r.SizeOk ? "" : " class=bad")}>{r.W}x{r.H}</td><td>{r.UpMs:F0}</td><td>{r.OcrMs:F0}</td><td>{r.Lines.Count}</td><td{(r.Catastrophe ? " class=bad" : "")}>{r.CharConf:F3}</td>" +
                    $"<td{(regress ? " class=bad" : "")}>{P(r.GtRecall)}{(r.GtWords is int n ? $" ({r.GtHits}/{n})" : "")}</td><td>{(r.DiaTotal is int d ? $"{r.DiaHits}/{d}" : "")}</td><td class=\"t mono\">{(r.FalseDia is { Count: > 0 } f ? E(string.Join(" ", f)) : "")}</td><td>{P(r.RefF1)}</td></tr>");
            }
            sb.Append($"</table><div class=row><div class=nav><img src=\"{raw.Img}\"><div class=box></div></div>");
            foreach (var r in pr)
                sb.Append($"<div{(r.Method == "raw" ? " class=rawcol" : "")}><div class=\"pane{(r.Method == "raw" ? " raw" : "")}\" data-src=\"{r.Img}\"></div><div class=cap><b>{E(r.Method)}</b> {(r.GtRecall is double g ? $"recall {g:P0}" : r.RefF1 is double f1 ? $"F1 {f1:P0}" : "")} {(r.UpMs is double u ? $"· {u:F0} ms" : "")}</div></div>");
            sb.Append("</div>");
            foreach (var r in pr)
            {
                sb.Append($"<details><summary>{E(r.Method)}: OCR text ({r.Lines.Count} lines){(r.Missed is { Count: > 0 } m ? $", {m.Count} GT words missed" : "")}</summary>");
                if (r.Missed is { Count: > 0 } mm) sb.Append($"<p class=mono>missed: {E(string.Join(" ", mm))}</p>");
                sb.Append("<table class=ocr><tr><th>mean</th><th>min</th><th class=t>text</th></tr>");
                foreach (var l in r.Lines) sb.Append($"<tr><td style=\"color:{Color(l.Mean)}\">{l.Mean:F3}</td><td>{l.Min:F2}</td><td class=\"t mono\">{E(l.Text)}</td></tr>");
                sb.Append("</table></details>");
            }
            sb.Append("</section>");
        }
        sb.Append("""
<script>
const zoomSel=document.getElementById('zoom'), psize=document.getElementById('psize');
function render(sec){
  const dw=+sec.dataset.w, dh=+sec.dataset.h, cx=+sec.dataset.cx, cy=+sec.dataset.cy, z=+zoomSel.value;
  let pw=0, ph=0;
  sec.querySelectorAll('.pane').forEach(p=>{ pw=p.clientWidth; ph=p.clientHeight;
    p.style.backgroundSize=`${dw*z}px ${dh*z}px`; p.style.backgroundPosition=`${pw/2-cx*dw*z}px ${ph/2-cy*dh*z}px`; });
  const img=sec.querySelector('.nav img'), box=sec.querySelector('.nav .box'), iw=img.clientWidth, ih=img.clientHeight;
  const bw=pw/(dw*z)*iw, bh=ph/(dh*z)*ih;
  Object.assign(box.style,{left:(cx*iw-bw/2)+'px',top:(cy*ih-bh/2)+'px',width:bw+'px',height:bh+'px'});
}
const io=new IntersectionObserver(es=>es.forEach(e=>{ if(!e.isIntersecting) return;
  e.target.querySelectorAll('.pane').forEach(p=>p.style.backgroundImage=`url("${p.dataset.src}")`); render(e.target); io.unobserve(e.target); }),{rootMargin:'400px'});
document.querySelectorAll('section').forEach(sec=>{
  io.observe(sec);
  const img=sec.querySelector('.nav img');
  const pan=ev=>{ const r=img.getBoundingClientRect(); sec.dataset.cx=(ev.clientX-r.left)/r.width; sec.dataset.cy=(ev.clientY-r.top)/r.height; render(sec); };
  img.addEventListener('mousemove',ev=>{ if(ev.buttons||ev.shiftKey) pan(ev); }); img.addEventListener('click',pan);
  img.addEventListener('load',()=>render(sec));
  sec.querySelectorAll('.pane').forEach(p=>p.addEventListener('click',ev=>{ const r=p.getBoundingClientRect(), z=+zoomSel.value;
    sec.dataset.cx=+sec.dataset.cx+(ev.clientX-r.left-r.width/2)/(+sec.dataset.w*z); sec.dataset.cy=+sec.dataset.cy+(ev.clientY-r.top-r.height/2)/(+sec.dataset.h*z); render(sec); }));
});
const all=()=>document.querySelectorAll('section').forEach(render);
zoomSel.onchange=all;
psize.onchange=()=>{ const [w,h]=psize.value.split('x'); document.documentElement.style.setProperty('--pw',w+'px'); document.documentElement.style.setProperty('--ph',h+'px'); all(); };
document.getElementById('hideraw').onchange=ev=>document.querySelectorAll('.rawcol').forEach(c=>c.style.display=ev.target.checked?'none':'');
</script></body></html>
""");
        return sb.ToString();
    }
}
