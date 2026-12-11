// Spike 002 ocr-judge: RapidOcrNet (PP-OCR ONNX, CPU ORT) on real scans.
// Usage: OcrJudge --out <dir> [--variants raw,l2] [--model v5|v6t|v6s|v6m] [--preset default|python]
//                 [--gt <dir with <page-stem>.txt>] [--ref raw] [--runs 3] <img>...
// Variant = '+'-joined ops applied to the decoded page: a<f> INTER_AREA, l<f> Lanczos4, c<f> cubic. "raw" = none.
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using OpenCvSharp;
using RapidOcrNet;
using SkiaSharp;

CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
Console.OutputEncoding = Encoding.UTF8;

var opt = new Dictionary<string, string> { ["out"] = "out", ["variants"] = "raw", ["model"] = "v5", ["preset"] = "default", ["runs"] = "3", ["minscore"] = "0" };
var images = new List<string>();
for (int i = 0; i < args.Length; i++)
    if (args[i].StartsWith("--")) opt[args[i][2..]] = args[++i]; else images.Add(args[i]);
if (opt.ContainsKey("synth")) images.AddRange(Synth.Generate(Path.Combine(Path.GetFullPath(opt["out"]), "synth")));
if (images.Count == 0) { Console.Error.WriteLine("no images"); return 2; }

string outDir = Path.GetFullPath(opt["out"]);
Directory.CreateDirectory(Path.Combine(outDir, "img"));
string[] variants = opt["variants"].Split(',');
int runs = int.Parse(opt["runs"]);

var models = opt["model"] switch
{
    "v5" => RapidOcrModelSet.PPOCRv5Latin,
    "v6t" => RapidOcrModelSet.PPOCRv6Tiny,
    "v6s" => RapidOcrModelSet.PPOCRv6Small,
    "v6m" => RapidOcrModelSet.PPOCRv6Medium,
    var m => throw new ArgumentException("model " + m),
};
// Preset paths are relative to the CWD, not the exe; pin them (product: resolve under ModelsDirectory).
string Abs(string p) => Path.Combine(opt.GetValueOrDefault("models") ?? AppContext.BaseDirectory, p);
models = models with { DetModelPath = Abs(models.DetModelPath), ClsModelPath = Abs(models.ClsModelPath), RecModelPath = Abs(models.RecModelPath), KeysPath = Abs(models.KeysPath) };
// TextScore filter off by default: a judge must see weak lines, not have them silently dropped.
var options = (opt["preset"] == "python" ? RapidOcrOptions.PythonCompat : RapidOcrOptions.Default) with { TextScore = float.Parse(opt["minscore"]) };
if (opt.TryGetValue("imgresize", out var ir)) options = options with { ImgResize = int.Parse(ir) };
if (opt.TryGetValue("limitside", out var ls)) options = options with { LimitSideLen = int.Parse(ls), MaxSideLen = Math.Max(options.MaxSideLen, int.Parse(ls) * 3) };
Console.WriteLine($"model={opt["model"]} rec={models.RecModelPath} preset={opt["preset"]} options={options}");
Console.WriteLine($"ORT providers: {string.Join(",", Microsoft.ML.OnnxRuntime.OrtEnv.Instance().GetAvailableProviders())}  ORT={typeof(Microsoft.ML.OnnxRuntime.InferenceSession).Assembly.GetName().Version}");

var sw = Stopwatch.StartNew();
using var ocr = new RapidOcr();
ocr.InitModels(models, 0);
Console.WriteLine($"init {sw.ElapsedMilliseconds} ms");

var results = new List<PageRun>();
foreach (var path in images)
{
    string stem = Path.GetFileNameWithoutExtension(path);
    string tag = Path.GetFileName(Path.GetDirectoryName(path)!) is var d && d.Contains("Ksabaras") ? "HR" : "IT";
    string id = stem.StartsWith("SY_") ? stem : $"{tag}_{stem.Replace(' ', '_')}";
    using var src = Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);
    string? gtPath = new[] { opt.GetValueOrDefault("gt") ?? "", Path.GetDirectoryName(path)! }.Select(dir => Path.Combine(dir, id + ".txt")).FirstOrDefault(File.Exists);
    string[]? gt = gtPath == null ? null : File.ReadAllLines(gtPath, Encoding.UTF8).Where(l => l.Trim().Length > 0).ToArray();
    PageRun? refRun = null;
    foreach (var v in variants)
    {
        using var img = ApplyVariant(src, v);
        Cv2.ImEncode(".png", img, out byte[] png);
        string imgName = $"img/{id}_{v.Replace(':', '-')}.png";
        File.WriteAllBytes(Path.Combine(outDir, imgName), png);
        using var bmp = SKBitmap.Decode(png);

        var times = new List<double>();
        OcrResult? first = null; bool deterministic = true;
        for (int r = 0; r < runs + 1; r++) // run 0 = warm-up for this shape
        {
            var t = Stopwatch.StartNew();
            var res = ocr.Detect(bmp, options, CancellationToken.None);
            t.Stop();
            if (r > 0) times.Add(t.Elapsed.TotalMilliseconds);
            if (first == null) first = res;
            else deterministic &= Signature(first) == Signature(res);
        }
        var lines = first!.TextBlocks
            .Select(b => new Line(b.Text, b.CharScores is { Length: > 0 } s ? s.Average() : 0f, b.CharScores is { Length: > 0 } s2 ? s2.Min() : 0f,
                b.CharScores?.Length ?? 0, b.BoxScore, b.BoxPoints.Select(p => new[] { p.X, p.Y }).ToArray()))
            .OrderBy(l => l.Box.Min(p => p[1]) / 8).ThenBy(l => l.Box.Min(p => p[0])).ToList();
        times.Sort();
        var run = new PageRun(id, v, img.Width, img.Height, imgName, lines, times[times.Count / 2], first.DbNetTime, deterministic);
        run.Score(gt, v == opt.GetValueOrDefault("ref") ? null : refRun);
        if (v == opt.GetValueOrDefault("ref")) refRun = run;
        results.Add(run);
        Console.WriteLine($"\n== {id} [{v}] {img.Width}x{img.Height}  {run.MedianMs:F0} ms (det {run.DetMs:F0})  lines={lines.Count} chars={run.Chars} " +
            $"charConf={run.CharConf:F3} lineConf={run.LineConf:F3} low<0.5={run.LowFrac:P0} det={deterministic}" +
            (run.GtRecall is double g ? $"  GT word recall={g:P0} diacritic words={run.GtDiacritic}" : "") +
            (run.RefF1 is double f ? $"  vs[{opt["ref"]}] wordF1={f:P0}" : ""));
        foreach (var l in lines) Console.WriteLine($"  {l.Mean:F3} min {l.Min:F2}  {l.Text}");
    }
}

File.WriteAllText(Path.Combine(outDir, "results.json"), JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
File.WriteAllText(Path.Combine(outDir, "viewer.html"), Viewer.Html(results, $"model {opt["model"]}, preset {opt["preset"]}"), Encoding.UTF8);
Console.WriteLine($"\nwrote {outDir}\\viewer.html");
return 0;

static Mat ApplyVariant(Mat src, string v)
{
    var cur = src.Clone();
    if (v == "raw") return cur;
    foreach (var op in v.Split('+'))
    {
        if (op[0] == 'r') // r<x>:<y>:<w>:<h> crop
        {
            var q = op[1..].Split(':').Select(int.Parse).ToArray();
            var crop = new Mat(cur, new Rect(q[0], q[1], q[2], q[3])).Clone();
            cur.Dispose(); cur = crop; continue;
        }
        double f = double.Parse(op[1..]);
        var interp = op[0] switch { 'a' => InterpolationFlags.Area, 'l' => InterpolationFlags.Lanczos4, 'c' => InterpolationFlags.Cubic, _ => throw new ArgumentException(op) };
        var next = new Mat();
        Cv2.Resize(cur, next, new Size(), f, f, interp);
        cur.Dispose(); cur = next;
    }
    return cur;
}

static string Signature(OcrResult r) => string.Join("|", r.TextBlocks.Select(b => b.Text + ":" + string.Join(",", b.CharScores ?? [])));

record Line(string Text, float Mean, float Min, int NChars, float BoxScore, int[][] Box);

record PageRun(string Page, string Variant, int W, int H, string Img, List<Line> Lines, double MedianMs, float DetMs, bool Deterministic)
{
    public int Chars => Lines.Sum(l => l.NChars);
    public double CharConf => Chars == 0 ? 0 : Lines.Sum(l => (double)l.Mean * l.NChars) / Chars;
    public double LineConf => Lines.Count == 0 ? 0 : Lines.Average(l => l.Mean);
    public double LowFrac => Lines.Count == 0 ? 0 : Lines.Count(l => l.Mean < 0.5) / (double)Lines.Count;
    public double? GtRecall { get; private set; }
    public string? GtDiacritic { get; private set; }
    public double? RefF1 { get; private set; }

    public void Score(string[]? gt, PageRun? reference)
    {
        var mine = Words(Lines.Select(l => l.Text));
        if (gt != null)
        {
            var g = Words(gt);
            GtRecall = Recall(g, mine);
            var dia = g.Where(w => w.IndexOfAny("ČĆŽŠĐ".ToCharArray()) >= 0).ToList();
            GtDiacritic = $"{Recall(dia, mine) * dia.Count:F0}/{dia.Count}";
        }
        if (reference != null)
        {
            var refW = Words(reference.Lines.Select(l => l.Text));
            double rec = Recall(refW, mine), prec = Recall(mine, refW);
            RefF1 = rec + prec == 0 ? 0 : 2 * rec * prec / (rec + prec);
        }
    }

    // Uppercase word multiset; comics letter in caps, so case is noise.
    public static List<string> Words(IEnumerable<string> lines) =>
        lines.SelectMany(l => System.Text.RegularExpressions.Regex.Split(l.ToUpperInvariant(), @"[^\p{L}\p{N}]+")).Where(w => w.Length > 0).ToList();

    static double Recall(List<string> want, List<string> have)
    {
        if (want.Count == 0) return 1;
        var pool = have.GroupBy(w => w).ToDictionary(g => g.Key, g => g.Count());
        int hit = 0;
        foreach (var w in want) if (pool.TryGetValue(w, out int c) && c > 0) { hit++; pool[w] = c - 1; }
        return hit / (double)want.Count;
    }
}
