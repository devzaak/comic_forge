// Shared SR judge for spikes 003a-c (classical, SPAN, Real-ESRGAN).
// It is a separate process on purpose: RapidOcrNet ships the CPU onnxruntime.dll, which silently replaces
// the DirectML one in any app that references both (spikes 001/002). SR apps write PNGs; this tool scores them.
//
//   SrJudge prep  --out <inputs> [--hr 001,002,...] [--it 10.jpg,...]
//       writes <inputs>/<id>.png (what an upscaler must read), ref/<id>.png (IT full-res), gt/<id>.txt, targets.json
//   SrJudge score --inputs <inputs> --out <dir> [--model v6m] [--models <dir>] [--recpar 4] name=<candDir> ...
//       "raw" (the inputs themselves) is always scored first as the baseline; writes results.json + viewer.html.
//
// Upscaler contract: for every target in targets.json read <inputs>/<Id>.png and write <candDir>/<Id>.png of exactly
// DstW x DstH. Optional <candDir>/timing.json = {"<Id>": milliseconds}. OCR results are cached next to each PNG
// as <Id>.<model>.ocr.json (reused while newer than the PNG), so 003b/003c can re-score 003a's dirs for free.
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using OpenCvSharp;
using RapidOcrNet;
using SkiaSharp;

CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Console.OutputEncoding = Encoding.UTF8;

if (args.Length == 0) { Console.Error.WriteLine("usage: SrJudge prep|score ..."); return 2; }
var opt = new Dictionary<string, string>();
var pos = new List<string>();
for (int i = 1; i < args.Length; i++)
    if (args[i].StartsWith("--")) opt[args[i][2..]] = args[++i]; else pos.Add(args[i]);
return args[0] switch { "prep" => Judge.Prep(opt), "score" => Judge.Score(opt, pos), _ => 2 };

// Archival target (INF-07): A4 at 300 dpi per page. A 2-page spread fits two pages side by side.
record Target(string Id, string Kind, int SrcW, int SrcH, double Factor, int DstW, int DstH, bool HasGt, bool HasRef)
{
    public const int PageW = 2480, PageH = 3508;
    // Synthetic strips have no page geometry; scale them like a typical HR page (550 px tall -> 3508).
    public const double SynthFactor = PageH / 550.0;
    public static (double F, int W, int H) Fit(int w, int h)
    {
        int pages = w > 1.1 * h ? 2 : 1;
        double f = Math.Min((double)PageH / h, (double)PageW * pages / w);
        return (f, (int)Math.Round(w * f), (int)Math.Round(h * f));
    }
}

record Line(string Text, float Mean, float Min, int NChars, int[][] Box);
record Ocr(List<Line> Lines, double Ms);

class Run
{
    public required string Method { get; init; }
    public required string Id { get; init; }
    public required string Kind { get; init; }
    public int W { get; init; }
    public int H { get; init; }
    public required string Img { get; init; }
    public required List<Line> Lines { get; init; }
    public double OcrMs { get; init; }
    public double? UpMs { get; init; }
    public bool SizeOk { get; init; } = true;
    public int Chars => Lines.Sum(l => l.NChars);
    public double CharConf => Chars == 0 ? 0 : Lines.Sum(l => (double)l.Mean * l.NChars) / Chars;
    // Confidence is NOT a ranking metric (002); it only flags collapse.
    public bool Catastrophe => Lines.Count == 0 || CharConf < 0.5;
    public int? GtWords { get; set; }
    public int? GtHits { get; set; }
    public double? GtRecall => GtWords is int n && n > 0 ? (double)GtHits! / n : null;
    public int? DiaTotal { get; set; }
    public int? DiaHits { get; set; }
    public int? DiaFalse { get; set; }
    public List<string>? FalseDia { get; set; }
    public List<string>? Missed { get; set; }
    public double? RefF1 { get; set; }
}

static class Judge
{
    static readonly string HrDir = @"C:\dev\tmp\comics\Dylan Dog Episode 1\Dylan Dog - ZS 1 - Doktor Ksabaras (1987)\01 Doktor Ksabaras";
    static readonly string ItDir = @"C:\dev\tmp\comics\Dylan Dog Episode 1\001 - L.Alba.Dei.Morti.Viventi\Dylan.Dog.L.Alba.Dei.Morti.Viventi.L3G";
    static readonly JsonSerializerOptions Json = new() { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    public static int Prep(Dictionary<string, string> opt)
    {
        string outDir = Path.GetFullPath(opt.GetValueOrDefault("out") ?? "inputs");
        string gtSrc = opt.GetValueOrDefault("gt") ?? Path.Combine(AppContext.BaseDirectory, "gt");
        foreach (var d in new[] { "", "ref", "gt" }) Directory.CreateDirectory(Path.Combine(outDir, d));
        var targets = new List<Target>();
        void Add(string id, string kind, Mat img, bool hasGt, bool hasRef, double? factor = null)
        {
            var (f, w, h) = factor is double sf ? (sf, (int)Math.Round(img.Width * sf), (int)Math.Round(img.Height * sf)) : Target.Fit(img.Width, img.Height);
            Cv2.ImWrite(Path.Combine(outDir, id + ".png"), img);
            targets.Add(new Target(id, kind, img.Width, img.Height, Math.Round(f, 4), w, h, hasGt, hasRef));
        }

        foreach (var p in (opt.GetValueOrDefault("hr") ?? "001,002,003,010,012,025,049").Split(','))
        {
            string id = "HR_" + p, gt = Path.Combine(gtSrc, id + ".txt");
            using var m = Cv2.ImDecode(File.ReadAllBytes(Path.Combine(HrDir, p + ".jpg")), ImreadModes.Color);
            if (File.Exists(gt)) File.Copy(gt, Path.Combine(outDir, "gt", id + ".txt"), true);
            Add(id, "HR", m, File.Exists(gt), false);
        }
        // Italian master degraded to Croatian size (0.33x INTER_AREA); reference = OCR of the full-res page.
        foreach (var p in (opt.GetValueOrDefault("it") ?? "10.jpg,15.jpg,25.JPG").Split(','))
        {
            string id = "IT_" + Path.GetFileNameWithoutExtension(p).Replace(' ', '_');
            using var full = Cv2.ImDecode(File.ReadAllBytes(Path.Combine(ItDir, p)), ImreadModes.Color);
            Cv2.ImWrite(Path.Combine(outDir, "ref", id + ".png"), full);
            using var small = new Mat();
            Cv2.Resize(full, small, new Size(), 1 / 3.0, 1 / 3.0, InterpolationFlags.Area);
            Add(id, "IT", small, false, true);
        }
        foreach (var jpg in Synth.Generate(Path.Combine(outDir, "synthsrc")))
        {
            string id = Path.GetFileNameWithoutExtension(jpg);
            File.Copy(Path.ChangeExtension(jpg, ".txt"), Path.Combine(outDir, "gt", id + ".txt"), true);
            using var m = Cv2.ImRead(jpg, ImreadModes.Color);
            Add(id, "SY", m, true, false, Target.SynthFactor);
        }
        File.WriteAllText(Path.Combine(outDir, "targets.json"), JsonSerializer.Serialize(targets, Json));
        foreach (var t in targets) Console.WriteLine($"{t.Id,-10} {t.Kind} {t.SrcW}x{t.SrcH} x{t.Factor:F2} -> {t.DstW}x{t.DstH} gt={t.HasGt} ref={t.HasRef}");
        return 0;
    }

    public static int Score(Dictionary<string, string> opt, List<string> pos)
    {
        string inDir = Path.GetFullPath(opt["inputs"]), outDir = Path.GetFullPath(opt.GetValueOrDefault("out") ?? "score");
        Directory.CreateDirectory(outDir);
        string model = opt.GetValueOrDefault("model") ?? "v6m";
        var targets = JsonSerializer.Deserialize<List<Target>>(File.ReadAllText(Path.Combine(inDir, "targets.json")))!;
        if (opt.TryGetValue("only", out var only)) targets = targets.Where(t => only.Split(',').Any(o => t.Id.StartsWith(o))).ToList();
        var methods = new List<(string Name, string Dir)> { ("raw", inDir) };
        methods.AddRange(pos.Select(p => p.Split('=', 2)).Select(a => (a[0], Path.GetFullPath(a[1]))));

        using var ocr = OpenOcr(model, opt);
        var options = RapidOcrOptions.PythonCompat with { TextScore = 0, RecMaxDegreeOfParallelism = int.Parse(opt.GetValueOrDefault("recpar") ?? "4") };
        Ocr Read(string png)
        {
            string cache = Path.ChangeExtension(png, $".{model}.ocr.json");
            if (File.Exists(cache) && File.GetLastWriteTimeUtc(cache) > File.GetLastWriteTimeUtc(png))
                return JsonSerializer.Deserialize<Ocr>(File.ReadAllText(cache))!;
            using var bmp = SKBitmap.Decode(png);
            var sw = Stopwatch.StartNew();
            var res = ocr.Detect(bmp, options, CancellationToken.None);
            var o = new Ocr(res.TextBlocks.Select(b => new Line(b.Text, b.CharScores is { Length: > 0 } s ? s.Average() : 0f,
                    b.CharScores is { Length: > 0 } s2 ? s2.Min() : 0f, b.CharScores?.Length ?? 0, b.BoxPoints.Select(p => new[] { p.X, p.Y }).ToArray()))
                .OrderBy(l => l.Box.Min(p => p[1]) / 8).ThenBy(l => l.Box.Min(p => p[0])).ToList(), sw.Elapsed.TotalMilliseconds);
            File.WriteAllText(cache, JsonSerializer.Serialize(o, Json));
            return o;
        }

        var runs = new List<Run>();
        foreach (var t in targets)
        {
            string[]? gt = t.HasGt ? File.ReadAllLines(Path.Combine(inDir, "gt", t.Id + ".txt"), Encoding.UTF8).Where(l => l.Trim().Length > 0).ToArray() : null;
            List<string>? refWords = t.HasRef ? Words(Read(Path.Combine(inDir, "ref", t.Id + ".png")).Lines.Select(l => l.Text)) : null;
            foreach (var (name, dir) in methods)
            {
                string png = Path.Combine(dir, t.Id + ".png");
                if (!File.Exists(png)) { Console.WriteLine($"MISSING {name}/{t.Id}"); continue; }
                var o = Read(png);
                var hdr = ReadSize(png);
                double? up = null;
                string timing = Path.Combine(dir, "timing.json");
                if (name != "raw" && File.Exists(timing) && JsonSerializer.Deserialize<Dictionary<string, double>>(File.ReadAllText(timing))!.TryGetValue(t.Id, out var ms)) up = ms;
                var r = new Run
                {
                    Method = name, Id = t.Id, Kind = t.Kind, W = hdr.W, H = hdr.H, Lines = o.Lines, OcrMs = o.Ms, UpMs = up,
                    Img = Path.GetRelativePath(outDir, png).Replace('\\', '/'),
                    SizeOk = name == "raw" || (hdr.W == t.DstW && hdr.H == t.DstH),
                };
                if (gt != null) ScoreGt(r, gt);
                if (refWords != null) r.RefF1 = F1(refWords, Words(r.Lines.Select(l => l.Text)));
                runs.Add(r);
                Console.WriteLine($"{t.Id,-9} {name,-16} {r.W}x{r.H}{(r.SizeOk ? "" : " WRONG-SIZE")} up={up:F0}ms ocr={r.OcrMs:F0}ms lines={r.Lines.Count} conf={r.CharConf:F3}" +
                    (r.GtRecall is double g ? $" recall={g:P1} ({r.GtHits}/{r.GtWords}) dia={r.DiaHits}/{r.DiaTotal} falseDia={r.DiaFalse}" : "") +
                    (r.RefF1 is double f ? $" refF1={f:P1}" : "") + (r.Catastrophe ? " CATASTROPHE" : ""));
            }
        }
        var summary = Summarize(runs, methods.Select(m => m.Name).ToList());
        foreach (var s in summary) Console.WriteLine(s);
        File.WriteAllText(Path.Combine(outDir, "results.json"), JsonSerializer.Serialize(new { model, summary, runs }, Json));
        File.WriteAllText(Path.Combine(outDir, "viewer.html"), Viewer.Html(runs, targets, summary, opt.GetValueOrDefault("title") ?? $"SR judge, model {model}"), Encoding.UTF8);
        Console.WriteLine($"wrote {Path.Combine(outDir, "viewer.html")}");
        return 0;
    }

    static RapidOcr OpenOcr(string model, Dictionary<string, string> opt)
    {
        var m = model switch
        {
            "v5" => RapidOcrModelSet.PPOCRv5Latin,
            "v6s" => RapidOcrModelSet.PPOCRv6Small,
            "v6m" => RapidOcrModelSet.PPOCRv6Medium,
            _ => throw new ArgumentException("model " + model),
        };
        // Preset paths are relative to the CWD; pin them (spike 002). Default models dir = spike 002's download.
        string root = opt.GetValueOrDefault("models") ?? @"C:\dev\tmp\comics\spikes\002-ocr-judge\mdl";
        string Abs(string p) => Path.Combine(root, p);
        m = m with { DetModelPath = Abs(m.DetModelPath), ClsModelPath = Abs(m.ClsModelPath), RecModelPath = Abs(m.RecModelPath), KeysPath = Abs(m.KeysPath) };
        var ocr = new RapidOcr();
        ocr.InitModels(m, 0);
        return ocr;
    }

    static (int W, int H) ReadSize(string png)
    {
        using var codec = SKCodec.Create(png);
        return (codec.Info.Width, codec.Info.Height);
    }

    // Uppercase word multiset; comics letter in caps, so case is noise (same as 002).
    public static List<string> Words(IEnumerable<string> lines) =>
        lines.SelectMany(l => Regex.Split(l.ToUpperInvariant(), @"[^\p{L}\p{N}]+")).Where(w => w.Length > 0).ToList();

    static bool HasDiacritic(string w) => w.Any(c => char.IsLetter(c) && c > 127);
    static bool HasCroatian(string w) => w.IndexOfAny("ČĆŽŠĐ".ToCharArray()) >= 0;

    // Multiset match: returns matched words of `want` and the unmatched rest of `have`.
    static (List<string> Hit, List<string> Miss, List<string> Extra) Match(List<string> want, List<string> have)
    {
        var pool = have.GroupBy(w => w).ToDictionary(g => g.Key, g => g.Count());
        var hit = new List<string>(); var miss = new List<string>();
        foreach (var w in want)
            if (pool.TryGetValue(w, out int c) && c > 0) { hit.Add(w); pool[w] = c - 1; } else miss.Add(w);
        return (hit, miss, pool.SelectMany(kv => Enumerable.Repeat(kv.Key, kv.Value)).ToList());
    }

    static void ScoreGt(Run r, string[] gt)
    {
        var g = Words(gt);
        var (hit, miss, extra) = Match(g, Words(r.Lines.Select(l => l.Text)));
        r.GtWords = g.Count; r.GtHits = hit.Count; r.Missed = miss;
        r.DiaTotal = g.Count(HasCroatian);
        r.DiaHits = hit.Count(HasCroatian);
        // Invented-glyph signal: OCR words carrying a diacritic that no GT word supports (e.g. DAVO -> ĐAVO, MRŽNJA -> MRŹNJA).
        r.FalseDia = extra.Where(HasDiacritic).ToList();
        r.DiaFalse = r.FalseDia.Count;
    }

    static double F1(List<string> reference, List<string> mine)
    {
        double rec = reference.Count == 0 ? 1 : Match(reference, mine).Hit.Count / (double)reference.Count;
        double prec = mine.Count == 0 ? 0 : Match(mine, reference).Hit.Count / (double)mine.Count;
        return rec + prec == 0 ? 0 : 2 * rec * prec / (rec + prec);
    }

    public record Summary(string Method, string HrRecall, string HrDia, int HrRegressions, string SyRecall, string SyDia, int SyFalseDia, string ItF1, double? UpMsHr, double OcrMs, int Catastrophes, int WrongSize)
    {
        public override string ToString() => $"SUMMARY {Method,-16} HR recall {HrRecall} dia {HrDia} regress {HrRegressions} | SY recall {SyRecall} dia {SyDia} falseDia {SyFalseDia} | IT F1 {ItF1} | up {UpMsHr:F0} ms/HR page, ocr {OcrMs:F0} ms | catastrophes {Catastrophes} wrongSize {WrongSize}";
    }

    // Micro-averaged (word-weighted) per set; regressions = HR pages whose recall fell below raw.
    static List<Summary> Summarize(List<Run> runs, List<string> methods)
    {
        var raw = runs.Where(r => r.Method == "raw").ToDictionary(r => r.Id);
        string Pct(IEnumerable<Run> rs) { var l = rs.Where(r => r.GtWords > 0).ToList(); int n = l.Sum(r => r.GtWords!.Value); return n == 0 ? "-" : $"{l.Sum(r => r.GtHits!.Value) / (double)n:P1} ({l.Sum(r => r.GtHits!.Value)}/{n})"; }
        string Dia(IEnumerable<Run> rs) { var l = rs.Where(r => r.DiaTotal != null).ToList(); return l.Count == 0 ? "-" : $"{l.Sum(r => r.DiaHits!.Value)}/{l.Sum(r => r.DiaTotal!.Value)}"; }
        return methods.Select(m =>
        {
            var mr = runs.Where(r => r.Method == m).ToList();
            var hr = mr.Where(r => r.Kind == "HR").ToList();
            var sy = mr.Where(r => r.Kind == "SY").ToList();
            var it = mr.Where(r => r.RefF1 != null).ToList();
            var ups = hr.Where(r => r.UpMs != null).Select(r => r.UpMs!.Value).ToList();
            return new Summary(m, Pct(hr), Dia(hr), hr.Count(r => r.GtRecall < raw[r.Id].GtRecall), Pct(sy), Dia(sy), sy.Sum(r => r.DiaFalse ?? 0),
                it.Count == 0 ? "-" : $"{it.Average(r => r.RefF1!.Value):P1}", ups.Count == 0 ? null : ups.Average(), mr.Count == 0 ? 0 : mr.Average(r => r.OcrMs),
                mr.Count(r => r.Catastrophe), mr.Count(r => !r.SizeOk));
        }).ToList();
    }
}
