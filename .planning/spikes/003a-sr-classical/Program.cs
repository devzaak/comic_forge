// Spike 003a sr-classical: classical upscale of the shared judge inputs to the archival target (per-page factor
// from targets.json, written by `SrJudge prep`). Each method is a '+'-joined op chain:
//   nlm<h>             fastNlMeansDenoisingColored on the current (source-size) image, h = strength
//   area|linear|cubic|lanczos resize to the page's exact target size (DstW x DstH)
//   usm<a>[@<s>]       unsharp mask, amount a, sigma s source px (default 0.6) scaled to output px by the factor
// Usage: SrClassical --inputs <dir> --out <dir> [--runs 3] lanczos lanczos+usm0.5 nlm4+lanczos+usm0.5 ...
// Writes <out>/<method>/<Id>.png + timing.json (median ms of the op chain, decode/encode excluded).
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using OpenCvSharp;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var opt = new Dictionary<string, string> { ["runs"] = "3" };
var methods = new List<string>();
for (int i = 0; i < args.Length; i++)
    if (args[i].StartsWith("--")) opt[args[i][2..]] = args[++i]; else methods.Add(args[i]);
string inDir = Path.GetFullPath(opt["inputs"]), outDir = Path.GetFullPath(opt["out"]);
int runs = int.Parse(opt["runs"]);
using var targets = JsonDocument.Parse(File.ReadAllText(Path.Combine(inDir, "targets.json")));
Console.WriteLine($"OpenCV {Cv2.GetVersionString()} threads={Cv2.GetNumThreads()}");

foreach (var method in methods)
{
    string mDir = Path.Combine(outDir, method);
    Directory.CreateDirectory(mDir);
    var timing = new Dictionary<string, double>();
    foreach (var t in targets.RootElement.EnumerateArray())
    {
        string id = t.GetProperty("Id").GetString()!;
        var dst = new Size(t.GetProperty("DstW").GetInt32(), t.GetProperty("DstH").GetInt32());
        double factor = t.GetProperty("Factor").GetDouble();
        using var src = Cv2.ImRead(Path.Combine(inDir, id + ".png"), ImreadModes.Color);
        var times = new List<double>();
        Mat? result = null;
        for (int r = 0; r <= runs; r++) // run 0 = warm-up
        {
            result?.Dispose();
            var sw = Stopwatch.StartNew();
            result = Apply(src, method, dst, factor);
            if (r > 0) times.Add(sw.Elapsed.TotalMilliseconds);
        }
        if (result!.Size() != dst) throw new InvalidOperationException($"{method}/{id}: {result.Size()} != {dst}");
        times.Sort();
        timing[id] = Math.Round(times[times.Count / 2], 1);
        Cv2.ImWrite(Path.Combine(mDir, id + ".png"), result, [new ImageEncodingParam(ImwriteFlags.PngCompression, 1)]);
        Console.WriteLine($"{method,-24} {id,-9} {src.Width}x{src.Height} -> {dst.Width}x{dst.Height}  {timing[id],7:F1} ms");
        result.Dispose();
    }
    File.WriteAllText(Path.Combine(mDir, "timing.json"), JsonSerializer.Serialize(timing, new JsonSerializerOptions { WriteIndented = true }));
}
return 0;

static Mat Apply(Mat src, string method, Size dst, double factor)
{
    var cur = src.Clone();
    foreach (var op in method.Split('+'))
    {
        var next = new Mat();
        if (op.StartsWith("nlm"))
        {
            float h = float.Parse(op[3..]);
            Cv2.FastNlMeansDenoisingColored(cur, next, h, h, 7, 21);
        }
        else if (op is "area" or "linear" or "cubic" or "lanczos")
            Cv2.Resize(cur, next, dst, 0, 0, op switch { "area" => InterpolationFlags.Area, "linear" => InterpolationFlags.Linear, "cubic" => InterpolationFlags.Cubic, _ => InterpolationFlags.Lanczos4 });
        else if (op.StartsWith("usm"))
        {
            var parts = op[3..].Split('@');
            double amount = double.Parse(parts[0]), sigma = (parts.Length > 1 ? double.Parse(parts[1]) : 0.6) * (cur.Width > src.Width ? factor : 1);
            using var blur = new Mat();
            Cv2.GaussianBlur(cur, blur, new Size(0, 0), sigma);
            Cv2.AddWeighted(cur, 1 + amount, blur, -amount, 0, next);
        }
        else throw new ArgumentException("op " + op);
        cur.Dispose();
        cur = next;
    }
    return cur;
}
