// Spike 003c sr-realesrgan: Real-ESRGAN (xinntao/Real-ESRGAN, BSD-3-Clause) RRDBNet x4 weights exported to fixed-shape ONNX
// (export_esrgan.py), run tiled on ORT DirectML, then resized in OpenCV to the exact archival target from targets.json (SrJudge prep).
// Method: <model>+<interp>[@alpha]. model = esr6b (RealESRGAN_x4plus_anime_6B) | esr23 (RealESRGAN_x4plus); interp = lanczos|linear|cubic.
// @alpha blends alpha*SR + (1-alpha)*Lanczos4(source) at the target (reduced strength).
// Output range guard: if more than --guard (default 0.001) of the raw net outputs fall outside [-0.5,1.5], the page falls back to
// plain Lanczos4 (logged in guard.json). Real-ESRGAN itself only clamps.
// Usage: SrEsrgan --inputs <dir> --out <dir> --models <dir> [--tile 256] [--margin 16] [--runs 3] [--cpu] esr6b+lanczos esr6b+lanczos@0.5 ...
//        SrEsrgan --models <dir> --check <img>   seam test (margins 10..48 vs 64), DML-vs-CPU parity, per-node EP attribution
// Writes <out>/<method>/<Id>.png + timing.json (median ms of SR+resize+blend, decode/encode excluded) + guard.json.
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var opt = new Dictionary<string, string> { ["runs"] = "3", ["tile"] = "256", ["margin"] = "16", ["guard"] = "0.001" };
var methods = new List<string>();
for (int i = 0; i < args.Length; i++)
    if (args[i] == "--cpu") opt["cpu"] = "1";
    else if (args[i].StartsWith("--")) opt[args[i][2..]] = args[++i]; else methods.Add(args[i]);
string mdlDir = Path.GetFullPath(opt["models"]);
int tile = int.Parse(opt["tile"]), margin = int.Parse(opt["margin"]), runs = int.Parse(opt["runs"]);
double guard = double.Parse(opt["guard"]);
bool cpu = opt.ContainsKey("cpu");
const int Scale = 4;
Console.WriteLine($"OpenCV {Cv2.GetVersionString()}  ORT providers: {string.Join(", ", OrtEnv.Instance().GetAvailableProviders())}  tile={tile} margin={margin} ep={(cpu ? "CPU" : "DML")}");

var sessions = new Dictionary<string, InferenceSession>();
InferenceSession Session(string model)
{
    if (sessions.TryGetValue(model, out var s)) return s;
    var sw = Stopwatch.StartNew();
    s = Create(Path.Combine(mdlDir, $"{model}_t{tile}.onnx"), !cpu, null);
    Console.WriteLine($"session {model} t{tile} created in {sw.ElapsedMilliseconds} ms");
    return sessions[model] = s;
}

if (opt.TryGetValue("check", out var checkImg))
{
    using var img = Cv2.ImRead(checkImg, ImreadModes.Color);
    foreach (var model in (methods.Count > 0 ? methods : ["esr6b", "esr23"]))
    {
        var path = Path.Combine(mdlDir, $"{model}_t{tile}.onnx");
        var prof = Path.Combine(Path.GetTempPath(), $"sresrgan_prof_{model}");
        using (var ps = Create(path, true, prof))
        {
            using var t = new Mat(img, new Rect(0, 0, Math.Min(tile, img.Width), Math.Min(tile, img.Height)));
            using var _ = SrPass(ps, t, Scale, tile, margin);
            var f = ps.EndProfiling();
            Console.WriteLine($"{model} nodes by EP: {NodeProviders(f)}");
            File.Delete(f);
        }
        using var a = SrPassR(Session(model), img, Scale, tile, margin, out var ra);
        using var b = SrPass(Session(model), img, Scale, tile, 64);
        // reference: the whole image in one pass (dynamic-shape twin on CPU); Real-ESRGAN's own default is tile=0 (no tiling)
        using var whole = Create(path.Replace(".onnx", "_dyn.onnx"), false, null);
        using var full = SrPass(whole, img, Scale, Math.Max(img.Width, img.Height) + 2 * 64, 64); // one tile covering the image, reflect-padded 64
        foreach (int m in new[] { 10, 16, 24, 32, 48, 64, 96 })
        {
            if (2 * m >= tile) continue;
            using var mm = SrPass(Session(model), img, Scale, tile, m);
            Console.WriteLine($"{model} margin {m,2} vs whole image: max|diff| {MaxAbs(mm, full):E2}, pixels >1/255 {FracAbove(mm, full, 1 / 255.0):P3}, >8/255 {FracAbove(mm, full, 8 / 255.0):P3}");
        }
        using var cs = Create(path, false, null);
        using var c = SrPass(cs, img, Scale, tile, margin);
        Console.WriteLine($"{model} {img.Width}x{img.Height}: raw range [{ra.Min:F3},{ra.Max:F3}] out-of-range {ra.OutFrac:P3}; seam max|diff| margin {margin} vs 64 = {MaxAbs(a, b):E2}; DML vs CPU = {MaxAbs(a, c):E2}");
    }
    return 0;
}

string inDir = Path.GetFullPath(opt["inputs"]), outDir = Path.GetFullPath(opt["out"]);
using var targets = JsonDocument.Parse(File.ReadAllText(Path.Combine(inDir, "targets.json")));
foreach (var method in methods)
{
    var at = method.Split('@');
    double alpha = at.Length > 1 ? double.Parse(at[1]) : 1;
    var parts = at[0].Split('+');
    var interp = parts[1] switch { "linear" => InterpolationFlags.Linear, "cubic" => InterpolationFlags.Cubic, "lanczos" => InterpolationFlags.Lanczos4, _ => throw new ArgumentException(method) };
    var session = Session(parts[0]);
    string mDir = Path.Combine(outDir, method);
    Directory.CreateDirectory(mDir);
    var timing = new Dictionary<string, double>();
    var guards = new Dictionary<string, object>();
    foreach (var t in targets.RootElement.EnumerateArray())
    {
        string id = t.GetProperty("Id").GetString()!;
        var dst = new Size(t.GetProperty("DstW").GetInt32(), t.GetProperty("DstH").GetInt32());
        using var src = Cv2.ImRead(Path.Combine(inDir, id + ".png"), ImreadModes.Color);
        var times = new List<double>();
        Mat? result = null;
        (double Min, double Max, double OutFrac) range = default;
        bool fellBack = false;
        for (int r = 0; r <= runs; r++) // run 0 = warm-up
        {
            result?.Dispose();
            var sw = Stopwatch.StartNew();
            using var sr = SrPassR(session, src, Scale, tile, margin, out range);
            fellBack = range.OutFrac > guard;
            result = new Mat();
            using var fs = new Mat();
            if (!fellBack) Cv2.Resize(sr, fs, dst, 0, 0, sr.Width > dst.Width ? InterpolationFlags.Area : interp);
            if (fellBack || alpha < 1)
            {
                using var lz = new Mat();
                using (var s8 = new Mat()) { src.ConvertTo(s8, MatType.CV_32FC3, 1 / 255.0); Cv2.Resize(s8, lz, dst, 0, 0, InterpolationFlags.Lanczos4); }
                if (fellBack) lz.CopyTo(fs); else Cv2.AddWeighted(fs, alpha, lz, 1 - alpha, 0, fs);
            }
            fs.ConvertTo(result, MatType.CV_8UC3, 255);
            if (r > 0) times.Add(sw.Elapsed.TotalMilliseconds);
        }
        if (result!.Size() != dst) throw new InvalidOperationException($"{method}/{id}: {result.Size()} != {dst}");
        times.Sort();
        timing[id] = Math.Round(times[times.Count / 2], 1);
        guards[id] = new { min = Math.Round(range.Min, 3), max = Math.Round(range.Max, 3), outFrac = range.OutFrac, fellBack };
        Cv2.ImWrite(Path.Combine(mDir, id + ".png"), result, [new ImageEncodingParam(ImwriteFlags.PngCompression, 1)]);
        Console.WriteLine($"{method,-20} {id,-9} {src.Width}x{src.Height} -> {dst.Width}x{dst.Height}  {timing[id],7:F1} ms  raw [{range.Min:F3},{range.Max:F3}] oor {range.OutFrac:P3}{(fellBack ? "  GUARD->lanczos" : "")}");
        result.Dispose();
    }
    var jo = new JsonSerializerOptions { WriteIndented = true };
    File.WriteAllText(Path.Combine(mDir, "timing.json"), JsonSerializer.Serialize(timing, jo));
    File.WriteAllText(Path.Combine(mDir, "guard.json"), JsonSerializer.Serialize(guards, jo));
}
foreach (var s in sessions.Values) s.Dispose();
return 0;

// One SR pass over the whole image with fixed tile x tile inputs: reflect-pad by margin, step tile-2*margin,
// keep only each tile's interior (margin must cover the net's receptive field, checked by --check).
// Input 8UC3 or 32FC3 (0..1) BGR; output 32FC3 BGR clamped to 0..1 at scale x.
static Mat SrPass(InferenceSession s, Mat src, int scale, int tile, int margin) => SrPassR(s, src, scale, tile, margin, out _);
static Mat SrPassR(InferenceSession s, Mat src, int scale, int tile, int margin, out (double Min, double Max, double OutFrac) range)
{
    using var f = new Mat();
    if (src.Type() == MatType.CV_8UC3) src.ConvertTo(f, MatType.CV_32FC3, 1 / 255.0); else src.CopyTo(f);
    int w = f.Width, h = f.Height;
    int padR = Math.Max(margin, tile - w - margin), padB = Math.Max(margin, tile - h - margin);
    using var pad = new Mat();
    Cv2.CopyMakeBorder(f, pad, margin, padB, margin, padR, BorderTypes.Reflect101);
    var output = new Mat(h * scale, w * scale, MatType.CV_32FC3);
    int step = tile - 2 * margin, ts = tile * scale, plane = tile * tile;
    var input = new DenseTensor<float>([1, 3, tile, tile]);
    var px = new float[plane * 3];
    foreach (int oy in Origins(pad.Height, tile, step))
        foreach (int ox in Origins(pad.Width, tile, step))
        {
            using (var crop = new Mat(pad, new Rect(ox, oy, tile, tile)).Clone())
                Marshal.Copy(crop.Data, px, 0, px.Length); // HWC BGR
            var buf = input.Buffer.Span;
            for (int i = 0; i < plane; i++) { buf[i] = px[i * 3 + 2]; buf[plane + i] = px[i * 3 + 1]; buf[2 * plane + i] = px[i * 3]; }
            using var res = s.Run([NamedOnnxValue.CreateFromTensor(s.InputNames[0], input)]);
            var o = res[0].AsEnumerable<float>().ToArray(); // CHW RGB
            var tileOut = new float[ts * ts * 3];
            int op = ts * ts;
            for (int i = 0; i < op; i++) { tileOut[i * 3] = o[2 * op + i]; tileOut[i * 3 + 1] = o[op + i]; tileOut[i * 3 + 2] = o[i]; }
            using var tm = Mat.FromPixelData(ts, ts, MatType.CV_32FC3, tileOut);
            // interior of this tile in padded coords, intersected with the image area [margin, margin+w)
            int x0 = Math.Max(ox + margin, margin), x1 = Math.Min(ox + tile - margin, margin + w);
            int y0 = Math.Max(oy + margin, margin), y1 = Math.Min(oy + tile - margin, margin + h);
            if (x1 <= x0 || y1 <= y0) continue;
            var srcRect = new Rect((x0 - ox) * scale, (y0 - oy) * scale, (x1 - x0) * scale, (y1 - y0) * scale);
            var dstRect = new Rect((x0 - margin) * scale, (y0 - margin) * scale, srcRect.Width, srcRect.Height);
            using var from = new Mat(tm, srcRect);
            using var to = new Mat(output, dstRect);
            from.CopyTo(to);
        }
    using (var flat = output.Reshape(1))
    {
        Cv2.MinMaxLoc(flat, out double mn, out double mx);
        using var lo = new Mat(); using var hi = new Mat();
        Cv2.Compare(flat, -0.5, lo, CmpTypes.LT); Cv2.Compare(flat, 1.5, hi, CmpTypes.GT); // GAN overshoot near edges reaches ~[-0.5,1.4]; SPAN blow-ups reached -13..+24
        range = (mn, mx, (Cv2.CountNonZero(lo) + Cv2.CountNonZero(hi)) / (double)flat.Total());
    }
    Cv2.Min(output, 1.0, output);
    Cv2.Max(output, 0.0, output);
    return output;
}

static IEnumerable<int> Origins(int len, int tile, int step)
{
    for (int o = 0; ; o += step)
    {
        if (o + tile >= len) { yield return len - tile; yield break; }
        yield return o;
    }
}

static InferenceSession Create(string model, bool dml, string? profPrefix)
{
    var o = new SessionOptions();
    if (profPrefix != null) { o.ProfileOutputPathPrefix = profPrefix; o.EnableProfiling = true; } // prefix first: EnableProfiling captures it (spike 001)
    if (dml)
    {
        o.EnableMemoryPattern = false; // DML EP requirement
        o.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
        o.AppendExecutionProvider_DML(int.TryParse(Environment.GetEnvironmentVariable("DML_DEVICE"), out var d) ? d : 0);
    }
    return new InferenceSession(model, o);
}

static double FracAbove(Mat a, Mat b, double thr)
{
    using var d = new Mat(); Cv2.Absdiff(a, b, d);
    using var r = d.Reshape(1); using var m = new Mat(); Cv2.Compare(r, thr, m, CmpTypes.GT);
    return Cv2.CountNonZero(m) / (double)r.Total();
}

static double MaxAbs(Mat a, Mat b)
{
    using var d = new Mat();
    Cv2.Absdiff(a, b, d);
    using var r = d.Reshape(1);
    Cv2.MinMaxLoc(r, out double _, out double max);
    return max;
}

static string NodeProviders(string profileFile)
{
    using var doc = JsonDocument.Parse(File.ReadAllText(profileFile));
    var counts = new Dictionary<string, int>();
    foreach (var e in doc.RootElement.EnumerateArray())
        if (e.TryGetProperty("cat", out var cat) && cat.GetString() == "Node"
            && e.TryGetProperty("args", out var a) && a.TryGetProperty("provider", out var p))
        {
            var k = $"{p.GetString()}[{a.GetProperty("op_name").GetString()}]";
            counts[k] = counts.GetValueOrDefault(k) + 1;
        }
    return string.Join(", ", counts.Select(kv => $"{kv.Key} x{kv.Value}"));
}
