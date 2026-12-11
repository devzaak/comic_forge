// Spike 003b sr-span: SPAN (hongyuanyu/SPAN, Apache-2.0) exported to fixed-shape ONNX (export_span.py), run tiled on
// ORT DirectML, then resized in OpenCV to the exact archival target from targets.json (written by `SrJudge prep`).
// A method is '+'-joined: [nlm<h>] (fastNlMeansDenoisingColored at source size, as 003a) then span<s>[x<n>] (n SR passes with the x<s> model) then lanczos|linear|cubic to the target.
// Usage: SrSpan --inputs <dir> --out <dir> --models <dir> [--tile 256] [--margin 16] [--runs 3] [--cpu] span4+lanczos span2+lanczos ...
//        SrSpan --models <dir> --check <img>   tiling seam test (margin 16 vs 32), DML-vs-CPU parity, per-node EP attribution
// Writes <out>/<method>/<Id>.png + timing.json (median ms of SR+resize, decode/encode excluded).
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var opt = new Dictionary<string, string> { ["runs"] = "3", ["tile"] = "256", ["margin"] = "16" };
var methods = new List<string>();
for (int i = 0; i < args.Length; i++)
    if (args[i] == "--cpu") opt["cpu"] = "1";
    else if (args[i].StartsWith("--")) opt[args[i][2..]] = args[++i]; else methods.Add(args[i]);
string mdlDir = Path.GetFullPath(opt["models"]);
int tile = int.Parse(opt["tile"]), margin = int.Parse(opt["margin"]), runs = int.Parse(opt["runs"]);
bool cpu = opt.ContainsKey("cpu");
Console.WriteLine($"OpenCV {Cv2.GetVersionString()}  ORT providers: {string.Join(", ", OrtEnv.Instance().GetAvailableProviders())}  tile={tile} margin={margin} ep={(cpu ? "CPU" : "DML")}");

var sessions = new Dictionary<int, InferenceSession>();
InferenceSession Session(int scale)
{
    if (sessions.TryGetValue(scale, out var s)) return s;
    var sw = Stopwatch.StartNew();
    s = Create(Path.Combine(mdlDir, $"spanx{scale}_ch48_t{tile}.onnx"), !cpu, null);
    Console.WriteLine($"session x{scale} t{tile} created in {sw.ElapsedMilliseconds} ms");
    return sessions[scale] = s;
}

if (opt.TryGetValue("check", out var checkImg))
{
    using var img = Cv2.ImRead(checkImg, ImreadModes.Color);
    foreach (int scale in new[] { 2, 4 })
    {
        var model = Path.Combine(mdlDir, $"spanx{scale}_ch48_t{tile}.onnx");
        // EP attribution: one profiled tile on DML; any CPU node means a silent fallback (spike 001)
        var prof = Path.Combine(Path.GetTempPath(), $"srspan_prof_x{scale}");
        using (var ps = Create(model, true, prof))
        {
            using var t = new Mat(img, new Rect(0, 0, Math.Min(tile, img.Width), Math.Min(tile, img.Height)));
            using var _ = SrPass(ps, t, scale, tile, margin);
            var f = ps.EndProfiling();
            Console.WriteLine($"x{scale} nodes by EP: {NodeProviders(f)}");
            File.Delete(f);
        }
        using var a = SrPass(Session(scale), img, scale, tile, margin);
        using var b = SrPass(Session(scale), img, scale, tile, 32);
        using var cs = Create(model, false, null);
        using var c = SrPass(cs, img, scale, tile, margin);
        Console.WriteLine($"x{scale} {img.Width}x{img.Height}: seam max|diff| margin {margin} vs 32 = {MaxAbs(a, b):E2}; DML vs CPU = {MaxAbs(a, c):E2}");
    }
    return 0;
}

string inDir = Path.GetFullPath(opt["inputs"]), outDir = Path.GetFullPath(opt["out"]);
using var targets = JsonDocument.Parse(File.ReadAllText(Path.Combine(inDir, "targets.json")));
foreach (var method in methods)
{
    var parts = method.Split('+');
    float nlm = parts[0].StartsWith("nlm") ? float.Parse(parts[0][3..]) : 0; // optional source-size denoise before SR
    if (nlm > 0) parts = parts[1..];
    var sr = parts[0][4..].Split('x'); // "span4" or "span2x2"
    int scale = int.Parse(sr[0]), passes = sr.Length > 1 ? int.Parse(sr[1]) : 1;
    var interp = parts[1] switch { "linear" => InterpolationFlags.Linear, "cubic" => InterpolationFlags.Cubic, "lanczos" => InterpolationFlags.Lanczos4, _ => throw new ArgumentException(method) };
    var session = Session(scale);
    string mDir = Path.Combine(outDir, method);
    Directory.CreateDirectory(mDir);
    var timing = new Dictionary<string, double>();
    foreach (var t in targets.RootElement.EnumerateArray())
    {
        string id = t.GetProperty("Id").GetString()!;
        var dst = new Size(t.GetProperty("DstW").GetInt32(), t.GetProperty("DstH").GetInt32());
        using var src = Cv2.ImRead(Path.Combine(inDir, id + ".png"), ImreadModes.Color);
        var times = new List<double>();
        Mat? result = null;
        for (int r = 0; r <= runs; r++) // run 0 = warm-up
        {
            result?.Dispose();
            var sw = Stopwatch.StartNew();
            Mat cur = src.Clone();
            if (nlm > 0) { var dn = new Mat(); Cv2.FastNlMeansDenoisingColored(cur, dn, nlm, nlm, 7, 21); cur.Dispose(); cur = dn; }
            for (int p = 0; p < passes; p++) { var next = SrPass(session, cur, scale, tile, margin); cur.Dispose(); cur = next; }
            result = new Mat();
            using (var rs = new Mat()) { Cv2.Resize(cur, rs, dst, 0, 0, cur.Width > dst.Width ? InterpolationFlags.Area : interp); rs.ConvertTo(result, MatType.CV_8UC3, 255); }
            cur.Dispose();
            if (r > 0) times.Add(sw.Elapsed.TotalMilliseconds);
        }
        if (result!.Size() != dst) throw new InvalidOperationException($"{method}/{id}: {result.Size()} != {dst}");
        times.Sort();
        timing[id] = Math.Round(times[times.Count / 2], 1);
        Cv2.ImWrite(Path.Combine(mDir, id + ".png"), result, [new ImageEncodingParam(ImwriteFlags.PngCompression, 1)]);
        Console.WriteLine($"{method,-18} {id,-9} {src.Width}x{src.Height} -> {dst.Width}x{dst.Height}  {timing[id],7:F1} ms");
        result.Dispose();
    }
    File.WriteAllText(Path.Combine(mDir, "timing.json"), JsonSerializer.Serialize(timing, new JsonSerializerOptions { WriteIndented = true }));
}
foreach (var s in sessions.Values) s.Dispose();
return 0;

// One SR pass over the whole image with fixed tile x tile inputs: reflect-pad by margin, step tile-2*margin,
// keep only each tile's interior (margin must cover the net's receptive field, checked by --check).
// Input 8UC3 or 32FC3 (0..1) BGR; output 32FC3 BGR clamped to 0..1 at scale x.
static Mat SrPass(InferenceSession s, Mat src, int scale, int tile, int margin)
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
