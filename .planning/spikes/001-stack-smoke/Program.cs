// Spike 001 stack-smoke: OpenCvSharp5 loads real scans, ORT runs a tiny ONNX model on DirectML then CPU.
// Usage: StackSmoke <model.onnx> <outDir> <image>...
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

var model = args[0];
var outDir = args[1];
var images = args[2..];
Directory.CreateDirectory(outDir);

Console.WriteLine($"OpenCV native      : {Cv2.GetVersionString()}");
Console.WriteLine($"OpenCvSharp asm    : {typeof(Cv2).Assembly.GetName().Version}  ({Path.GetFileName(typeof(Cv2).Assembly.Location)})");
Console.WriteLine($"ORT native         : {OrtEnv.Instance().GetVersionString()}");
Console.WriteLine($"ORT managed asm    : {typeof(InferenceSession).Assembly.GetName().Version}");
Console.WriteLine($"ORT providers      : {string.Join(", ", OrtEnv.Instance().GetAvailableProviders())}");
Console.WriteLine($"Runtime            : {RuntimeInformation.FrameworkDescription} {RuntimeInformation.ProcessArchitecture}");

// Edge: ImRead with a non-ASCII path (Croatian file names) vs ImDecode from bytes.
{
    var uni = Path.Combine(outDir, "ČćŽšĐ test.jpg");
    File.Copy(images[0], uni, overwrite: true);
    using var a = Cv2.ImRead(uni);
    using var b = Cv2.ImDecode(File.ReadAllBytes(uni), ImreadModes.Color);
    Console.WriteLine($"Unicode path       : ImRead empty={a.Empty()}  ImDecode empty={b.Empty()} ({b.Width}x{b.Height})");
}

// Which DXGI adapter ordinals exist for DML.
for (int d = 0; d < 4; d++)
{
    var (s, _, err) = Create(model, d, null);
    Console.WriteLine($"DML device {d}       : {(s is null ? "no adapter" : "ok")}");
    s?.Dispose();
}

// Fallback edge: DML on a nonexistent adapter must fail cleanly so the caller can drop to CPU.
{
    var (s, ep, err) = Create(model, dmlDevice: 99, null);
    Console.WriteLine($"DML device 99      : {(s is null ? "FAILED -> CPU fallback" : "created?!")} ep={ep} err={err}");
    s?.Dispose();
}

var results = new Dictionary<string, Dictionary<string, float[]>>();
foreach (var mode in new[] { "DML", "CPU" })
{
    var prof = Path.Combine(outDir, $"profile_{mode}");
    string profFile;
    var sw = Stopwatch.StartNew();
    var dev = mode == "DML" ? DmlDevice() : (int?)null;
    var (session, ep, err) = Create(model, dev, null); // timing pass: no profiling (it syncs and skews timings)
    var createMs = sw.Elapsed.TotalMilliseconds;
    if (session is null) { Console.WriteLine($"[{mode}] session failed: {err}"); continue; }
    Console.WriteLine($"\n[{mode}] session ep={ep} create={createMs:F0} ms");
    results[mode] = new();
    foreach (var img in images)
    {
        sw.Restart();
        using var mat = Cv2.ImDecode(File.ReadAllBytes(img), ImreadModes.Color);
        var loadMs = sw.Elapsed.TotalMilliseconds;
        var input = ToTensor(mat);
        var inputs = new[] { NamedOnnxValue.CreateFromTensor("input", input) };
        var times = new List<double>();
        float[] outData = [];
        int oh = 0, ow = 0;
        for (int i = 0; i < 6; i++) // run 0 = warm-up (shape-specific compile on DML)
        {
            sw.Restart();
            using var r = session.Run(inputs);
            var t = (DenseTensor<float>)r.First().AsTensor<float>();
            times.Add(sw.Elapsed.TotalMilliseconds);
            if (i == 0) { outData = t.Buffer.ToArray(); oh = t.Dimensions[2]; ow = t.Dimensions[3]; }
        }
        results[mode][img] = outData;
        var steady = times.Skip(1).Order().ToList();
        Console.WriteLine($"  {Path.GetFileName(Path.GetDirectoryName(img))}/{Path.GetFileName(img)} {mat.Width}x{mat.Height} -> {ow}x{oh}  load={loadMs:F1} ms  first={times[0]:F0} ms  median={steady[steady.Count / 2]:F1} ms  min={steady[0]:F1} ms");
        if (mode == "DML") SavePng(outData, oh, ow, Path.Combine(outDir, $"{Path.GetFileNameWithoutExtension(img)}_dml.png"));
    }
    session.Dispose();
    // attribution pass: one profiled run on the first image to see which EP ran each node
    using (var ps = Create(model, dev, prof).s!)
    {
        using var m0 = Cv2.ImDecode(File.ReadAllBytes(images[0]), ImreadModes.Color);
        using var _ = ps.Run(new[] { NamedOnnxValue.CreateFromTensor("input", ToTensor(m0)) });
        profFile = ps.EndProfiling();
    }
    Console.WriteLine($"  providers used per node (from ORT profile): {NodeProviders(profFile)}");
}

if (results.ContainsKey("DML") && results.ContainsKey("CPU"))
    foreach (var img in images)
    {
        var a = results["DML"][img]; var b = results["CPU"][img];
        float max = 0; for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        Console.WriteLine($"DML vs CPU max|diff| {Path.GetFileName(img)}: {max:E2}");
    }

static int DmlDevice() => int.TryParse(Environment.GetEnvironmentVariable("DML_DEVICE"), out var d) ? d : 0;

static (InferenceSession? s, string ep, string? err) Create(string model, int? dmlDevice, string? profPrefix)
{
    var o = new SessionOptions();
    if (profPrefix != null) { o.ProfileOutputPathPrefix = profPrefix; o.EnableProfiling = true; } // order matters: EnableProfiling captures the prefix when set
    try
    {
        if (dmlDevice is int d)
        {
            o.EnableMemoryPattern = false; // DML EP requirement
            o.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
            o.AppendExecutionProvider_DML(d);
        }
        return (new InferenceSession(model, o), dmlDevice is null ? "CPU" : $"DML:{dmlDevice}", null);
    }
    catch (Exception e) { return (null, "none", e.GetType().Name + ": " + e.Message.Split('\n')[0]); }
}

static DenseTensor<float> ToTensor(Mat bgr)
{
    int h = bgr.Height, w = bgr.Width;
    var t = new DenseTensor<float>([1, 3, h, w]);
    var ch = Cv2.Split(bgr); // B,G,R
    var buf = t.Buffer.Span;
    var tmp = new float[h * w];
    for (int c = 0; c < 3; c++)
    {
        using var f = new Mat();
        ch[2 - c].ConvertTo(f, MatType.CV_32F, 1 / 255.0); // RGB order
        Marshal.Copy(f.Data, tmp, 0, tmp.Length);
        tmp.CopyTo(buf.Slice(c * h * w, h * w));
        ch[2 - c].Dispose();
    }
    return t;
}

static void SavePng(float[] data, int h, int w, string path)
{
    var chans = new Mat[3];
    for (int c = 0; c < 3; c++)
    {
        using var f = Mat.FromPixelData(h, w, MatType.CV_32F, data.AsSpan(c * h * w, h * w).ToArray());
        chans[2 - c] = new Mat();
        f.ConvertTo(chans[2 - c], MatType.CV_8U, 255);
    }
    using var m = new Mat();
    Cv2.Merge(chans, m);
    Cv2.ImWrite(path, m);
    foreach (var c in chans) c.Dispose();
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
