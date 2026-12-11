// Spike 004b dewarp-uvdoc: UVDoc (MIT) predicts a 45x31 sampling grid on a 712x488 resize of the page; ORT runs only the
// conv net (DirectML), the grid upsample (exact bilinear, align_corners=True like UVDoc's F.interpolate) and ONE
// cv::remap(LANCZOS4) from the raw pixels to the archival target happen in OpenCV. No grid_sample in the graph (spike 001).
//
// Geometry is scored on the same 004a border traces: raw-traced borders are mapped through each method's forward map
// (UVDoc: Newton inverse of the grid; 004a: p + d(p)). UVDoc never sees the borders, so its numbers are held-out by
// construction; 004a dewarp is its leave-one-line-out number. Synthetic curled sets warp the flat HR pages with a known
// cylinder model (gutter curl + page bow + rotation + 6% shrink into a dark background); their GT borders are the flat
// traces pushed through the known warp, so lines the 004a tracer rejects on the curled page are still scored.
//
//   Uvdoc selftest                                   curl inverse, grid upsample and grid inverse round-trips
//   Uvdoc ep      --model <onnx> --img <png> --out <dir>      EP attribution (ORT profile), DML vs CPU parity + timing
//   Uvdoc geom    --model <onnx> --src <dir of jpg> --out <dir>  every page x {flat, curl, bow, strong}: geom.json, geom.html
//   Uvdoc curlset --inputs <SrJudge inputs> --out <dir> --curl <name>   curled HR/IT copy of an SrJudge input set
//   Uvdoc cand    --model <onnx> --inputs <SrJudge inputs> --out <dir> [--runs 3]   <out>/uvdoc/<Id>.png at DstW x DstH + timing.json
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Console.OutputEncoding = Encoding.UTF8;
var opt = new Dictionary<string, string> { ["runs"] = "3" };
for (int i = 1; i < args.Length; i++) if (args[i].StartsWith("--")) opt[args[i][2..]] = args[++i];
return args[0] switch { "selftest" => U.SelfTest(), "ep" => U.Ep(opt), "geom" => U.Geom(opt), "curlset" => U.CurlSet(opt), "cand" => U.Cand(opt), _ => 2 };

sealed class Net : IDisposable
{
    public const int InW = 488, InH = 712;
    readonly InferenceSession s;
    public readonly string Ep;
    public Net(string model, bool dml, string? profPrefix = null)
    {
        var o = new SessionOptions();
        if (profPrefix != null) { o.ProfileOutputPathPrefix = profPrefix; o.EnableProfiling = true; } // prefix first (001)
        if (dml)
        {
            o.EnableMemoryPattern = false; o.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
            try { o.AppendExecutionProvider_DML(0); Ep = "DML"; }
            catch (Exception e) { Console.WriteLine($"DML unavailable ({e.GetType().Name}) -> CPU"); Ep = "CPU"; }
        }
        else Ep = "CPU";
        s = new InferenceSession(model, o);
    }
    public string EndProfiling() => s.EndProfiling();

    // UVDoc demo preprocessing: cv2.resize(INTER_LINEAR) to 488x712, RGB, /255, NCHW.
    public float[] Grid(Mat bgr)
    {
        using var small = new Mat();
        Cv2.Resize(bgr, small, new Size(InW, InH), 0, 0, InterpolationFlags.Linear);
        var t = new DenseTensor<float>([1, 3, InH, InW]);
        var ch = Cv2.Split(small);
        var tmp = new float[InH * InW];
        for (int c = 0; c < 3; c++)
        {
            using var f = new Mat();
            ch[2 - c].ConvertTo(f, MatType.CV_32F, 1 / 255.0);
            f.GetArray(out float[] a);
            a.CopyTo(t.Buffer.Span.Slice(c * tmp.Length, tmp.Length));
        }
        foreach (var c in ch) c.Dispose();
        using var r = s.Run([NamedOnnxValue.CreateFromTensor("img", t)]);
        return r.First().AsEnumerable<float>().ToArray();
    }
    public void Dispose() => s.Dispose();
}

// UVDoc 2D grid: g[c][v][u], c=0 x, c=1 y, normalised [-1,1] with align_corners=True over the raw image (W x H).
sealed class UvGrid(float[] g, int w, int h)
{
    public const int GH = 45, GW = 31;
    public readonly int W = w, H = h;
    // raw pixel sampled at grid coords (u in [0,GW-1], v in [0,GH-1]); bilinear, linear extrapolation past the edge
    public (double X, double Y) At(double u, double v)
    {
        int i = Math.Clamp((int)Math.Floor(u), 0, GW - 2), j = Math.Clamp((int)Math.Floor(v), 0, GH - 2);
        double a = u - i, b = v - j;
        double S(int c)
        {
            int o = c * GH * GW + j * GW + i;
            return (1 - b) * ((1 - a) * g[o] + a * g[o + 1]) + b * ((1 - a) * g[o + GW] + a * g[o + GW + 1]);
        }
        return ((S(0) + 1) / 2 * (W - 1), (S(1) + 1) / 2 * (H - 1));
    }
    // output (ow x oh) -> raw pixel map (CV_32FC2). Computed exactly: warpAffine/resize of a float map quantise the source
    // position to 1/32 of a grid cell (~2.5 archival px here).
    public Mat Map(int ow, int oh)
    {
        var d = new Vec2f[ow * oh];
        double su = (GW - 1.0) / (ow - 1), sv = (GH - 1.0) / (oh - 1);
        Parallel.For(0, oh, y => { for (int x = 0; x < ow; x++) { var (X, Y) = At(x * su, y * sv); d[y * ow + x] = new Vec2f((float)X, (float)Y); } });
        var m = new Mat(oh, ow, MatType.CV_32FC2);
        m.SetArray(d);
        return m;
    }
    // raw pixel -> output pixel (Newton on the piecewise-bilinear grid); Res = |At(q) - p| in raw px
    public (double X, double Y, double Res) Forward(double px, double py, int ow, int oh)
    {
        double u = px / (W - 1) * (GW - 1), v = py / (H - 1) * (GH - 1), res = double.MaxValue;
        for (int it = 0; it < 60; it++)
        {
            var (x, y) = At(u, v);
            double rx = x - px, ry = y - py;
            res = Math.Sqrt(rx * rx + ry * ry);
            if (res < 1e-4) break;
            const double e = 1e-4;
            var (xu, yu) = At(u + e, v); var (xv, yv) = At(u, v + e);
            double a = (xu - x) / e, b = (xv - x) / e, c = (yu - y) / e, dd = (yv - y) / e, det = a * dd - b * c;
            if (Math.Abs(det) < 1e-12) break;
            double du = (dd * rx - b * ry) / det, dv = (-c * rx + a * ry) / det;
            double st = Math.Min(1, 2 / Math.Max(1e-9, Math.Sqrt(du * du + dv * dv))); // at most 2 cells per step
            u -= st * du; v -= st * dv;
        }
        return (u / (GW - 1) * (ow - 1), v / (GH - 1) * (oh - 1), res);
    }
    // Outer ring of the grid in raw px: what the output frame covers.
    public Point[] Outline(int n = 8)
    {
        var p = new List<Point>();
        void Add(double u, double v) { var (x, y) = At(u, v); p.Add(new Point((int)Math.Round(x), (int)Math.Round(y))); }
        for (int k = 0; k < (GW - 1) * n; k++) Add(k / (double)n, 0);
        for (int k = 0; k < (GH - 1) * n; k++) Add(GW - 1, k / (double)n);
        for (int k = (GW - 1) * n; k > 0; k--) Add(k / (double)n, GH - 1);
        for (int k = (GH - 1) * n; k > 0; k--) Add(0, k / (double)n);
        return p.ToArray();
    }
}

// Known synthetic page warp flat -> curled (source px): cylinder gutter curl (Ang = wrap angle over the 30% of the page
// next to the gutter; single page: gutter at the right edge, spread: in the middle), page bow (Bow = lift at the centre
// as a fraction of H), pinhole projection with f = 2H, rotation, and a shrink so the page sits inside a dark border.
sealed record Curl(string Name, double Ang, double Bow, double RotDeg, double Shrink = 0.94)
{
    public static readonly Curl[] Sets = [new("flat", 0, 0, 0, 1), new("curl", 0.7, 0, 0.8), new("bow", 0, 0.03, -1.2), new("strong", 1.2, 0.03, 1.5)];
    public bool IsFlat => Ang == 0 && Bow == 0 && RotDeg == 0 && Shrink == 1;
    public (double X, double Y) F(double x, double y, int W, int H)
    {
        double cx = (W - 1) / 2.0, cy = (H - 1) / 2.0, f = 2.0 * H;
        bool spread = W > 1.1 * H;
        double pageW = spread ? W / 2.0 : W, g = spread ? W / 2.0 : W, Z = 0.3 * pageW, xp = x, z = 0;
        if (Ang > 0)
        {
            double R = Z / Ang;
            if (!spread || x < g) { double s0 = g - Z, t = x - s0; if (t > 0) { xp = s0 + R * Math.Sin(t / R); z = R * (1 - Math.Cos(t / R)); } }
            else { double s0 = g + Z, t = s0 - x; if (t > 0) { xp = s0 - R * Math.Sin(t / R); z = R * (1 - Math.Cos(t / R)); } }
        }
        double ux = (x - cx) / (W / 2.0);
        z += Bow * H * (1 - ux * ux);
        double m = Shrink * f / (f - z), x1 = (xp - cx) * m, y1 = (y - cy) * m, a = RotDeg * Math.PI / 180;
        return (cx + Math.Cos(a) * x1 - Math.Sin(a) * y1, cy + Math.Sin(a) * x1 + Math.Cos(a) * y1);
    }
    public (double X, double Y, double Res) Inv(double xq, double yq, int W, int H)
    {
        double x = (xq - (W - 1) / 2.0) / Shrink + (W - 1) / 2.0, y = (yq - (H - 1) / 2.0) / Shrink + (H - 1) / 2.0, res = 0;
        for (int it = 0; it < 30; it++)
        {
            var (fx, fy) = F(x, y, W, H);
            double rx = fx - xq, ry = fy - yq;
            res = Math.Sqrt(rx * rx + ry * ry);
            if (res < 1e-5) break;
            const double e = 1e-3;
            var (ax, ay) = F(x + e, y, W, H); var (bx, by) = F(x, y + e, W, H);
            double a = (ax - fx) / e, b = (bx - fx) / e, c = (ay - fy) / e, d = (by - fy) / e, det = a * d - b * c;
            x -= (d * rx - b * ry) / det; y -= (-c * rx + a * ry) / det;
        }
        return (x, y, res);
    }
    public Mat Apply(Mat flat)
    {
        int W = flat.Width, H = flat.Height;
        var d = new Vec2f[W * H];
        Parallel.For(0, H, y => { for (int x = 0; x < W; x++) { var (fx, fy, _) = Inv(x, y, W, H); d[y * W + x] = new Vec2f((float)fx, (float)fy); } });
        using var map = new Mat(H, W, MatType.CV_32FC2);
        map.SetArray(d);
        var o = new Mat();
        Cv2.Remap(flat, o, map, new Mat(), InterpolationFlags.Cubic, BorderTypes.Constant, Scalar.All(55));
        return o;
    }
}

static partial class U
{
    static readonly JsonSerializerOptions Json = new() { WriteIndented = true, NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals };
    static Mat Load(string path) => Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);
    static double Med(IEnumerable<double> xs) { var o = xs.OrderBy(x => x).ToList(); return o.Count == 0 ? double.NaN : o[o.Count / 2]; }

    // One resample raw -> dst: exact grid map + LANCZOS4 (same remap call and border as 004a ToTarget).
    public static Mat Unwarp(Mat raw, UvGrid g, Size dst, out double mapMs, out double remapMs)
    {
        var sw = Stopwatch.StartNew();
        using var map = g.Map(dst.Width, dst.Height);
        mapMs = sw.Elapsed.TotalMilliseconds; sw.Restart();
        var o = new Mat();
        Cv2.Remap(raw, o, map, new Mat(), InterpolationFlags.Lanczos4, BorderTypes.Replicate);
        remapMs = sw.Elapsed.TotalMilliseconds;
        return o;
    }

    static Point2f[] Fwd(Point2f[] l, Func<double, double, (double, double)> f) => l.Select(p => { var (x, y) = f(p.X, p.Y); return new Point2f((float)x, (float)y); }).ToArray();
    static Field FieldAt(List<Dw.PageFit> fits, List<Rect> pages, double x) => fits[Math.Max(0, pages.FindLastIndex(p => x >= p.X))].F;
    static Func<double, double, (double, double)> ByField(List<Dw.PageFit> fits, List<Rect> pages) =>
        (x, y) => { var (dx, dy) = FieldAt(fits, pages, x).D(x, y); return (x + dx, y + dy); };

    // ---- selftest ------------------------------------------------------------------------------------------------
    public static int SelfTest()
    {
        bool ok = true;
        var rng = new Random(7);
        foreach (var (W, H) in new[] { (388, 591), (789, 535) })
            foreach (var c in Curl.Sets.Skip(1))
            {
                double mx = 0;
                for (int k = 0; k < 2000; k++)
                {
                    double x = rng.NextDouble() * (W - 1), y = rng.NextDouble() * (H - 1);
                    var (cx, cy) = c.F(x, y, W, H); var (bx, by, _) = c.Inv(cx, cy, W, H);
                    mx = Math.Max(mx, Math.Max(Math.Abs(bx - x), Math.Abs(by - y)));
                }
                Console.WriteLine($"curl {c.Name} {W}x{H} round-trip max err {mx:E1} px"); ok &= mx < 1e-3;
            }
        // smooth non-trivial grid: rotation + bulge
        var g = new float[2 * UvGrid.GH * UvGrid.GW];
        for (int v = 0; v < UvGrid.GH; v++) for (int u = 0; u < UvGrid.GW; u++)
        {
            double a = -0.9 + 1.8 * u / (UvGrid.GW - 1), b = -0.9 + 1.8 * v / (UvGrid.GH - 1);
            g[v * UvGrid.GW + u] = (float)(a + 0.02 * b + 0.03 * (1 - b * b) * a);
            g[UvGrid.GH * UvGrid.GW + v * UvGrid.GW + u] = (float)(b - 0.02 * a + 0.05 * (1 - a * a));
        }
        var ug = new UvGrid(g, 400, 600);
        using (var m = ug.Map(61, 89)) // 2x grid-1 +1: every other output pixel sits exactly on a node
        {
            var n = m.At<Vec2f>(2 * 7, 2 * 5); var (ex, ey) = ug.At(5, 7);
            double e = Math.Max(Math.Abs(n.Item0 - ex), Math.Abs(n.Item1 - ey));
            Console.WriteLine($"grid map node err {e:E1} px"); ok &= e < 1e-3;
        }
        double fm = 0;
        for (int k = 0; k < 2000; k++)
        {
            double x = 40 + rng.NextDouble() * 320, y = 60 + rng.NextDouble() * 480;
            var (ox, oy, res) = ug.Forward(x, y, 400, 600);
            var (bx, by) = ug.At(ox / 399 * (UvGrid.GW - 1), oy / 599 * (UvGrid.GH - 1));
            fm = Math.Max(fm, Math.Max(res, double.Hypot(bx - x, by - y)));
        }
        Console.WriteLine($"grid forward round-trip max err {fm:E1} px"); ok &= fm < 1e-2;
        Console.WriteLine(ok ? "SELFTEST PASS" : "SELFTEST FAIL");
        return ok ? 0 : 1;
    }

    // ---- EP attribution + parity ---------------------------------------------------------------------------------
    public static int Ep(Dictionary<string, string> opt)
    {
        string outDir = Path.GetFullPath(opt["out"]); Directory.CreateDirectory(outDir);
        Console.WriteLine($"ORT providers: {string.Join(", ", OrtEnv.Instance().GetAvailableProviders())}");
        using var img = Load(opt["img"]);
        var grids = new Dictionary<string, float[]>();
        foreach (bool dml in new[] { true, false })
        {
            var sw = Stopwatch.StartNew();
            using var net = new Net(opt["model"], dml);
            double create = sw.Elapsed.TotalMilliseconds;
            var ms = new List<double>();
            for (int r = 0; r < 8; r++) { sw.Restart(); grids[net.Ep] = net.Grid(img); ms.Add(sw.Elapsed.TotalMilliseconds); }
            Console.WriteLine($"{net.Ep}: session {create:F0} ms, first {ms[0]:F0} ms, steady median {Med(ms.Skip(1)):F1} ms (incl. resize+tensor)");
            using var pn = new Net(opt["model"], dml, Path.Combine(outDir, "prof_" + net.Ep));
            pn.Grid(img); pn.Grid(img);
            Console.WriteLine($"  nodes per EP: {NodeProviders(pn.EndProfiling())}");
        }
        if (grids.TryGetValue("DML", out var a) && grids.TryGetValue("CPU", out var b))
            Console.WriteLine($"DML vs CPU grid max|diff| {a.Zip(b).Max(t => Math.Abs(t.First - t.Second)):E2} (normalised; x{(img.Width - 1) / 2.0:F0} px)");
        return 0;
    }

    static string NodeProviders(string profileFile)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(profileFile));
        var counts = new Dictionary<string, (int N, double Us)>();
        foreach (var e in doc.RootElement.EnumerateArray())
            if (e.TryGetProperty("cat", out var cat) && cat.GetString() == "Node" && e.TryGetProperty("args", out var a) && a.TryGetProperty("provider", out var p)
                && e.GetProperty("name").GetString()!.EndsWith("_kernel_time"))
            {
                var k = $"{p.GetString()}[{a.GetProperty("op_name").GetString()}]";
                var c = counts.GetValueOrDefault(k);
                counts[k] = (c.N + 1, c.Us + e.GetProperty("dur").GetDouble());
            }
        return string.Join(", ", counts.OrderByDescending(kv => kv.Value.Us).Select(kv => $"{kv.Key} x{kv.Value.N / 2} {kv.Value.Us / 2000:F1}ms"));
    }

    // ---- geometry on every page x curl set --------------------------------------------------------------------------
    record Dist(double Rms, double P95);
    record Row(string Set, string Id, int W, int H, string Modes, Metrics Raw, Metrics Deskew, Metrics DewarpLoo, Metrics Uv, int UvWorse, int DewWorse,
        Dist GtRaw, Dist GtDeskew, Dist GtDewarp, Dist GtUv, double LostInk, double OutPct, double FwdMaxRes,
        double NetMs, double MapMs, double RemapMs, double Fit004aMs, string Flag);

    public static int Geom(Dictionary<string, string> opt)
    {
        string outDir = Path.GetFullPath(opt["out"]), ov = Path.Combine(outDir, "overlay");
        Directory.CreateDirectory(ov);
        using var net = new Net(opt["model"], opt.GetValueOrDefault("ep") != "cpu");
        Console.WriteLine($"EP {net.Ep}  OpenCV {Cv2.GetVersionString()} threads={Cv2.GetNumThreads()}");
        var sets = opt.TryGetValue("sets", out var ss) ? Curl.Sets.Where(c => ss.Split(',').Contains(c.Name)).ToArray() : Curl.Sets;
        var rows = new List<Row>();
        var files = Directory.GetFiles(opt["src"], "*.jpg").Order().ToList();
        if (opt.TryGetValue("only", out var only)) files = files.Where(f => only.Split(',').Contains(Path.GetFileNameWithoutExtension(f))).ToList();
        net.Grid(Load(files[0])); // DML compile for the fixed 712x488 shape, once
        foreach (var path in files)
        {
            string id = Path.GetFileNameWithoutExtension(path);
            using var flat = Load(path);
            int W = flat.Width, H = flat.Height;
            var aFlat = Analysis.Run(flat);
            foreach (var cs in sets)
            {
                using var img = cs.IsFlat ? flat.Clone() : cs.Apply(flat);
                var a = Analysis.Run(img, metrics: true);
                var sw = Stopwatch.StartNew();
                var ug = new UvGrid(net.Grid(img), W, H);
                double netMs = sw.Elapsed.TotalMilliseconds;
                int pages = W > 1.1 * H ? 2 : 1;
                double fa = Math.Min(3508.0 / H, 2480.0 * pages / W);
                using (var t = Unwarp(img, ug, new Size((int)Math.Round(W * fa), (int)Math.Round(H * fa)), out double mapMs, out double remapMs))
                {
                    double maxRes = 0;
                    Func<double, double, (double, double)> uvF = (x, y) => { var (ox, oy, r) = ug.Forward(x, y, W, H); maxRes = Math.Max(maxRes, r); return (ox, oy); };
                    var rawS = Dw.Stats(a.RawH, a.RawV);
                    var looS = a.PolyLoo!.SelectMany(p => p.Loo).ToList();
                    var uvS = Dw.Stats(a.RawH.Select(l => Fwd(l, uvF)).ToList(), a.RawV.Select(l => Fwd(l, uvF)).ToList());
                    int Worse(List<LineStat> s) => rawS.Zip(s).Count(t => t.Second.MaxRes > t.First.MaxRes + 0.5 || Math.Abs(t.Second.SlopeDeg) > Math.Abs(t.First.SlopeDeg) + 0.2);
                    // dense GT: flat grid points -> known warp -> method; non-affine residual per page half vs the flat source
                    Dist G(Func<double, double, (double, double)> f) => Distortion(W, H, (x, y) => { var (cx, cy) = cs.F(x, y, W, H); return f(cx, cy); });
                    Dist gR = G((x, y) => (x, y)), gD = G(ByField(a.Rot, a.Pages)), gP = G(ByField(a.Poly, a.Pages)), gU = G(uvF);
                    var (lost, outPct) = Coverage(flat, cs, ug);
                    var mRaw = Metrics.Of(rawS); var mUv = Metrics.Of(uvS);
                    string flag = rawS.Count == 0 ? "no-lines" : (mUv.Rms > mRaw.Rms + 0.1 || mUv.SkewDeg > mRaw.SkewDeg + 0.1 || mUv.MaxRes > mRaw.MaxRes + 0.3) ? "WORSE" : "ok";
                    var row = new Row(cs.Name, id, W, H, string.Join("/", a.PolyInfo.Select(p => p.Mode)), mRaw, Metrics.Of(a.Rot.SelectMany(p => p.Xform).ToList()), Metrics.Of(looS), mUv,
                        Worse(uvS), Worse(looS), gR, gD, gP, gU, Math.Round(lost, 4), Math.Round(outPct, 4), Math.Round(maxRes, 4),
                        Math.Round(netMs, 1), Math.Round(mapMs, 1), Math.Round(remapMs, 1), Math.Round(a.FitMs + a.MapMs, 1), flag);
                    rows.Add(row);
                    Overlays(img, a, ug, uvF, Path.Combine(ov, $"{cs.Name}_{id}"));
                    Console.WriteLine($"{cs.Name,-6} {id} {W}x{H} lines {mRaw.NH}+{mRaw.NV} skew {mRaw.SkewDeg:F2}/{row.Deskew.SkewDeg:F2}/{row.DewarpLoo.SkewDeg:F2}/uv {mUv.SkewDeg:F2}  rms {mRaw.Rms:F2}/{row.Deskew.Rms:F2}/{row.DewarpLoo.Rms:F2}/uv {mUv.Rms:F2}  max {mRaw.MaxRes:F2}/{row.DewarpLoo.MaxRes:F2}/uv {mUv.MaxRes:F2}" +
                        $"  GT nonaffine rms {gR.Rms:F2}/{gD.Rms:F2}/{gP.Rms:F2}/uv {gU.Rms:F2} p95 {gR.P95:F2}/{gD.P95:F2}/{gP.P95:F2}/uv {gU.P95:F2}" +
                        $"  lostInk {lost:P1} out {outPct:P1} ms net {netMs:F0} map {mapMs:F0} remap {remapMs:F0} {flag}");
                }
                a.InvRot.Dispose(); a.InvPoly.Dispose();
            }
            aFlat.InvRot.Dispose(); aFlat.InvPoly.Dispose();
        }
        File.WriteAllText(Path.Combine(outDir, "geom.json"), JsonSerializer.Serialize(rows, Json));
        File.WriteAllText(Path.Combine(outDir, "geom.html"), Html(rows, sets), Encoding.UTF8);
        foreach (var cs in sets) Summary(rows.Where(r => r.Set == cs.Name).ToList(), cs.Name);
        return 0;
    }

    // LostInk = share of the flat page's dark (Otsu) pixels whose (curled) position falls outside the UVDoc page outline, i.e.
    // content UVDoc crops away. OutPct = share of the output sampled from outside the input image (replicated border).
    static (double Lost, double Out) Coverage(Mat flat, Curl cs, UvGrid g)
    {
        using var gray = new Mat(); Cv2.CvtColor(flat, gray, ColorConversionCodes.BGR2GRAY);
        using var ink = new Mat(); Cv2.Threshold(gray, ink, 0, 255, ThresholdTypes.BinaryInv | ThresholdTypes.Otsu);
        ink.GetArray(out byte[] m);
        var outline = g.Outline().Select(p => new Point2f(p.X, p.Y)).ToArray();
        int total = 0, lost = 0;
        for (int y = 0; y < flat.Height; y += 2) for (int x = 0; x < flat.Width; x += 2)
            if (m[y * flat.Width + x] != 0)
            {
                total++;
                var (cx, cy) = cs.F(x, y, flat.Width, flat.Height);
                if (Cv2.PointPolygonTest(outline, new Point2f((float)cx, (float)cy), false) < 0) lost++;
            }
        int n = 0, o = 0;
        for (double v = 0; v <= UvGrid.GH - 1; v += 0.25) for (double u = 0; u <= UvGrid.GW - 1; u += 0.25)
        { var (x, y) = g.At(u, v); n++; if (x < 0 || y < 0 || x > g.W - 1 || y > g.H - 1) o++; }
        return (total == 0 ? 0 : lost / (double)total, o / (double)n);
    }

    // Non-affine distortion of a flat->output map: sample the page on a grid (3-97%), fit one affine per page half (a spread's
    // halves may sit at different angles in the scan) and report the residual rms / p95 in source px. 0 = only a
    // rotation/scale/shear/crop away from the flat source.
    static Dist Distortion(int W, int H, Func<double, double, (double, double)> f)
    {
        bool spread = W > 1.1 * H;
        var res = new List<double>();
        double step = Math.Max(W, H) / 80.0;
        foreach (var (x0, x1) in spread ? new[] { (0.0, W / 2.0), (W / 2.0, (double)W) } : [(0.0, (double)W)])
        {
            var pts = new List<(double X, double Y, double Qx, double Qy)>();
            for (double y = 0.03 * H; y <= 0.97 * H; y += step)
                for (double x = x0 + 0.03 * (x1 - x0); x <= x1 - 0.03 * (x1 - x0); x += step) { var (qx, qy) = f(x, y); pts.Add((x, y, qx, qy)); }
            using var A = new Mat(pts.Count, 3, MatType.CV_64FC1); using var B = new Mat(pts.Count, 2, MatType.CV_64FC1);
            for (int i = 0; i < pts.Count; i++) { A.Set(i, 0, 1.0); A.Set(i, 1, pts[i].X); A.Set(i, 2, pts[i].Y); B.Set(i, 0, pts[i].Qx); B.Set(i, 1, pts[i].Qy); }
            using var X = new Mat();
            Cv2.Solve(A, B, X, DecompTypes.SVD);
            for (int i = 0; i < pts.Count; i++)
            {
                double ex = pts[i].Qx - (X.At<double>(0, 0) + X.At<double>(1, 0) * pts[i].X + X.At<double>(2, 0) * pts[i].Y);
                double ey = pts[i].Qy - (X.At<double>(0, 1) + X.At<double>(1, 1) * pts[i].X + X.At<double>(2, 1) * pts[i].Y);
                res.Add(Math.Sqrt(ex * ex + ey * ey));
            }
        }
        res.Sort();
        return new Dist(Math.Round(Math.Sqrt(res.Average(r => r * r)), 3), Math.Round(res[(int)(0.95 * (res.Count - 1))], 3));
    }

    // 2x nearest. _in: input with traced borders (red/blue) and where UVDoc samples from (orange grid). _dew / _uv: 004a
    // dewarp / UVDoc output at source scale with the traced borders mapped through each forward map (green).
    static void Overlays(Mat img, Analysis a, UvGrid g, Func<double, double, (double, double)> uvF, string stem)
    {
        int W = img.Width, H = img.Height;
        using (var o = new Mat())
        {
            Cv2.Resize(img, o, new Size(), 2, 2, InterpolationFlags.Nearest);
            Point P(double u, double v) { var (x, y) = g.At(u, v); return new Point((int)(2 * x), (int)(2 * y)); }
            for (int v = 0; v < UvGrid.GH; v += 4) for (double u = 0; u < UvGrid.GW - 1; u += 0.25) Cv2.Line(o, P(u, v), P(u + 0.25, v), new Scalar(0, 170, 255), 1, LineTypes.AntiAlias);
            for (int u = 0; u < UvGrid.GW; u += 3) for (double v = 0; v < UvGrid.GH - 1; v += 0.25) Cv2.Line(o, P(u, v), P(u, v + 0.25), new Scalar(0, 170, 255), 1, LineTypes.AntiAlias);
            Lines(o, a.RawH, new Scalar(0, 0, 255)); Lines(o, a.RawV, new Scalar(255, 0, 0));
            Cv2.ImWrite(stem + "_in.jpg", o, [new ImageEncodingParam(ImwriteFlags.JpegQuality, 85)]);
        }
        using (var dew = new Mat())
        {
            Cv2.Remap(img, dew, a.InvPoly, new Mat(), InterpolationFlags.Linear, BorderTypes.Replicate);
            using var o = new Mat(); Cv2.Resize(dew, o, new Size(), 2, 2, InterpolationFlags.Nearest);
            var f = ByField(a.Poly, a.Pages);
            Lines(o, a.RawH.Concat(a.RawV).Select(l => Fwd(l, f)), new Scalar(0, 200, 0));
            Cv2.ImWrite(stem + "_dew.jpg", o, [new ImageEncodingParam(ImwriteFlags.JpegQuality, 85)]);
        }
        using (var m = g.Map(W, H))
        using (var uv = new Mat())
        {
            Cv2.Remap(img, uv, m, new Mat(), InterpolationFlags.Linear, BorderTypes.Replicate);
            using var o = new Mat(); Cv2.Resize(uv, o, new Size(), 2, 2, InterpolationFlags.Nearest);
            Lines(o, a.RawH.Concat(a.RawV).Select(l => Fwd(l, uvF)), new Scalar(0, 200, 0));
            Cv2.ImWrite(stem + "_uv.jpg", o, [new ImageEncodingParam(ImwriteFlags.JpegQuality, 85)]);
        }
        static void Lines(Mat o, IEnumerable<Point2f[]> ls, Scalar c)
        { foreach (var p in ls) Cv2.Polylines(o, [p.Select(q => new Point(q.X * 2, q.Y * 2)).ToArray()], false, c, 2); }
    }

    static void Summary(List<Row> rs, string set)
    {
        var l = rs.Where(r => r.Raw.NH + r.Raw.NV > 0).ToList();
        if (l.Count == 0) { Console.WriteLine($"SUMMARY {set}: no lines"); return; }
        double M(Func<Row, double> f) => l.Average(f);
        string gt = $" | GT nonaffine rms in {rs.Average(r => r.GtRaw.Rms):F3} deskew {rs.Average(r => r.GtDeskew.Rms):F3} dewarp {rs.Average(r => r.GtDewarp.Rms):F3} uv {rs.Average(r => r.GtUv.Rms):F3}" +
            $" p95 {rs.Average(r => r.GtRaw.P95):F2}/{rs.Average(r => r.GtDeskew.P95):F2}/{rs.Average(r => r.GtDewarp.P95):F2}/uv {rs.Average(r => r.GtUv.P95):F2} | uv better than dewarp on {rs.Count(r => r.GtUv.Rms < r.GtDewarp.Rms)}/{rs.Count} pages";
        Console.WriteLine($"SUMMARY {set} pages={rs.Count} withLines={l.Count} traced lines {l.Sum(r => r.Raw.NH + r.Raw.NV)} | skew raw {M(r => r.Raw.SkewDeg):F3} deskew {M(r => r.Deskew.SkewDeg):F3} dewarpLoo {M(r => r.DewarpLoo.SkewDeg):F3} uv {M(r => r.Uv.SkewDeg):F3} | " +
            $"rms {M(r => r.Raw.Rms):F3}/{M(r => r.Deskew.Rms):F3}/{M(r => r.DewarpLoo.Rms):F3}/uv {M(r => r.Uv.Rms):F3} | maxres {M(r => r.Raw.MaxRes):F3}/{M(r => r.DewarpLoo.MaxRes):F3}/uv {M(r => r.Uv.MaxRes):F3} | " +
            $"worse lines uv {l.Sum(r => r.UvWorse)} dewLoo {l.Sum(r => r.DewWorse)} | flags {string.Join(",", rs.GroupBy(r => r.Flag).Select(g => g.Key + "=" + g.Count()))}{gt} | " +
            $"lostInk mean {rs.Average(r => r.LostInk):P2} max {rs.Max(r => r.LostInk):P2} out mean {rs.Average(r => r.OutPct):P1} | fwdRes max {rs.Max(r => r.FwdMaxRes):E1} | ms net {Med(rs.Select(r => r.NetMs)):F0} map {Med(rs.Select(r => r.MapMs)):F0} remap {Med(rs.Select(r => r.RemapMs)):F0} (004a fit+map {Med(rs.Select(r => r.Fit004aMs)):F0})");
    }

    static string Html(List<Row> rows, Curl[] sets)
    {
        var sb = new StringBuilder();
        sb.Append("""
<!DOCTYPE html><html><head><meta charset="utf-8"><title>004b dewarp-uvdoc: geometry</title><style>
body{font:13px system-ui;margin:12px;background:#222;color:#ddd}table{border-collapse:collapse;margin-bottom:10px}td,th{border:1px solid #555;padding:2px 6px;text-align:right}
th{background:#333}.WORSE{background:#622}.no-lines{background:#553}.pg{margin:14px 0;border-top:1px solid #555;padding-top:6px}
.pane{display:inline-block;vertical-align:top;margin-right:6px;font-size:11px}.pane img{width:var(--w,420px);image-rendering:pixelated}a{color:#8cf}.b{color:#8f8}.w{color:#f88}
</style></head><body><h2>004b dewarp-uvdoc — UVDoc vs 004a on every HR page, flat and synthetic curl</h2>
<p>Panes: <b>input</b> (red/blue = 004a border traces, orange = where UVDoc samples from) | <b>004a dewarp</b> | <b>UVDoc</b> (green = the traced borders mapped through each method's forward map; straight green = flat).
Metrics: span-weighted over the input's traced borders, source px. 004a dewarp is held-out (leave one line out); UVDoc never sees the borders. GT = dense point grid of the flat page pushed through the known warp and then each method; non-affine residual per page half vs the flat source (source px; on the flat set the input is 0 by definition, so it shows distortion a method adds).
lostInk = flat-page ink outside the UVDoc page outline (cropped away). WORSE = UVDoc rms +0.1, skew +0.1° or maxres +0.3 px vs input.
OCR: <a href="../score-flat/viewer.html">flat set</a>, <a href="../score-curl/viewer.html">curled set</a>.
Set: SETLINKS Width <input type=range min=250 max=1200 value=420 oninput="document.body.style.setProperty('--w',this.value+'px')"></p>
""".Replace("SETLINKS", string.Join(" ", sets.Select(s => $"<a href='#s_{s.Name}'>{s.Name}</a>"))));
        string F(double x) => double.IsNaN(x) ? "-" : x.ToString("F2");
        string C(double uv, double best) => double.IsNaN(uv) ? "" : uv <= best + 1e-9 ? "b" : "w";
        foreach (var s in sets)
        {
            sb.Append($"<h3 id='s_{s.Name}'>{s.Name} (ang {s.Ang}, bow {s.Bow}, rot {s.RotDeg}°, shrink {s.Shrink})</h3><table><tr><th>page</th><th>size</th><th>lines</th><th>skew° in / deskew / dewarp(LOO) / <b>uv</b></th><th>rms px</th><th>maxres px</th><th>GT non-affine rms px in/deskew/dewarp/uv</th><th>GT p95 px</th><th>lostInk</th><th>net+map+remap ms</th><th>flag</th></tr>");
            foreach (var r in rows.Where(r => r.Set == s.Name))
                sb.Append($"<tr class='{r.Flag}'><td><a href='#p{s.Name}{r.Id}'>{r.Id}</a></td><td>{r.W}x{r.H}</td><td>{r.Raw.NH}+{r.Raw.NV}</td>" +
                    $"<td>{F(r.Raw.SkewDeg)} / {F(r.Deskew.SkewDeg)} / {F(r.DewarpLoo.SkewDeg)} / <span class={C(r.Uv.SkewDeg, Math.Min(r.Deskew.SkewDeg, r.DewarpLoo.SkewDeg))}>{F(r.Uv.SkewDeg)}</span></td>" +
                    $"<td>{F(r.Raw.Rms)} / {F(r.Deskew.Rms)} / {F(r.DewarpLoo.Rms)} / <span class={C(r.Uv.Rms, Math.Min(r.Deskew.Rms, r.DewarpLoo.Rms))}>{F(r.Uv.Rms)}</span></td>" +
                    $"<td>{F(r.Raw.MaxRes)} / {F(r.DewarpLoo.MaxRes)} / {F(r.Uv.MaxRes)}</td>" +
                    $"<td>{F(r.GtRaw.Rms)} / {F(r.GtDeskew.Rms)} / {F(r.GtDewarp.Rms)} / <span class={C(r.GtUv.Rms, Math.Min(r.GtDeskew.Rms, r.GtDewarp.Rms))}>{F(r.GtUv.Rms)}</span></td><td>{F(r.GtRaw.P95)} / {F(r.GtDeskew.P95)} / {F(r.GtDewarp.P95)} / {F(r.GtUv.P95)}</td>" +
                    $"<td>{r.LostInk:P1}</td><td>{r.NetMs:F0}+{r.MapMs:F0}+{r.RemapMs:F0}</td><td>{r.Flag}</td></tr>");
            sb.Append("</table>");
            foreach (var r in rows.Where(r => r.Set == s.Name))
                sb.Append($"<div class=pg id='p{s.Name}{r.Id}'><b>{s.Name} {r.Id}</b> {r.Flag} — rms {F(r.Raw.Rms)}→dewarp {F(r.DewarpLoo.Rms)} / uv {F(r.Uv.Rms)} px, skew {F(r.Raw.SkewDeg)}→{F(r.DewarpLoo.SkewDeg)} / uv {F(r.Uv.SkewDeg)}°<br>" +
                    string.Join("", new[] { ("in", "input"), ("dew", "004a dewarp"), ("uv", "UVDoc") }.Select(p => $"<div class=pane>{p.Item2}<br><img loading=lazy src='overlay/{s.Name}_{r.Id}_{p.Item1}.jpg'></div>")) + "</div>");
        }
        sb.Append("</body></html>");
        return sb.ToString();
    }

    // ---- SrJudge sets ----------------------------------------------------------------------------------------------
    public static int CurlSet(Dictionary<string, string> opt)
    {
        string inDir = Path.GetFullPath(opt["inputs"]), outDir = Path.GetFullPath(opt["out"]);
        var cs = Curl.Sets.Single(c => c.Name == opt["curl"]);
        foreach (var d in new[] { "", "gt", "ref" }) Directory.CreateDirectory(Path.Combine(outDir, d));
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(inDir, "targets.json")));
        var keep = doc.RootElement.EnumerateArray().Where(t => t.GetProperty("Kind").GetString() is "HR" or "IT").ToList();
        foreach (var t in keep)
        {
            string id = t.GetProperty("Id").GetString()!;
            using var flat = Cv2.ImRead(Path.Combine(inDir, id + ".png"), ImreadModes.Color);
            using var c = cs.Apply(flat);
            Cv2.ImWrite(Path.Combine(outDir, id + ".png"), c);
            foreach (var sub in new[] { "gt/" + id + ".txt", "ref/" + id + ".png" })
                if (File.Exists(Path.Combine(inDir, sub))) File.Copy(Path.Combine(inDir, sub), Path.Combine(outDir, sub), true);
            Console.WriteLine($"{id} {flat.Width}x{flat.Height} curled ({cs.Name})");
        }
        File.WriteAllText(Path.Combine(outDir, "targets.json"), "[" + string.Join(",", keep.Select(t => t.GetRawText())) + "]");
        return 0;
    }

    public static int Cand(Dictionary<string, string> opt)
    {
        string inDir = Path.GetFullPath(opt["inputs"]), outDir = Path.Combine(Path.GetFullPath(opt["out"]), "uvdoc");
        Directory.CreateDirectory(outDir);
        int runs = int.Parse(opt["runs"]);
        using var net = new Net(opt["model"], opt.GetValueOrDefault("ep") != "cpu");
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(inDir, "targets.json")));
        Console.WriteLine($"EP {net.Ep}");
        var timing = new Dictionary<string, double>();
        foreach (var t in doc.RootElement.EnumerateArray())
        {
            string id = t.GetProperty("Id").GetString()!;
            var dst = new Size(t.GetProperty("DstW").GetInt32(), t.GetProperty("DstH").GetInt32());
            using var raw = Cv2.ImRead(Path.Combine(inDir, id + ".png"), ImreadModes.Color);
            var ms = new List<double>(); var parts = new List<(double, double, double)>();
            Mat? last = null;
            for (int r = 0; r <= runs; r++) // r=0 warm-up
            {
                last?.Dispose();
                var sw = Stopwatch.StartNew();
                var g = new UvGrid(net.Grid(raw), raw.Width, raw.Height);
                double netMs = sw.Elapsed.TotalMilliseconds;
                last = Unwarp(raw, g, dst, out double mapMs, out double remapMs);
                if (r > 0) { ms.Add(sw.Elapsed.TotalMilliseconds); parts.Add((netMs, mapMs, remapMs)); }
            }
            timing[id] = Math.Round(Med(ms), 1);
            Cv2.ImWrite(Path.Combine(outDir, id + ".png"), last!, [new ImageEncodingParam(ImwriteFlags.PngCompression, 1)]);
            last!.Dispose();
            Console.WriteLine($"{id,-9} {raw.Width}x{raw.Height} -> {dst.Width}x{dst.Height}  total {timing[id]} ms (net {Med(parts.Select(p => p.Item1)):F0} map {Med(parts.Select(p => p.Item2)):F0} remap {Med(parts.Select(p => p.Item3)):F0})");
        }
        File.WriteAllText(Path.Combine(outDir, "timing.json"), JsonSerializer.Serialize(timing, Json));
        return 0;
    }
}
