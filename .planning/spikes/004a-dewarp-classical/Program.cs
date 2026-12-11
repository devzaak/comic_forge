// Spike 004a dewarp-classical: classical page flattening from panel borders, OpenCvSharp only.
//
// Model (per page; a 2-page spread is split at the gutter and each half gets its own field):
//   1. Trace panel borders: directional black-hat > 40 grey levels, morphological open with a long 1-px kernel (horizontal, then on the
//      transposed image for vertical), per-column thin runs (<= 0.8% of the page's long side), chained left to right.
//      Keep chains spanning >= 18% of the page, nearly straight (max residual <= 1.5% of page), and within
//      1.5 deg of the page's dominant angle (drops perspective lines in the art).
//   2. Forward displacement field d(x,y) such that every horizontal border maps to a constant y and every
//      vertical one to a constant x:  y + dy(u,v) = t_i,  dy = sum c_ab u^a v^b (a=1..3, b=0..2), dx likewise with
//      the roles swapped; u,v = page-normalised coords. Per-line offsets t_i are free unknowns; linear least squares
//      with a small ridge; one robust refit dropping lines with rms > max(1 px, 3x median). a>=1 anchors the page's
//      centre line, so no global stretch is introduced. The linear terms are the deskew (rotation to first order);
//      a cubic along the line covers gutter curl, which is one-sided.
//   3. Inverse map by fixed-point iteration (p = p' - d(p)) at source scale, then ONE resample straight to the
//      archival target: warpAffine the map to target size, cv::remap(LANCZOS4) from the raw pixels.
//   Safety: < 2 lines in a direction -> that direction only gets the rotation; max non-rotational |d| > 5% of the page -> fall back
//   to rotation; no lines at all -> identity.
//
//   Dewarp cand --inputs <SrJudge inputs> --out <dir> [--runs 3]
//       writes <out>/<variant>/<Id>.png at DstW x DstH + timing.json for identity (remap control), deskew, dewarp,
//       dewarp+crop, plus <out>/geom.json (straightness before/after per page).
//   Dewarp geom --src <dir of jpg> --out <dir> [--runs 1]   every page: overlays, geom.json, viewer.html
//   Dewarp textskew --out <file> name=<dir> ...             OCR-box angle stats from SrJudge's <Id>.v6m.ocr.json
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using OpenCvSharp;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Console.OutputEncoding = Encoding.UTF8;
var opt = new Dictionary<string, string> { ["runs"] = "3" };
var pos = new List<string>();
for (int i = 1; i < args.Length; i++)
    if (args[i].StartsWith("--")) opt[args[i][2..]] = args[++i]; else pos.Add(args[i]);
return args[0] switch { "cand" => Modes.Cand(opt), "geom" => Modes.Geom(opt), "textskew" => Modes.TextSkew(opt, pos), "selftest" => Modes.SelfTest(), "dbg" => Modes.Dbg(pos), _ => 2 };

record LineStat(bool Horiz, double SlopeDeg, double Rms, double MaxRes, double Span);
record Metrics(int NH, int NV, double SkewDeg, double Rms, double MaxRes, double P90MaxRes)
{
    public static Metrics Of(List<LineStat> ls)
    {
        if (ls.Count == 0) return new(0, 0, double.NaN, double.NaN, double.NaN, double.NaN);
        double w = ls.Sum(l => l.Span);
        var mx = ls.Select(l => l.MaxRes).OrderBy(x => x).ToList();
        return new(ls.Count(l => l.Horiz), ls.Count(l => !l.Horiz), R(ls.Sum(l => Math.Abs(l.SlopeDeg) * l.Span) / w, 3),
            R(ls.Sum(l => l.Rms * l.Span) / w), R(ls.Sum(l => l.MaxRes * l.Span) / w), R(mx[(int)(0.9 * (mx.Count - 1))]));
    }
    static double R(double x, int d = 2) => Math.Round(x, d);
}
record PageInfo(int X0, int X1, string Mode, double AngleDeg, int LinesH, int LinesV, int Dropped, double MaxDisp);

sealed class Field
{
    public double Cx, Cy, Hw, Hh;
    public readonly double[] Ky = new double[9], Kx = new double[9]; // dy terms u^a v^b, dx terms v^a u^b; k=(a-1)*3+b
    public double ULo = -1.2, UHi = 1.2, VLo = -1.2, VHi = 1.2;
    public string Mode = "none";
    public double AngleDeg;
    public (double Dx, double Dy) D(double x, double y)
    {
        double u = Math.Clamp((x - Cx) / Hw, ULo, UHi), v = Math.Clamp((y - Cy) / Hh, VLo, VHi);
        double dx = 0, dy = 0, ua = 1, va = 1;
        for (int a = 1; a <= 3; a++)
        {
            ua *= u; va *= v;
            dy += ua * (Ky[(a - 1) * 3] + v * (Ky[(a - 1) * 3 + 1] + v * Ky[(a - 1) * 3 + 2]));
            dx += va * (Kx[(a - 1) * 3] + u * (Kx[(a - 1) * 3 + 1] + u * Kx[(a - 1) * 3 + 2]));
        }
        return (dx, dy);
    }
    public void SetRotation(double alpha) // alpha = page rotation (rad); correction rotates by -alpha
    {
        Array.Clear(Ky); Array.Clear(Kx);
        Ky[0] = -alpha * Hw; Kx[0] = alpha * Hh;
        ULo = VLo = -1.2; UHi = VHi = 1.2;
        Mode = "rotate"; AngleDeg = alpha * 180 / Math.PI;
    }
}

static class Dw
{
    // ---- line tracing -------------------------------------------------------------------------------------------
    public static List<Point2f[]> Detect(Mat gray, Rect page, bool horiz)
    {
        using var roi = new Mat(gray, page);
        using var g = new Mat();
        if (horiz) roi.CopyTo(g); else Cv2.Transpose(roi, g);
        int W = g.Width, H = g.Height;
        // Directional black-hat = how much darker a pixel is than the paper just above/below it. A global Otsu mask
        // loses 1-2 px borders after any sub-pixel resample (0.5 px shift: -57% traced length); this does not, and it
        // ignores wide black fills that touch a border.
        int maxT = Math.Max(3, (int)Math.Round(0.008 * Math.Max(page.Width, page.Height)));
        using var bh = new Mat();
        using (var kv = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(1, 2 * maxT + 1)))
            Cv2.MorphologyEx(g, bh, MorphTypes.BlackHat, kv);
        using var ink = new Mat();
        Cv2.Threshold(bh, ink, 40, 255, ThresholdTypes.Binary);
        bh.GetArray(out byte[] gv);
        using var k = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(Math.Max(12, (int)(0.05 * W)), 1));
        using var open = new Mat();
        Cv2.MorphologyEx(ink, open, MorphTypes.Open, k);
        open.GetArray(out byte[] m);
        var done = new List<List<Point2f>>();
        var active = new List<(List<Point2f> P, int LastX, float LastY)>();
        var cs = new List<float>();
        for (int x = 0; x < W; x++)
        {
            cs.Clear();
            for (int y = 0; y < H;)
            {
                if (m[y * W + x] == 0) { y++; continue; }
                int y0 = y;
                while (y < H && m[y * W + x] != 0) y++;
                if (y - y0 > maxT) continue;
                // sub-pixel centre: black-hat-weighted centroid over the run +-1 px
                double sw = 0, sy = 0;
                for (int yy = Math.Max(0, y0 - 1); yy <= Math.Min(H - 1, y); yy++) { double w = gv[yy * W + x]; sw += w; sy += w * yy; }
                cs.Add(sw > 0 ? (float)(sy / sw) : (y0 + y - 1) / 2f);
            }
            foreach (var c in cs)
            {
                int best = -1; double bd = double.MaxValue;
                for (int i = 0; i < active.Count; i++)
                {
                    var a = active[i];
                    if (a.LastX == x) continue;
                    double d = Math.Abs(c - a.LastY);
                    if (d <= 1.5 + 0.15 * (x - a.LastX - 1) && d < bd) { bd = d; best = i; }
                }
                if (best < 0) active.Add((new List<Point2f> { new(x, c) }, x, c));
                else { var a = active[best]; a.P.Add(new(x, c)); active[best] = (a.P, x, c); }
            }
            for (int i = active.Count - 1; i >= 0; i--)
                if (x - active[i].LastX > 12) { done.Add(active[i].P); active.RemoveAt(i); }
        }
        done.AddRange(active.Select(a => a.P));
        var res = new List<Point2f[]>();
        foreach (var ch in done)
        {
            // drop page-edge shadows / fold lines
            var p = ch.Where(q => q.X >= 0.015 * W && q.X <= 0.985 * W && q.Y >= 0.01 * H && q.Y <= 0.99 * H).ToArray();
            if (p.Length < 5) continue;
            double span = p[^1].X - p[0].X;
            if (span < 0.18 * W || p.Length < 0.5 * span) continue;
            var (_, _, _, maxRes) = LineFit(p);
            if (maxRes > 0.015 * H) continue;
            res.Add(p.Select(q => horiz ? new Point2f(q.X + page.X, q.Y + page.Y) : new Point2f(q.Y + page.X, q.X + page.Y)).ToArray());
        }
        return res;
    }

    // y = a + b x (for vertical chains pass points as (y,x))
    public static (double A, double B, double Rms, double MaxRes) LineFit(IList<Point2f> p)
    {
        double n = p.Count, sx = 0, sy = 0, sxx = 0, sxy = 0;
        foreach (var q in p) { sx += q.X; sy += q.Y; sxx += (double)q.X * q.X; sxy += (double)q.X * q.Y; }
        double den = n * sxx - sx * sx, b = den == 0 ? 0 : (n * sxy - sx * sy) / den, a = (sy - b * sx) / n;
        double ss = 0, mx = 0;
        foreach (var q in p) { double r = Math.Abs(q.Y - a - b * q.X); ss += r * r; mx = Math.Max(mx, r); }
        return (a, b, Math.Sqrt(ss / n), mx);
    }
    static Point2f[] Along(Point2f[] p, bool horiz) => horiz ? p : p.Select(q => new Point2f(q.Y, q.X)).ToArray();

    public static List<LineStat> Stats(List<Point2f[]> h, List<Point2f[]> v) =>
        h.Select(p => (p, true)).Concat(v.Select(p => (p, false))).Select(t =>
        {
            var q = Along(t.p, t.Item2);
            var (_, b, rms, mx) = LineFit(q);
            return new LineStat(t.Item2, Math.Atan(b) * 180 / Math.PI, rms, mx, q[^1].X - q[0].X);
        }).ToList();

    // ---- gutter ------------------------------------------------------------------------------------------------
    public static int Gutter(Mat gray)
    {
        using var ink = new Mat();
        Cv2.Threshold(gray, ink, 0, 255, ThresholdTypes.BinaryInv | ThresholdTypes.Otsu);
        int W = gray.Width, H = gray.Height, lo = (int)(0.4 * W), hi = (int)(0.6 * W);
        ink.GetArray(out byte[] m);
        var col = new double[W];
        for (int y = (int)(0.1 * H); y < 0.9 * H; y++) for (int x = lo - 3; x < hi + 3; x++) col[x] += m[y * W + x] > 0 ? 1 : 0;
        int best = W / 2; double bv = double.MaxValue;
        for (int x = lo; x < hi; x++) { double s = 0; for (int d = -2; d <= 2; d++) s += col[x + d]; if (s < bv) { bv = s; best = x; } }
        return best;
    }

    // ---- fitting -----------------------------------------------------------------------------------------------
    // Solve  val_k + sum_j c_j phi_j(al_k, ac_k) = t_line(k)  for c (9) and t (n lines). Returns c and per-line rms.
    static (double[] C, double[] Rms) FitDir(List<(double Al, double Ac, double Val)[]> lines)
    {
        int n = lines.Count, N = lines.Sum(l => l.Length), cols = 9 + n;
        using var A = new Mat(N + 9, cols, MatType.CV_64FC1, Scalar.All(0));
        using var B = new Mat(N + 9, 1, MatType.CV_64FC1, Scalar.All(0));
        var phi = new double[9];
        int r = 0;
        for (int i = 0; i < n; i++)
            foreach (var s in lines[i])
            {
                Phi(s.Al, s.Ac, phi);
                for (int j = 0; j < 9; j++) A.Set(r, j, phi[j]);
                A.Set(r, 9 + i, -1.0);
                B.Set(r, 0, -s.Val);
                r++;
            }
        double ridge = 0.05 * Math.Sqrt(N);
        for (int j = 0; j < 9; j++) A.Set(N + j, j, ridge);
        using var X = new Mat();
        Cv2.Solve(A, B, X, DecompTypes.SVD);
        var c = Enumerable.Range(0, 9).Select(j => X.At<double>(j)).ToArray();
        var rms = new double[n];
        for (int i = 0; i < n; i++)
        {
            double t = X.At<double>(9 + i), ss = 0;
            foreach (var s in lines[i]) { Phi(s.Al, s.Ac, phi); double e = s.Val + phi.Select((p, j) => p * c[j]).Sum() - t; ss += e * e; }
            rms[i] = Math.Sqrt(ss / lines[i].Length);
        }
        return (c, rms);
    }
    static void Phi(double al, double ac, double[] o)
    {
        double pa = 1;
        for (int a = 1; a <= 3; a++) { pa *= al; o[(a - 1) * 3] = pa; o[(a - 1) * 3 + 1] = pa * ac; o[(a - 1) * 3 + 2] = pa * ac * ac; }
    }

    // Fit field f (poly, both directions) to the given lines with one robust refit; returns the lines kept.
    static (List<Point2f[]> H, List<Point2f[]> V) FitRobust(Field f, double alpha, List<Point2f[]> hs, List<Point2f[]> vs)
    {
        var kept = (H: hs, V: vs);
        for (int pass = 0; pass < 2; pass++)
        {
            f.SetRotation(alpha);
            f.Mode = "poly";
            double uLo = 1, uHi = -1, vLo = 1, vHi = -1;
            List<(double, double, double)[]> Prep(List<Point2f[]> ls, bool h) => ls.Select(p => p.Where((_, i) => i % 2 == 0).Select(q =>
            {
                double u = (q.X - f.Cx) / f.Hw, v = (q.Y - f.Cy) / f.Hh;
                uLo = Math.Min(uLo, u); uHi = Math.Max(uHi, u); vLo = Math.Min(vLo, v); vHi = Math.Max(vHi, v);
                return h ? (u, v, (double)q.Y) : (v, u, (double)q.X);
            }).ToArray()).ToList();
            var ph = Prep(kept.H, true); var pv = Prep(kept.V, false);
            double[] rh = [], rv = [];
            if (ph.Count >= 2) { (var c, rh) = FitDir(ph); c.CopyTo(f.Ky, 0); }
            if (pv.Count >= 2) { (var c, rv) = FitDir(pv); c.CopyTo(f.Kx, 0); }
            if (uLo > uHi) (uLo, uHi, vLo, vHi) = (-1.1, 1.1, -1.1, 1.1); // no lines left (leave-one-out of the only line)
            f.ULo = Math.Max(-1.2, uLo - 0.1); f.UHi = Math.Min(1.2, uHi + 0.1); f.VLo = Math.Max(-1.2, vLo - 0.1); f.VHi = Math.Min(1.2, vHi + 0.1);
            if (pass == 1) break;
            var all = rh.Concat(rv).OrderBy(x => x).ToList();
            if (all.Count == 0) break;
            double lim = Math.Max(1.0, 3 * all[all.Count / 2]);
            var nh = kept.H.Where((_, i) => rh.Length == 0 || rh[i] <= lim).ToList();
            var nv = kept.V.Where((_, i) => rv.Length == 0 || rv[i] <= lim).ToList();
            if (nh.Count == kept.H.Count && nv.Count == kept.V.Count) break;
            kept = (nh, nv);
        }
        return kept;
    }

    static double CurlMax(Field f, Rect page, double alpha)
    {
        var rotOnly = new Field { Cx = f.Cx, Cy = f.Cy, Hw = f.Hw, Hh = f.Hh };
        rotOnly.SetRotation(alpha);
        double maxD = 0;
        for (int gy = 0; gy <= 20; gy++) for (int gx = 0; gx <= 20; gx++)
        {
            double x = page.X + page.Width * gx / 20.0, y = page.Y + page.Height * gy / 20.0;
            var (dx, dy) = f.D(x, y); var (rx, ry) = rotOnly.D(x, y);
            maxD = Math.Max(maxD, Math.Max(Math.Abs(dx - rx), Math.Abs(dy - ry)));
        }
        return maxD;
    }

    // Straightness of a raw-traced line after the forward map p' = p + d(p) (no re-detection, no resampling).
    public static LineStat XStat(Field f, Point2f[] p, bool h)
    {
        var q = p.Select(o => { var (dx, dy) = f.D(o.X, o.Y); return new Point2f((float)(o.X + dx), (float)(o.Y + dy)); }).ToArray();
        return Stats(h ? [q] : [], h ? [] : [q])[0];
    }

    public sealed record PageFit(Field F, PageInfo Info, List<Point2f[]> H, List<Point2f[]> V, List<LineStat> Xform, List<LineStat> Loo);

    // Xform = gated raw lines mapped by the final field (in-sample). Loo = each gated line mapped by a field refit
    // without it (held-out; the honest straightness number). For rotate mode alpha is the span-weighted median, so
    // leaving one line out barely moves it; Loo = Xform there.
    public static PageFit FitPage(Mat gray, Rect page, bool poly, bool loo = false)
    {
        var f = new Field { Cx = page.X + page.Width / 2.0, Cy = page.Y + page.Height / 2.0, Hw = page.Width / 2.0, Hh = page.Height / 2.0 };
        var hs = Detect(gray, page, true); var vs = Detect(gray, page, false);
        // dominant rotation: horizontal slope = alpha, vertical dx/dy = -alpha
        var cand = Stats(hs, vs).Select(s => (A: s.Horiz ? s.SlopeDeg : -s.SlopeDeg, W: s.Span)).OrderBy(t => t.A).ToList();
        if (cand.Count == 0) return new(f, new PageInfo(page.X, page.Right, "none", 0, 0, 0, 0, 0), hs, vs, [], []);
        double half = cand.Sum(t => t.W) / 2, acc = 0, alphaDeg = cand[^1].A;
        foreach (var t in cand) { acc += t.W; if (acc >= half) { alphaDeg = t.A; break; } }
        bool Keep(Point2f[] p, bool h) { var (_, b, _, _) = LineFit(Along(p, h)); double a = Math.Atan(b) * 180 / Math.PI; return Math.Abs((h ? a : -a) - alphaDeg) <= 1.5; }
        int n0 = hs.Count + vs.Count;
        hs = hs.Where(p => Keep(p, true)).ToList(); vs = vs.Where(p => Keep(p, false)).ToList();
        int gated = n0 - hs.Count - vs.Count;
        double alpha = alphaDeg * Math.PI / 180;
        f.SetRotation(alpha);
        var kept = (H: hs, V: vs);
        double maxD = 0;
        if (poly)
        {
            kept = FitRobust(f, alpha, hs, vs);
            maxD = CurlMax(f, page, alpha);
            if (maxD > 0.05 * Math.Min(page.Width, page.Height)) { f.SetRotation(alpha); f.Mode = "fallback"; }
        }
        var all = hs.Select(p => (p, true)).Concat(vs.Select(p => (p, false))).ToList();
        var xform = all.Select(t => XStat(f, t.p, t.Item2)).ToList();
        var looS = xform;
        if (f.Mode == "poly" && loo)
            looS = all.Select((t, i) =>
            {
                var g = new Field { Cx = f.Cx, Cy = f.Cy, Hw = f.Hw, Hh = f.Hh };
                FitRobust(g, alpha, hs.Where(p => p != t.p).ToList(), vs.Where(p => p != t.p).ToList());
                if (CurlMax(g, page, alpha) > 0.05 * Math.Min(page.Width, page.Height)) g.SetRotation(alpha);
                return XStat(g, t.p, t.Item2);
            }).ToList();
        int dropped = gated + hs.Count - kept.H.Count + vs.Count - kept.V.Count;
        return new(f, new PageInfo(page.X, page.Right, f.Mode, Math.Round(alphaDeg, 3), kept.H.Count, kept.V.Count, dropped, Math.Round(maxD, 2)), hs, vs, xform, looS);
    }

    // ---- maps --------------------------------------------------------------------------------------------------
    public static List<Rect> Pages(Mat gray)
    {
        int W = gray.Width, H = gray.Height;
        if (W <= 1.1 * H) return [new Rect(0, 0, W, H)];
        int g = Gutter(gray);
        return [new Rect(0, 0, g, H), new Rect(g, 0, W - g, H)];
    }

    // Absolute raw coords for every pixel of the flattened source-scale image (CV_32FC2).
    public static Mat InverseMap(Size sz, List<Rect> pages, List<Field>? fields)
    {
        var data = new Vec2f[sz.Width * sz.Height];
        Parallel.For(0, sz.Height, y =>
        {
            for (int x = 0; x < sz.Width; x++)
            {
                double px = x, py = y;
                if (fields != null)
                {
                    var f = fields[pages.FindLastIndex(p => x >= p.X) is var i and >= 0 ? i : 0];
                    for (int it = 0; it < 6; it++) { var (dx, dy) = f.D(px, py); px = x - dx; py = y - dy; }
                }
                data[y * sz.Width + x] = new Vec2f((float)px, (float)py);
            }
        });
        var m = new Mat(sz.Height, sz.Width, MatType.CV_32FC2);
        m.SetArray(data);
        return m;
    }

    // Resample raw -> target in one LANCZOS4 pass. crop: per-page content boxes (flattened coords), each centred in its cell.
    public static Mat ToTarget(Mat raw, Mat inv, Size dst, List<Rect>? cropBoxes, List<Rect> pages)
    {
        using var map = new Mat();
        if (cropBoxes == null)
        {
            double sx = (double)dst.Width / raw.Width, sy = (double)dst.Height / raw.Height;
            using var M = Mat.FromArray(new double[,] { { sx, 0, 0.5 * sx - 0.5 }, { 0, sy, 0.5 * sy - 0.5 } });
            Cv2.WarpAffine(inv, map, M, dst, InterpolationFlags.Linear, BorderTypes.Replicate);
        }
        else
        {
            map.Create(dst, MatType.CV_32FC2); map.SetTo(new Scalar(-1000, -1000));
            int nCells = pages.Count, cw = dst.Width / nCells, ch = dst.Height;
            for (int i = 0; i < nCells; i++)
            {
                var b = cropBoxes[i];
                double s = Math.Min(cw * 0.96 / b.Width, ch * 0.96 / b.Height);
                int ow = (int)Math.Round(b.Width * s), oh = (int)Math.Round(b.Height * s);
                var o = new Rect(i * cw + (cw - ow) / 2, (ch - oh) / 2, ow, oh);
                // output (X,Y) in o  <-  flattened (b.X + (X - o.X)/s, ...)
                using var M = Mat.FromArray(new double[,] { { s, 0, -s * b.X }, { 0, s, -s * b.Y } });
                using var sub = new Mat(map, o);
                Cv2.WarpAffine(inv, sub, M, o.Size, InterpolationFlags.Linear, BorderTypes.Replicate);
            }
        }
        var outp = new Mat();
        Cv2.Remap(raw, outp, map, new Mat(), InterpolationFlags.Lanczos4, cropBoxes == null ? BorderTypes.Replicate : BorderTypes.Constant, Scalar.All(255));
        return outp;
    }

    public static Rect CropBox(Rect page, List<Point2f[]> lines)
    {
        var pts = lines.SelectMany(p => p).Where(q => q.X >= page.X && q.X < page.Right).ToList();
        if (pts.Count == 0) return page;
        double mx = 0.015 * page.Width, my = 0.015 * page.Height;
        int x0 = (int)Math.Max(page.X, pts.Min(q => q.X) - mx), x1 = (int)Math.Min(page.Right, pts.Max(q => q.X) + mx);
        int y0 = (int)Math.Max(page.Y, pts.Min(q => q.Y) - my), y1 = (int)Math.Min(page.Bottom, pts.Max(q => q.Y) + my);
        var r = new Rect(x0, y0, x1 - x0, y1 - y0);
        return r.Width * r.Height < 0.6 * page.Width * page.Height ? page : r; // guard: borders missed -> no crop
    }
}

// Full per-image analysis at source scale: fields, flattened image and before/after metrics.
sealed class Analysis
{
    public required List<Rect> Pages;
    public required List<Dw.PageFit> Rot, Poly;
    public List<Dw.PageFit>? PolyLoo;
    public List<PageInfo> RotInfo => Rot.Select(r => r.Info).ToList();
    public List<PageInfo> PolyInfo => Poly.Select(r => r.Info).ToList();
    public List<Point2f[]> RawH => Rot.SelectMany(r => r.H).ToList();
    public List<Point2f[]> RawV => Rot.SelectMany(r => r.V).ToList();
    public required Mat InvRot, InvPoly;
    public double FitMs, MapMs;

    // metrics=true adds the (untimed) leave-one-line-out refits.
    public static Analysis Run(Mat raw, bool metrics = false)
    {
        using var gray = new Mat(); Cv2.CvtColor(raw, gray, ColorConversionCodes.BGR2GRAY);
        var sw = Stopwatch.StartNew();
        var pages = Dw.Pages(gray);
        var rot = pages.Select(p => Dw.FitPage(gray, p, false)).ToList();
        var poly = pages.Select(p => Dw.FitPage(gray, p, true)).ToList();
        double fitMs = sw.Elapsed.TotalMilliseconds; sw.Restart();
        var invR = Dw.InverseMap(raw.Size(), pages, rot.Select(r => r.F).ToList());
        var invP = Dw.InverseMap(raw.Size(), pages, poly.Select(r => r.F).ToList());
        double mapMs = sw.Elapsed.TotalMilliseconds / 2;
        return new Analysis
        {
            Pages = pages, Rot = rot, Poly = poly, InvRot = invR, InvPoly = invP, FitMs = fitMs, MapMs = mapMs,
            PolyLoo = metrics ? pages.Select(p => Dw.FitPage(gray, p, true, loo: true)).ToList() : null,
        };
    }

    // Lines re-detected on a flattened source-scale image (no filtering by fit, only the detector + angle gate of FitPage).
    public static (Mat Img, List<Point2f[]> H, List<Point2f[]> V) Redetect(Mat raw, Mat inv, List<Rect> pages)
    {
        var img = new Mat();
        Cv2.Remap(raw, img, inv, new Mat(), InterpolationFlags.Linear, BorderTypes.Replicate);
        using var gray = new Mat(); Cv2.CvtColor(img, gray, ColorConversionCodes.BGR2GRAY);
        var h = new List<Point2f[]>(); var v = new List<Point2f[]>();
        foreach (var p in pages) { var r = Dw.FitPage(gray, p, false); h.AddRange(r.H); v.AddRange(r.V); }
        return (img, h, v);
    }
}

static class Modes
{
    static readonly JsonSerializerOptions Json = new() { WriteIndented = true, NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals };
    static readonly string[] Variants = ["identity", "deskew", "dewarp", "dewarp+crop"];

    static Mat Load(string path) => Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);

    // Raw = gated raw-traced borders. Deskew / DewarpIn = the same points through the forward field (in-sample).
    // DewarpLoo = each line through a field refit without it (held-out; the headline number). Redetect = borders re-traced
    // on the flattened image (detector-biased: SpanRatio vs ShiftCtl, the span kept by a pure 0.5 px shift of raw).
    record Geo(string Id, int W, int H, List<PageInfo> Deskew, List<PageInfo> Dewarp, Metrics Raw, Metrics Deskew_, Metrics DewarpIn, Metrics DewarpLoo,
        int WorseLines, Metrics Redetect, double SpanRatio, double ShiftCtl, double FitMs, double MapMs, double RemapMs, string Flag);

    static double Span((List<Point2f[]> H, List<Point2f[]> V) l) => Dw.Stats(l.H, l.V).Sum(s => s.Span);
    static Geo Measure(string id, Mat raw, Analysis a, double remapMs, out (Mat Img, List<Point2f[]> H, List<Point2f[]> V) dew)
    {
        var rawS = Dw.Stats(a.RawH, a.RawV);
        var mRaw = Metrics.Of(rawS);
        var looS = a.PolyLoo!.SelectMany(p => p.Loo).ToList();
        var mLoo = Metrics.Of(looS);
        // a line is "worse" if its held-out bow grew by > 0.5 source px (~3 archival px) or its tilt by > 0.2 deg
        int worse = rawS.Zip(looS).Count(t => t.Second.MaxRes > t.First.MaxRes + 0.5 || Math.Abs(t.Second.SlopeDeg) > Math.Abs(t.First.SlopeDeg) + 0.2);
        dew = Analysis.Redetect(raw, a.InvPoly, a.Pages);
        using var idm = Dw.InverseMap(raw.Size(), a.Pages, null);
        using var sh = new Mat(); Cv2.Add(idm, new Scalar(0.5, 0.5), sh);
        var ctl = Analysis.Redetect(raw, sh, a.Pages); ctl.Img.Dispose();
        double rawSpan = Span((a.RawH, a.RawV)), ratio = rawSpan == 0 ? 0 : Span((dew.H, dew.V)) / rawSpan, ctlR = rawSpan == 0 ? 0 : Span((ctl.H, ctl.V)) / rawSpan;
        string flag = rawS.Count == 0 ? "no-lines"
            : (mLoo.Rms > mRaw.Rms + 0.1 || mLoo.SkewDeg > mRaw.SkewDeg + 0.1 || mLoo.MaxRes > mRaw.MaxRes + 0.3) ? "WORSE"
            : ratio < ctlR - 0.2 ? "LOST" : "ok";
        return new Geo(id, raw.Width, raw.Height, a.RotInfo, a.PolyInfo, mRaw, Metrics.Of(a.Rot.SelectMany(p => p.Xform).ToList()),
            Metrics.Of(a.Poly.SelectMany(p => p.Xform).ToList()), mLoo, worse, Metrics.Of(Dw.Stats(dew.H, dew.V)), Math.Round(ratio, 2), Math.Round(ctlR, 2),
            Math.Round(a.FitMs, 1), Math.Round(a.MapMs, 1), Math.Round(remapMs, 1), flag);
    }

    public static int Cand(Dictionary<string, string> opt)
    {
        string inDir = Path.GetFullPath(opt["inputs"]), outDir = Path.GetFullPath(opt["out"]);
        int runs = int.Parse(opt["runs"]);
        using var targets = JsonDocument.Parse(File.ReadAllText(Path.Combine(inDir, "targets.json")));
        Console.WriteLine($"OpenCV {Cv2.GetVersionString()} threads={Cv2.GetNumThreads()}");
        var timing = Variants.ToDictionary(v => v, _ => new Dictionary<string, double>());
        foreach (var v in Variants) Directory.CreateDirectory(Path.Combine(outDir, v));
        var geos = new List<Geo>();
        foreach (var t in targets.RootElement.EnumerateArray())
        {
            string id = t.GetProperty("Id").GetString()!;
            var dst = new Size(t.GetProperty("DstW").GetInt32(), t.GetProperty("DstH").GetInt32());
            using var raw = Cv2.ImRead(Path.Combine(inDir, id + ".png"), ImreadModes.Color);
            var vt = Variants.ToDictionary(v => v, _ => new List<double>());
            Mat?[] last = new Mat?[Variants.Length];
            Analysis? an = null;
            for (int r = 0; r <= runs; r++) // r=0 warm-up
            {
                for (int vi = 0; vi < Variants.Length; vi++)
                {
                    last[vi]?.Dispose();
                    var sw = Stopwatch.StartNew();
                    string v = Variants[vi];
                    if (v == "identity")
                    {
                        using var inv = Dw.InverseMap(raw.Size(), [new Rect(0, 0, raw.Width, raw.Height)], null);
                        last[vi] = Dw.ToTarget(raw, inv, dst, null, null!);
                    }
                    else
                    {
                        // every variant pays its own analysis, so its timing is end to end
                        var a = Analysis.Run(raw);
                        if (v == "deskew") last[vi] = Dw.ToTarget(raw, a.InvRot, dst, null, a.Pages);
                        else if (v == "dewarp") last[vi] = Dw.ToTarget(raw, a.InvPoly, dst, null, a.Pages);
                        else
                        {
                            var (img, h, vv) = Analysis.Redetect(raw, a.InvPoly, a.Pages);
                            img.Dispose();
                            var boxes = a.Pages.Select(p => Dw.CropBox(p, h.Concat(vv).ToList())).ToList();
                            last[vi] = Dw.ToTarget(raw, a.InvPoly, dst, boxes, a.Pages);
                        }
                        if (an == null) an = a; else { a.InvRot.Dispose(); a.InvPoly.Dispose(); }
                    }
                    if (r > 0) vt[v].Add(sw.Elapsed.TotalMilliseconds);
                }
            }
            for (int vi = 0; vi < Variants.Length; vi++)
            {
                var v = Variants[vi]; var l = vt[v].OrderBy(x => x).ToList();
                timing[v][id] = Math.Round(l[l.Count / 2], 1);
                if (last[vi]!.Size() != dst) throw new InvalidOperationException($"{v}/{id} size {last[vi]!.Size()} != {dst}");
                Cv2.ImWrite(Path.Combine(outDir, v, id + ".png"), last[vi]!, [new ImageEncodingParam(ImwriteFlags.PngCompression, 1)]);
                last[vi]!.Dispose();
            }
            var g = Measure(id, raw, Analysis.Run(raw, metrics: true), timing["dewarp"][id], out var dew); dew.Img.Dispose();
            geos.Add(g);
            Console.WriteLine($"{id,-9} {raw.Width}x{raw.Height} pages={an!.Pages.Count} {string.Join(" | ", g.Dewarp.Select(p => $"{p.Mode} a={p.AngleDeg:F2} H{p.LinesH} V{p.LinesV} drop{p.Dropped} maxD={p.MaxDisp:F1}"))}" +
                $"  skew {g.Raw.SkewDeg:F2}->{g.Deskew_.SkewDeg:F2}->{g.DewarpLoo.SkewDeg:F2} deg  rms {g.Raw.Rms:F2}->{g.Deskew_.Rms:F2}->{g.DewarpLoo.Rms:F2} px  " +
                $"ms id={timing["identity"][id]} desk={timing["deskew"][id]} dew={timing["dewarp"][id]} crop={timing["dewarp+crop"][id]} {g.Flag}");
        }
        foreach (var v in Variants) File.WriteAllText(Path.Combine(outDir, v, "timing.json"), JsonSerializer.Serialize(timing[v], Json));
        File.WriteAllText(Path.Combine(outDir, "geom.json"), JsonSerializer.Serialize(geos, Json));
        Summary(geos);
        return 0;
    }

    public static int Geom(Dictionary<string, string> opt)
    {
        string src = opt["src"], outDir = Path.GetFullPath(opt["out"]), ov = Path.Combine(outDir, "overlay");
        Directory.CreateDirectory(ov);
        var geos = new List<Geo>();
        foreach (var path in Directory.GetFiles(src, "*.jpg").Order())
        {
            string id = Path.GetFileNameWithoutExtension(path);
            using var raw = Load(path);
            var a = Analysis.Run(raw, metrics: true);
            // remap cost to the archival target (same fit rule as SrJudge prep)
            int pages = raw.Width > 1.1 * raw.Height ? 2 : 1;
            double f = Math.Min(3508.0 / raw.Height, 2480.0 * pages / raw.Width);
            var sw = Stopwatch.StartNew();
            using (var t = Dw.ToTarget(raw, a.InvPoly, new Size((int)Math.Round(raw.Width * f), (int)Math.Round(raw.Height * f)), null, a.Pages)) { }
            double remapMs = sw.Elapsed.TotalMilliseconds;
            var g = Measure(id, raw, a, remapMs, out var dew);
            geos.Add(g);
            Overlay(raw, a.RawH, a.RawV, a.Pages, Path.Combine(ov, id + "_raw.jpg"), a.InvPoly);
            Overlay(dew.Img, dew.H, dew.V, a.Pages, Path.Combine(ov, id + "_dew.jpg"), null);
            Cv2.ImWrite(Path.Combine(ov, id + "_rawplain.jpg"), raw, [new ImageEncodingParam(ImwriteFlags.JpegQuality, 92)]);
            Cv2.ImWrite(Path.Combine(ov, id + "_dew_plain.jpg"), dew.Img, [new ImageEncodingParam(ImwriteFlags.JpegQuality, 92)]);
            dew.Img.Dispose(); a.InvPoly.Dispose(); a.InvRot.Dispose();
            Console.WriteLine($"{id} {raw.Width}x{raw.Height} {string.Join(" | ", g.Dewarp.Select(p => $"{p.Mode} a={p.AngleDeg:F2} H{p.LinesH} V{p.LinesV} maxD={p.MaxDisp:F1}"))}" +
                $"  skew {g.Raw.SkewDeg:F2}->{g.Deskew_.SkewDeg:F2}->{g.DewarpLoo.SkewDeg:F2}  rms {g.Raw.Rms:F2}->{g.Deskew_.Rms:F2}->{g.DewarpLoo.Rms:F2}  maxres {g.Raw.MaxRes:F2}->{g.DewarpLoo.MaxRes:F2} worseLines {g.WorseLines}/{g.Raw.NH + g.Raw.NV} span {g.SpanRatio:F2} (ctl {g.ShiftCtl:F2})  fit {g.FitMs:F0} map {g.MapMs:F0} remap {remapMs:F0} ms {g.Flag}");
        }
        File.WriteAllText(Path.Combine(outDir, "geom.json"), JsonSerializer.Serialize(geos, Json));
        File.WriteAllText(Path.Combine(outDir, "geom.html"), Html(geos), Encoding.UTF8);
        Summary(geos);
        return 0;
    }

    static void Summary(List<Geo> gs)
    {
        var l = gs.Where(g => g.Raw.NH + g.Raw.NV > 0).ToList();
        double M(Func<Geo, double> f) => l.Average(f);
        double Med(IEnumerable<double> xs) { var o = xs.OrderBy(x => x).ToList(); return o[o.Count / 2]; }
        var curl = gs.SelectMany(g => g.Dewarp.Select(p => p.MaxDisp)).ToList();
        Console.WriteLine($"SUMMARY pages={gs.Count} withLines={l.Count} skew {M(g => g.Raw.SkewDeg):F3}->{M(g => g.Deskew_.SkewDeg):F3}->{M(g => g.DewarpLoo.SkewDeg):F3} (in {M(g => g.DewarpIn.SkewDeg):F3}) deg | " +
            $"bow rms {M(g => g.Raw.Rms):F3}->{M(g => g.Deskew_.Rms):F3}->{M(g => g.DewarpLoo.Rms):F3} (in {M(g => g.DewarpIn.Rms):F3}) | maxres {M(g => g.Raw.MaxRes):F3}->{M(g => g.Deskew_.MaxRes):F3}->{M(g => g.DewarpLoo.MaxRes):F3} | " +
            $"p90maxres {M(g => g.Raw.P90MaxRes):F2}->{M(g => g.DewarpLoo.P90MaxRes):F2} | worseLines {l.Sum(g => g.WorseLines)}/{l.Sum(g => g.Raw.NH + g.Raw.NV)} | curl max med {Med(curl):F1} max {curl.Max():F1} px | " +
            $"fit+map med {Med(gs.Select(g => g.FitMs + g.MapMs)):F0} ms, remap med {Med(gs.Select(g => g.RemapMs)):F0} ms | flags {string.Join(",", gs.GroupBy(g => g.Flag).Select(g => g.Key + "=" + g.Count()))}");
    }

    // 2x nearest; red = horizontal chains, blue = vertical, green = their straight-line fit; grey grid = where the
    // dewarp samples from (drawn on raw only).
    static void Overlay(Mat img, List<Point2f[]> h, List<Point2f[]> v, List<Rect> pages, string path, Mat? inv)
    {
        using var o = new Mat();
        Cv2.Resize(img, o, new Size(), 2, 2, InterpolationFlags.Nearest);
        if (inv != null)
        {
            inv.GetArray(out Vec2f[] m);
            int W = img.Width;
            for (int y = 40; y < img.Height; y += 80) for (int x = 0; x + 4 < W; x += 4)
                Cv2.Line(o, P(m[y * W + x]), P(m[y * W + x + 4]), new Scalar(0, 170, 255), 1, LineTypes.AntiAlias);
            for (int x = 40; x < W; x += 80) for (int y = 0; y + 4 < img.Height; y += 4)
                Cv2.Line(o, P(m[y * W + x]), P(m[(y + 4) * W + x]), new Scalar(0, 170, 255), 1, LineTypes.AntiAlias);
        }
        foreach (var (ls, horiz) in new[] { (h, true), (v, false) })
            foreach (var p in ls)
            {
                Cv2.Polylines(o, [p.Select(q => new Point(q.X * 2, q.Y * 2)).ToArray()], false, horiz ? new Scalar(0, 0, 255) : new Scalar(255, 0, 0), 2);
                var q2 = horiz ? p : p.Select(q => new Point2f(q.Y, q.X)).ToArray();
                var (A, B, _, _) = Dw.LineFit(q2);
                Point2f s = new(q2[0].X, (float)(A + B * q2[0].X)), e = new(q2[^1].X, (float)(A + B * q2[^1].X));
                if (!horiz) { s = new(s.Y, s.X); e = new(e.Y, e.X); }
                Cv2.Line(o, new Point(s.X * 2, s.Y * 2), new Point(e.X * 2, e.Y * 2), new Scalar(0, 200, 0), 1);
            }
        foreach (var p in pages.Skip(1)) Cv2.Line(o, new Point(p.X * 2, 0), new Point(p.X * 2, o.Height), new Scalar(255, 0, 255), 1);
        Cv2.ImWrite(path, o, [new ImageEncodingParam(ImwriteFlags.JpegQuality, 88)]);
        static Point P(Vec2f v) => new((int)(v.Item0 * 2), (int)(v.Item1 * 2));
    }

    static string Html(List<Geo> gs)
    {
        var sb = new StringBuilder();
        sb.Append("""
<!DOCTYPE html><html><head><meta charset="utf-8"><title>004a dewarp-classical: geometry, all HR pages</title><style>
body{font:13px system-ui;margin:12px;background:#222;color:#ddd}table{border-collapse:collapse}td,th{border:1px solid #555;padding:2px 6px;text-align:right}
th{background:#333}.WORSE{background:#622}.no-lines{background:#553}.pg{margin:18px 0;border-top:1px solid #555;padding-top:8px}
.pane{display:inline-block;vertical-align:top;margin-right:8px}.pane img{width:var(--w,620px);image-rendering:pixelated;cursor:crosshair}
a{color:#8cf}
</style></head><body>
<h2>004a dewarp-classical — geometry on every HR page</h2>
<p>Left: raw with traced borders (red = horizontal, blue = vertical, green = straight fit, orange grid = where dewarp samples from, magenta = gutter split).
Right: flattened (source scale), borders re-traced. <b>Hover the right image</b> to flip to the plain flattened page; hover left to see plain raw.
Metrics are span-weighted over the raw-traced borders mapped through the field: skew = |angle| from axis (deg), rms / maxres = deviation from a straight line (source px; x6-7 at archival).
Dewarp numbers are held-out: each border is mapped by a field fitted without it. Flag WORSE = held-out rms +0.1 px, skew +0.1 deg or maxres +0.3 px vs raw; LOST = re-traced border length 0.2 below the 0.5 px-shift control. OCR side-by-side: <a href="score/viewer.html">score/viewer.html</a>.
Width <input type=range min=300 max=1600 value=620 oninput="document.body.style.setProperty('--w',this.value+'px')"></p>
<table><tr><th>page</th><th>size</th><th>mode</th><th>angle°</th><th>lines H+V</th><th>skew° raw→deskew→dewarp</th><th>bow rms px raw→deskew→dewarp (in-sample)</th><th>maxres px raw→dewarp</th><th>worse lines</th><th>re-trace span (0.5px ctl)</th><th>curl max px</th><th>fit+map ms</th><th>remap→archival ms</th><th>flag</th></tr>
""");
        string F(double x) => double.IsNaN(x) ? "-" : x.ToString("F2");
        foreach (var g in gs)
            sb.Append($"<tr class='{g.Flag}'><td><a href='#p{g.Id}'>{g.Id}</a></td><td>{g.W}x{g.H}</td><td>{string.Join("/", g.Dewarp.Select(p => p.Mode))}</td><td>{string.Join("/", g.Dewarp.Select(p => p.AngleDeg.ToString("F2")))}</td>" +
                $"<td>{g.Raw.NH}+{g.Raw.NV}</td><td>{F(g.Raw.SkewDeg)} → {F(g.Deskew_.SkewDeg)} → {F(g.DewarpLoo.SkewDeg)}</td>" +
                $"<td>{F(g.Raw.Rms)} → {F(g.Deskew_.Rms)} → {F(g.DewarpLoo.Rms)} ({F(g.DewarpIn.Rms)})</td><td>{F(g.Raw.MaxRes)} → {F(g.DewarpLoo.MaxRes)}</td><td>{g.WorseLines}</td><td>{g.SpanRatio:F2} ({g.ShiftCtl:F2})</td><td>{string.Join("/", g.Dewarp.Select(p => p.MaxDisp.ToString("F1")))}</td>" +
                $"<td>{g.FitMs + g.MapMs:F0}</td><td>{g.RemapMs:F0}</td><td>{g.Flag}</td></tr>");
        sb.Append("</table>");
        foreach (var g in gs)
            sb.Append($"<div class=pg id='p{g.Id}'><b>{g.Id}</b> {g.Flag} — skew {F(g.Raw.SkewDeg)}→{F(g.DewarpLoo.SkewDeg)}°, bow rms {F(g.Raw.Rms)}→{F(g.DewarpLoo.Rms)} px (held-out)<br>" +
                $"<div class=pane><img src='overlay/{g.Id}_raw.jpg' onmouseover=\"this.dataset.o=this.src;this.src='overlay/{g.Id}_rawplain.jpg'\" onmouseout=\"this.src=this.dataset.o\"></div>" +
                $"<div class=pane><img src='overlay/{g.Id}_dew.jpg' onmouseover=\"this.dataset.o=this.src;this.src='overlay/{g.Id}_dew_plain.jpg'\" onmouseout=\"this.src=this.dataset.o\"></div></div>");
        sb.Append("</body></html>");
        return sb.ToString();
    }

    // Text-line angle from OCR boxes (independent of the border detector). Long lines only (w >= 4h).
    public static int TextSkew(Dictionary<string, string> opt, List<string> pos)
    {
        var rows = new List<object>();
        foreach (var (name, dir) in pos.Select(p => p.Split('=', 2)).Select(a => (a[0], a[1])))
        {
            var all = new List<(double A, double W)>();
            foreach (var f in Directory.GetFiles(dir, "HR_*.v6m.ocr.json").Order())
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(f));
                var ls = new List<(double A, double W)>();
                foreach (var l in doc.RootElement.GetProperty("Lines").EnumerateArray())
                {
                    var b = l.GetProperty("Box").EnumerateArray().Select(p => (X: p[0].GetDouble(), Y: p[1].GetDouble())).ToArray();
                    double w = double.Hypot(b[1].X - b[0].X, b[1].Y - b[0].Y), h = double.Hypot(b[3].X - b[0].X, b[3].Y - b[0].Y);
                    double ang = Math.Atan2(b[1].Y - b[0].Y, b[1].X - b[0].X) * 180 / Math.PI;
                    if (w >= 4 * h && Math.Abs(ang) < 15) ls.Add((ang, w));
                }
                all.AddRange(ls);
                string id = Path.GetFileName(f).Split('.')[0];
                rows.Add(new { name, id, n = ls.Count, meanAbs = Wm(ls, x => Math.Abs(x)), std = Std(ls) });
            }
            rows.Add(new { name, id = "ALL", n = all.Count, meanAbs = Wm(all, x => Math.Abs(x)), std = Std(all) });
            Console.WriteLine($"{name,-12} lines={all.Count} mean|angle|={Wm(all, x => Math.Abs(x)):F3} deg  std={Std(all):F3}");
        }
        File.WriteAllText(opt["out"], JsonSerializer.Serialize(rows, Json));
        return 0;
        static double Wm(List<(double A, double W)> l, Func<double, double> f) => l.Count == 0 ? double.NaN : Math.Round(l.Sum(t => f(t.A) * t.W) / l.Sum(t => t.W), 3);
        static double Std(List<(double A, double W)> l) { if (l.Count == 0) return double.NaN; double m = Wm(l, x => x); return Math.Round(Math.Sqrt(l.Sum(t => (t.A - m) * (t.A - m) * t.W) / l.Sum(t => t.W)), 3); }
    }

    // Synthetic check: draw a straight grid of panel borders, warp it with a known gutter-curl + rotation, dewarp, and
    // require skew < 0.2 deg and half the bow rms on the re-traced borders.
    public static int Dbg(List<string> files)
    {
        foreach (var f in files)
        {
            using var raw = Load(f);
            var a = Analysis.Run(raw);
            using var id = Dw.InverseMap(raw.Size(), a.Pages, null);
            using var shift = new Mat(); Cv2.Add(id, new Scalar(0.5, 0.5), shift);
            foreach (var (n, inv) in new[] { ("identity", id), ("shift.5", shift), ("deskew", a.InvRot), ("dewarp", a.InvPoly) })
            {
                var r = Analysis.Redetect(raw, inv, a.Pages);
                Cv2.ImWrite(Path.Combine(Path.GetTempPath(), $"dbg_{Path.GetFileNameWithoutExtension(f)}_{n}.png"), r.Img);
                Console.WriteLine($"  inv(0,0)={inv.At<Vec2f>(0, 0).Item0:F2},{inv.At<Vec2f>(0, 0).Item1:F2} inv(mid)={inv.At<Vec2f>(raw.Height / 2, raw.Width / 2).Item0:F2},{inv.At<Vec2f>(raw.Height / 2, raw.Width / 2).Item1:F2} rot={string.Join(",", a.RotInfo.Select(i => i.AngleDeg))}");
                Console.WriteLine($"{Path.GetFileName(f)} {n,-8} span {Span((r.H, r.V)):F0} vs raw {Span((a.RawH, a.RawV)):F0}  {Metrics.Of(Dw.Stats(r.H, r.V))}");
            }
        }
        return 0;
    }

    public static int SelfTest()
    {
        using var flat = new Mat(550, 390, MatType.CV_8UC3, Scalar.All(235));
        foreach (int y in new[] { 30, 190, 350, 520 }) Cv2.Line(flat, new Point(20, y), new Point(370, y), Scalar.All(20), 2);
        foreach (int x in new[] { 20, 200, 370 }) Cv2.Line(flat, new Point(x, 30), new Point(x, 520), Scalar.All(20), 2);
        using var mx = new Mat(550, 390, MatType.CV_32FC1); using var my = new Mat(550, 390, MatType.CV_32FC1);
        double a = 1.2 * Math.PI / 180;
        for (int y = 0; y < 550; y++) for (int x = 0; x < 390; x++)
        {
            double u = x / 390.0; // curl near the right edge (gutter): pixels pulled down and squeezed
            mx.Set(y, x, (float)(x + a * (y - 275) - 6 * Math.Pow(u, 3)));
            my.Set(y, x, (float)(y - a * (x - 195) - 9 * Math.Pow(u, 4) * (y - 275) / 275.0 - 5 * Math.Pow(u, 3)));
        }
        using var warped = new Mat();
        Cv2.Remap(flat, warped, mx, my, InterpolationFlags.Linear, BorderTypes.Replicate);
        var an = Analysis.Run(warped);
        var before = Metrics.Of(Dw.Stats(an.RawH, an.RawV));
        var (img, h, v) = Analysis.Redetect(warped, an.InvPoly, an.Pages);
        var after = Metrics.Of(Dw.Stats(h, v));
        Console.WriteLine($"selftest before {before}\nselftest after  {after}\n{an.PolyInfo[0]}");
        bool ok = before.NH + before.NV == 7 && after.NH + after.NV == 7 && after.SkewDeg < 0.2 && after.Rms < before.Rms * 0.5; // maxres stays ~0.8 px: the synthetic curl has a u^4 term, the model is cubic
        Console.WriteLine(ok ? "SELFTEST PASS" : "SELFTEST FAIL");
        return ok ? 0 : 1;
    }
}
