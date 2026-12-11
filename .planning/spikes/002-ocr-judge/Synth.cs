using System.Text;
using OpenCvSharp;
using SkiaSharp;

// Synthetic lettering with exact ground truth: Croatian/Serbian diacritics at controlled cap heights,
// rendered large, INTER_AREA-downscaled, then JPEG q60 to mimic a cheap scan.
static class Synth
{
    public static readonly string[] Lines =
    [
        "ČOVJEK ĆE ŽIVJETI ŠEST DANA",
        "ĐAVO JE UŠAO U KUĆU",
        "POSTAVIĆU TI JEDNO SUŠTINSKO PITANJE",
        "MRŽNJA, LJUBAV I ČAĐ",
        "DŽONA NISU BILI SASVIM DOBRI",
        "SIBIL MOGU DA TE ZOVEM ZAR NE",
        "PERCHÉ È COSÌ CITTÀ",
    ];
    public static readonly int[] CapHeights = [5, 6, 7, 8, 10, 12, 16, 24];

    public static IEnumerable<string> Generate(string dir)
    {
        Directory.CreateDirectory(dir);
        const float font = 64; // Arial cap height ~0.716 em => ~46 px
        using var tf = SKTypeface.FromFamilyName("Arial", SKFontStyle.Bold);
        using var f = new SKFont(tf, font);
        using var paint = new SKPaint { Color = SKColors.Black, IsAntialias = true };
        int w = 1600, lineH = 110, h = lineH * Lines.Length + 80;
        using var bmp = new SKBitmap(w, h);
        using (var c = new SKCanvas(bmp))
        {
            c.Clear(SKColors.White);
            for (int i = 0; i < Lines.Length; i++) c.DrawText(Lines[i], 60, 100 + i * lineH, f, paint);
        }
        using var data = bmp.Encode(SKEncodedImageFormat.Png, 100);
        using var big = Cv2.ImDecode(data.ToArray(), ImreadModes.Color);
        float cap = f.Metrics.CapHeight;
        foreach (int ch in CapHeights)
        {
            using var small = new Mat();
            Cv2.Resize(big, small, new Size(), ch / cap, ch / cap, InterpolationFlags.Area);
            Cv2.ImEncode(".jpg", small, out byte[] jpg, [new ImageEncodingParam(ImwriteFlags.JpegQuality, 60)]);
            string stem = $"SY_cap{ch:D2}";
            File.WriteAllBytes(Path.Combine(dir, stem + ".jpg"), jpg);
            File.WriteAllLines(Path.Combine(dir, stem + ".txt"), Lines, Encoding.UTF8);
            yield return Path.Combine(dir, stem + ".jpg");
        }
    }
}
