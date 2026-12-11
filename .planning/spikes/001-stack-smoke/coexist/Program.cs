using Microsoft.ML.OnnxRuntime;
Console.WriteLine($"ORT native={OrtEnv.Instance().GetVersionString()} managed={typeof(InferenceSession).Assembly.GetName().Version}");
Console.WriteLine($"providers: {string.Join(", ", OrtEnv.Instance().GetAvailableProviders())}");
foreach (var ep in new[] { "DML", "CUDA" })
{
    try
    {
        using var o = new SessionOptions();
        if (ep == "DML") { o.EnableMemoryPattern = false; o.AppendExecutionProvider_DML(0); }
        else o.AppendExecutionProvider_CUDA(0);
        using var s = new InferenceSession(args[0], o);
        Console.WriteLine($"{ep}: session OK");
    }
    catch (Exception e) { Console.WriteLine($"{ep}: {e.GetType().Name}: {e.Message.Split('\n')[0]}"); }
}
