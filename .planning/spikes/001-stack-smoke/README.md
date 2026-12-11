---
spike: "001"
idea: fidelity-sr-dewarp
name: stack-smoke
type: standard
validates: "Given net11 + OpenCvSharp5 win-x64 + ORT DirectML, when a console app loads an image and runs a tiny ONNX model, then it runs on GPU with CPU fallback"
verdict: VALIDATED
related: ["002-ocr-judge", "003b-sr-span", "003c-sr-realesrgan", "004b-dewarp-uvdoc"]
tags: [stack, onnx, directml]
---

# Spike 001: stack-smoke

## What This Validates
A net11.0 console app on Windows x64 can:
1. decode real Croatian scan pages with OpenCvSharp5 (win-x64 native runtime),
2. run an ONNX model through Microsoft.ML.OnnxRuntime on the DirectML EP (RTX 4080 Laptop), then on CPU,
3. report which EP actually ran each node, timings, and package versions,
4. fail cleanly from DirectML to CPU.

It also checks whether `Microsoft.ML.OnnxRuntime.DirectML` and the CUDA GPU package can coexist in one app.

## Research
- NuGet (queried 2026-12-11):
  - `OpenCvSharp5` 5.1.0.20261125. There is no `OpenCvSharp5.runtime.win-x64` package. The win-x64 native is `OpenCvSharp5.runtime.win`; it also has `.slim` and `win-arm64` variants.
  - `Microsoft.ML.OnnxRuntime.DirectML` stops at **1.24.4**. The core packages `Microsoft.ML.OnnxRuntime`, `.Gpu` and `.Gpu.Windows` are at **1.32.0**. DirectML appears frozen; Microsoft's successor on NuGet is `Microsoft.Windows.AI.MachineLearning` (2.6.93, Windows ML). That successor is not tested here.
  - `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 depends on `Microsoft.ML.OnnxRuntime.Managed` 1.24.4 and `Microsoft.AI.DirectML` 1.15.4.
- Test model: generated locally, not downloaded (`make_model.py`, onnx 1.23.2, opset 17, fixed seed 1234). It is a 6-layer 3x3 conv stack with 32 channels and a residual, which is SR-shaped compute.
  - `tiny_sr.onnx` adds a cubic `Resize` x2. 155,804 B. SHA-256 `413d72b2803aec74253603be5483934f4ce2fe65bc6295173189eaad9b0510f5`
  - `tiny_conv.onnx` has no Resize. SHA-256 `0b427e12725e579885e16b04fa5cab4de988a30ecbb03eaae2a5357cef4c7cce`
  - License: own work. No third-party weights.

## How to Run
```bash
# model (throwaway venv)
py -3.12 -m venv C:/dev/tmp/comics/_venv && C:/dev/tmp/comics/_venv/Scripts/python -m pip install onnx numpy
C:/dev/tmp/comics/_venv/Scripts/python make_model.py C:/dev/tmp/comics/spikes/001-stack-smoke/tiny_sr.onnx
C:/dev/tmp/comics/_venv/Scripts/python make_model.py C:/dev/tmp/comics/spikes/001-stack-smoke/tiny_conv.onnx noresize
# app (bin/obj go to C:\dev\tmp\comics\spikes\001-stack-smoke\build via Directory.Build.props)
dotnet build -c Release
O=C:/dev/tmp/comics/spikes/001-stack-smoke
C="C:/dev/tmp/comics/Dylan Dog Episode 1/Dylan Dog - ZS 1 - Doktor Ksabaras (1987)/01 Doktor Ksabaras"
$O/build/bin/StackSmoke/Release/net11.0/win-x64/StackSmoke.exe $O/tiny_conv.onnx $O/out_conv "$C/001.jpg" "$C/002.jpg" "$C/049.jpg" "<italian>/03.jpg"
# coexistence probe
cd coexist && dotnet build -c Release [-p:GpuVer=1.24.4] && $O/build/bin/Coexist/Release/net11.0/win-x64/Coexist.exe $O/tiny_conv.onnx
```
Set `DML_DEVICE=<n>` to pick the DXGI adapter. Logs: `C:\dev\tmp\comics\spikes\001-stack-smoke\run{1,2,3}.log`.

## What to Expect
- A header with the versions and the available providers (`DmlExecutionProvider, CPUExecutionProvider`).
- DML adapter probe: only ordinal 0 exists on this machine. Ordinal 99 fails with `887A0002 ... no adapter with the specified ordinal` and is caught, so the app falls back to CPU.
- Per image: size, load ms, first-run ms and steady median/min ms, for DML and then CPU.
- Per-node EP attribution, parsed from an ORT profile of a separate run so profiling does not skew the timings.
- DML vs CPU `max|diff|`, which is about 1.2e-7.

## Investigation Trail
1. **First run with `tiny_sr.onnx`: DML was no faster than CPU.** DML took about 2.0 s on the 350x500 page and CPU about 2.0 s. On the Italian page DML took 28.6 s and CPU 32.9 s. GPU utilisation was only 25-38%.
2. **Root cause, from the per-node profile:** DML does not run the cubic `Resize` op. ORT assigns it to CPU and inserts `MemcpyFromHost`. Measured kernel time:
   - DML session: CPU Resize **1663 ms**, DML convs 172 ms.
   - CPU session: Resize 1962 ms, Conv 221 ms.
   - ORT's CPU cubic Resize is the bottleneck, not the GPU. ORT only warns `Some nodes were not assigned to the preferred execution providers`.
3. **Second run with `tiny_conv.onnx` (Resize removed): DML is 10-19x faster than CPU.** See Results.
4. **Profiling gotcha:** `SessionOptions.EnableProfiling = true` takes the prefix at the moment it is set. Set `ProfileOutputPathPrefix` first. Otherwise the default `onnxruntime_profile__*.json` is written to the CWD, which here was the repo. The 4 stray files were moved to `C:\dev\tmp\comics\spikes\001-stack-smoke\out\leaked\`.
5. **Unicode path:** `Cv2.ImRead("…/ČćŽšĐ test.jpg")` worked with OpenCV 5.1.0, and `ImDecode(File.ReadAllBytes)` also worked. The app uses ImDecode anyway, because it is the safe path for archive entries in memory.
6. **Coexistence:** see Results.

## Results

### Versions
| Component | Version |
|---|---|
| .NET | 11.0.1 x64 (SDK 11.0.101, `global.json`) |
| OpenCvSharp5 / OpenCvSharp5.runtime.win | 5.1.0.20261125 (OpenCV native 5.1.0; managed assembly reports 5.0.0.0) |
| Microsoft.ML.OnnxRuntime.DirectML | 1.24.4 (native 1.24.4, Managed 1.24.4) |
| Microsoft.AI.DirectML | 1.15.4 (transitive) |
| GPU / driver | RTX 4080 Laptop 12 GB, NVIDIA 617.14 (WDDM 32.0.16.1714). Only one DXGI adapter is visible. |

### Timings with `tiny_conv.onnx` (6 conv 3x3, 32 ch; steady = median of runs 2-6)
| Page | Size | Load (ImDecode) | DML first run | DML steady | CPU steady | Speed-up |
|---|---|---|---|---|---|---|
| HR 001.jpg (tiny cover) | 350x500 | 2-3 ms | 234 ms | **2.7 ms** | 52.0 ms | 19x |
| HR 002.jpg | 388x591 | 1.6 ms | 11 ms | **9.6 ms** | 69.1 ms | 7x |
| HR 049.jpg (2-page spread) | 789x535 | 3.3 ms | 86 ms | **12.1 ms** | 124.4 ms | 10x |
| IT 03.jpg | 1131x1623 | 10.3 ms | 67 ms | **33.8 ms** | 557.0 ms | 16x |

- DML session creation took 90-93 ms warm and 697 ms on the very first run after install, including DirectML device init. CPU session creation took 4-7 ms.
- Each new input shape pays a DML first-run cost of 11-234 ms. Pages vary in size, so tile to a fixed shape in 003b/003c to pay that cost once.
- EP attribution with `tiny_conv` and DML: `DmlFusedConv x5, Conv x1, Add x1` all ran on DmlExecutionProvider, and no node ran on CPU.
- Parity: DML vs CPU `max|diff|` was 1.19e-7 on all 4 pages.

### Timings with `tiny_sr.onnx` (cubic Resize inside the graph)
| Page | DML median | CPU median |
|---|---|---|
| 350x500 to 700x1000 | 2001 ms | 2031 ms |
| 789x535 to 1578x1070 | 5762 ms | 6264 ms |
| 1131x1623 to 2262x3246 | 28626 ms | 32870 ms |

### DirectML + CUDA coexistence: they CLASH and cannot share one output folder
- I referenced `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 together with `Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.32.0, and again at the same version 1.24.4.
  - **The build succeeds with no NU warning.** Both packages ship `runtimes/win-x64/native/onnxruntime.dll` and `onnxruntime_providers_shared.dll`.
  - The GPU package's copy wins silently. Its SHA-256 matches the output, `3b46571d…`, and the DML copy is `e7eedec6…`.
  - With mixed versions, NuGet also lifts `Managed` to 1.32.0.
- The result at run time, at both versions:
  - Providers are `TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider`. DML is gone.
  - `AppendExecutionProvider_DML` throws `EntryPointNotFoundException: Unable to find an entry point named 'OrtSessionOptionsAppendExecutionProvider_DML' in DLL 'onnxruntime'`.
- CUDA EP: `Failed to load shared library`. This machine has no CUDA 12 runtime or cuDNN 9 installed, and `onnxruntime_providers_cuda.dll` (195 MB) needs both.
- Implication: ship one ORT native flavour per build, by build-time choice or per-RID/flavour publish. Loading two ORT natives side by side from separate folders with `NativeLibrary.SetDllImportResolver` is untested; avoid it unless needed.

### Surprises
- A single unsupported op silently moves the work to the CPU. Keep resampling in OpenCV, outside ONNX graphs. Check each SR or dewarp model's EP assignment with the profile attribution in this app before timing it. UVDoc uses `grid_sample` and will need that check.
- The DirectML package is stuck at 1.24.4 while ORT core is at 1.32.0. Pin the version, and note the Windows ML successor as a later research item.
- The CUDA path needs a separate CUDA and cuDNN install of several hundred MB. That makes DirectML the practical GPU default for a local app.
