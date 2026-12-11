# Spike 003b: export official SPAN (hongyuanyu/SPAN, Apache-2.0) .pth to a fixed-shape ONNX for ORT DirectML.
# Usage: python -I export_span.py <span_repo> <ckpt.pth> <scale> <tile> <out.onnx>
# Input: 1x3xTILExTILE RGB float in [0,1]; output 1x3x(T*s)x(T*s), roughly [0,1] (the net does not undo mean/range).
import sys, types, importlib.util, torch, numpy as np
repo, ckpt, scale, tile, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
reg = types.ModuleType("basicsr.utils.registry")  # stub: avoid importing all of basicsr
reg.ARCH_REGISTRY = types.SimpleNamespace(register=lambda: (lambda c: c))
for n in ["basicsr", "basicsr.utils"]: sys.modules[n] = types.ModuleType(n)
sys.modules["basicsr.utils.registry"] = reg
spec = importlib.util.spec_from_file_location("span_arch", f"{repo}/basicsr/archs/span_arch.py")
arch = importlib.util.module_from_spec(spec); spec.loader.exec_module(arch)
sd = torch.load(ckpt, map_location="cpu", weights_only=True)
sd = sd.get("params_ema", sd.get("params", sd))
m = arch.SPAN(3, 3, upscale=scale, feature_channels=48)
missing, unexpected = m.load_state_dict(sd, strict=False)
print("missing", missing, "unexpected", unexpected)
m.eval()
torch.manual_seed(0)  # smooth image-like input: uniform noise drives activations to +-500 and fp32 noise dominates parity
x = torch.nn.functional.interpolate(torch.rand(1, 3, tile // 8, tile // 8), size=tile, mode="bilinear")
with torch.no_grad():
    ref = m(x)  # original code: inplace SiLU also rewrites the returned out1 (used as out_b5_2), the tracer misses that
def spab_forward(self, x):  # same maths, inplace-free, returns the activated out1 like the original does at run time
    a1 = F.silu(self.c1_r(x)); a2 = F.silu(self.c2_r(a1)); o3 = self.c3_r(a2)
    att = torch.sigmoid(o3) - 0.5
    return (o3 + x) * att, a1, att
F = torch.nn.functional
arch.SPAB.forward = spab_forward
with torch.no_grad():
    print("patched vs original torch max|diff|", float((m(x) - ref).abs().max()))
    torch.onnx.export(m, (x,), out, input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
import onnxruntime as ort
y = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
print("out", y.shape, "torch vs ort max|diff|", float(np.abs(y - ref.numpy()).max()))
