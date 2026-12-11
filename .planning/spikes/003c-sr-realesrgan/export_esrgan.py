# Spike 003c: export official Real-ESRGAN (xinntao/Real-ESRGAN, BSD-3-Clause) RRDBNet .pth to a fixed-shape ONNX for ORT DirectML.
# Uses BasicSR's own rrdbnet_arch.py (Apache-2.0) verbatim, with registry/arch_util stubbed so basicsr need not be installed.
# Usage: python -I export_esrgan.py <basicsr_repo> <ckpt.pth> <num_block> <tile> <out.onnx> <natural.png>
# Input: 1x3xTILExTILE RGB float in [0,1]; output 1x3x(4T)x(4T), nominally [0,1] (Real-ESRGAN clamps after the net).
import sys, types, importlib.util, torch, numpy as np
from PIL import Image
repo, ckpt, nb, tile, out, nat = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
for n in ["basicsr", "basicsr.utils", "basicsr.archs"]: sys.modules[n] = types.ModuleType(n)
reg = types.ModuleType("basicsr.utils.registry"); reg.ARCH_REGISTRY = types.SimpleNamespace(register=lambda: (lambda c: c))
sys.modules["basicsr.utils.registry"] = reg
au = types.ModuleType("basicsr.archs.arch_util")  # only the 3 helpers rrdbnet_arch imports
au.default_init_weights = lambda *a, **k: None
au.make_layer = lambda blk, n, **kw: torch.nn.Sequential(*[blk(**kw) for _ in range(n)])
au.pixel_unshuffle = lambda x, scale: torch.nn.functional.pixel_unshuffle(x, scale)
sys.modules["basicsr.archs.arch_util"] = au
spec = importlib.util.spec_from_file_location("basicsr.archs.rrdbnet_arch", f"{repo}/basicsr/archs/rrdbnet_arch.py")
arch = importlib.util.module_from_spec(spec); spec.loader.exec_module(arch)
sd = torch.load(ckpt, map_location="cpu", weights_only=True)
sd = sd.get("params_ema", sd.get("params", sd))
m = arch.RRDBNet(3, 3, scale=4, num_feat=64, num_block=nb, num_grow_ch=32)
m.load_state_dict(sd, strict=True)
m.eval()
# parity on a natural image crop (per 003b: noise input is out-of-distribution and fp32 noise dominates)
img = np.asarray(Image.open(nat).convert("RGB"), dtype=np.float32) / 255
x = torch.from_numpy(img[:tile, :tile].transpose(2, 0, 1).copy())[None]
assert x.shape == (1, 3, tile, tile), x.shape
with torch.no_grad():
    ref = m(x)
    torch.onnx.export(m, (x,), out, input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)
    # dynamic-shape twin (<out>_dyn.onnx): CPU whole-image reference for the seam test only
    torch.onnx.export(m, (x,), out.replace(".onnx", "_dyn.onnx"), input_names=["input"], output_names=["output"], opset_version=17,
                      dynamo=False, dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "H", 3: "W"}})
import onnxruntime as ort
y = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
r = ref.numpy()
print(f"out {y.shape} torch range [{r.min():.3f},{r.max():.3f}] torch vs ort max|diff| {float(np.abs(y - r).max()):.2e}")
