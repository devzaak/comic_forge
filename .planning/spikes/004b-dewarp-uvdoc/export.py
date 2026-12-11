# Spike 004b: export UVDoc (github.com/tanguymagne/UVDoc, MIT, weights model/best_model.pkl in the same repo) to ONNX.
# Only the 2D grid head is exported: input 1x3x712x488 RGB float [0,1], output 1x2x45x31 sampling positions in [-1,1]
# (x, y; grid_sample align_corners=True convention). The upsample + resample are NOT in the graph (spike 001: one
# op DirectML lacks silently moves work to CPU); the C# app does them in OpenCV.
#   python -I export.py <UVDoc repo dir> <out.onnx>
import sys, hashlib
import numpy as np
import torch

repo, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
from model import UVDocnet  # noqa: E402

ckpt = torch.load(f"{repo}/model/best_model.pkl", map_location="cpu", weights_only=True)
net = UVDocnet(num_filter=32, kernel_size=5)
net.load_state_dict(ckpt["model_state"])
net.eval()


class Grid2D(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[0]


g = Grid2D(net).eval()
x = torch.from_numpy(np.random.default_rng(1234).random((1, 3, 712, 488), dtype=np.float32))
torch.onnx.export(g, (x,), out, input_names=["img"], output_names=["grid2d"], opset_version=17, dynamo=False)

import onnx, onnxruntime as ort  # noqa: E402
m = onnx.load(out)
onnx.checker.check_model(m)
ops = sorted({n.op_type for n in m.graph.node})
with torch.no_grad():
    ref = g(x).numpy()
got = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"img": x.numpy()})[0]
print("ops:", ops)
print("out shape", got.shape, "max|torch-ort|", float(np.abs(ref - got).max()), "range", float(got.min()), float(got.max()))
print("params", sum(p.numel() for p in net.parameters()), "bytes", len(open(out, "rb").read()))
print("sha256", hashlib.sha256(open(out, "rb").read()).hexdigest())
