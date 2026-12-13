# Spike 011: ONNX export + ORT DirectML EP attribution for the dense/sparse matchers (Phase 5 prep).
#   python onnx_probe.py [disk|aliked|lightglue|roma1|roma2 ...]  -> OUT/onnx/<name>.onnx + OUT/onnx/probe.json
# Same ORT native as the .NET app pin (onnxruntime-directml 1.24.4). Export on CPU (the GPU run may be busy).
# Per-node EP attribution is parsed from an ORT profile (as in spike 001). Parity = max |ORT CPU - torch| on outputs.
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch

OUT = Path(r"C:\dev\tmp\comics\spikes\011-hybrid-dense-align")
os.environ.setdefault("TORCH_HOME", str(OUT / "models"))
D = OUT / "onnx"; D.mkdir(exist_ok=True)
torch.set_float32_matmul_precision("highest")
H, W = 448, 448  # fixed probe size (multiple of 14 and 16)


def build(name):
    g = torch.Generator().manual_seed(0)
    img = torch.rand(1, 3, H, W, generator=g)
    if name == "disk":
        from lightglue import DISK
        m = DISK().model.eval()  # kornia DISK: unet producing (heatmap, descriptors) channels
        class Net(torch.nn.Module):
            def __init__(s): super().__init__(); s.m = m
            def forward(s, x): return s.m.heatmap_and_dense_descriptors(x)
        return Net().eval(), (img,), ["image"], ["features"]
    if name == "aliked":
        from lightglue import ALIKED
        m = ALIKED(max_num_keypoints=2048, detection_threshold=0.005).eval()
        class Net(torch.nn.Module):  # backbone + score head + dense descriptor head (keypoint sampling in host code)
            def __init__(s): super().__init__(); s.m = m
            def forward(s, x):
                fm, sm = s.m.extract_dense_map(x)
                return fm, sm
        return Net().eval(), (img,), ["image"], ["feature_map", "score_map"]
    if name == "lightglue":
        from lightglue import LightGlue
        lg = LightGlue(features="disk", depth_confidence=-1, width_confidence=-1, filter_threshold=0.1).eval()
        n = 1024
        k0 = torch.rand(1, n, 2, generator=g) * W; k1 = torch.rand(1, n, 2, generator=g) * W
        d0 = torch.nn.functional.normalize(torch.randn(1, n, 128, generator=g), dim=-1)
        d1 = torch.nn.functional.normalize(torch.randn(1, n, 128, generator=g), dim=-1)
        class Net(torch.nn.Module):  # returns the assignment log-score matrix; mutual-NN filtering in host code
            def __init__(s): super().__init__(); s.m = lg
            def forward(s, k0, k1, d0, d1):
                size = torch.tensor([[W, H]], dtype=torch.float32)
                k0n = s.m_norm(k0, size); k1n = s.m_norm(k1, size)
                d0p, d1p = s.m.input_proj(d0), s.m.input_proj(d1)
                e0, e1 = s.m.posenc(k0n), s.m.posenc(k1n)
                for i in range(s.m.conf.n_layers):
                    d0p, d1p = s.m.transformers[i](d0p, d1p, e0, e1)
                return s.m.log_assignment[s.m.conf.n_layers - 1](d0p, d1p)[0]
            @staticmethod
            def m_norm(k, size):
                shift = size / 2; scale = size.max(-1).values / 2
                return (k - shift[:, None]) / scale[:, None, None]
        return Net().eval(), (k0, k1, d0, d1), ["kpts0", "kpts1", "desc0", "desc1"], ["log_assignment"]
    if name == "roma1":
        from romatch import roma_outdoor
        m = roma_outdoor("cpu", coarse_res=H, upsample_res=H)
        m.upsample_preds = False
        class Net(torch.nn.Module):  # one-scale forward at fixed res: finest flow + certainty logits
            def __init__(s): super().__init__(); s.m = m
            def forward(s, a, b):
                c = s.m({"im_A": a, "im_B": b}, batched=True)
                f = c[1]
                return f["flow"], f["certainty"]
        mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]; std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return Net().eval(), ((img - mean) / std, (img.flip(-1) - mean) / std), ["im_A", "im_B"], ["flow", "certainty"]
    if name == "roma2":
        from romav2 import RoMaV2  # RoMaV2 hard-codes CUDA in places: trace it on the GPU
        m = RoMaV2(RoMaV2.Cfg(setting="base")); img = img.cuda()
        class Net(torch.nn.Module):
            def __init__(s): super().__init__(); s.m = m
            def forward(s, a, b):
                p = s.m(a, b)
                return p["warp_AB"], p["confidence_AB"]
        return Net().eval(), (img, img.flip(-1)), ["img_A", "img_B"], ["warp_AB", "confidence_AB"]
    raise ValueError(name)


def ep_profile(path, feeds):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.enable_profiling = True; so.profile_file_prefix = str(D / (path.stem + "_prof"))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(str(path), so, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    s.run(None, feeds)
    prof = s.end_profiling()
    ev = json.loads(Path(prof).read_text())
    by = {}
    for e in ev:
        a = e.get("args", {})
        if e.get("cat") == "Node" and "provider" in a and e["name"].endswith("_kernel_time"):
            by.setdefault(a["provider"], {}).setdefault(a.get("op_name", "?"), 0)
            by[a["provider"]][a["op_name"]] += 1
    os.remove(prof)
    return by


def timed(path, feeds, prov, n=5):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=prov)
    s.run(None, feeds); t = []
    for _ in range(n):
        t0 = time.perf_counter(); o = s.run(None, feeds); t.append(time.perf_counter() - t0)
    return float(np.median(t)), o


def probe(name):
    r = {"name": name}
    try:
        net, args, ins, outs = build(name)
        with torch.inference_mode(): ref = net(*args)
        ref = [x.float().cpu().numpy() for x in (ref if isinstance(ref, (tuple, list)) else (ref,))]
        path = D / f"{name}.onnx"
        t0 = time.perf_counter()
        try:
            torch.onnx.export(net, args, str(path), input_names=ins, output_names=outs, opset_version=17, dynamo=False)
            r["exporter"] = "torchscript opset 17"
        except Exception as e:  # fall back to the dynamo (torch.export) exporter
            r["torchscript_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
            for f in D.glob(f"{name}.onnx*"): f.unlink()
            torch.onnx.export(net, args, str(path), input_names=ins, output_names=outs, opset_version=19, dynamo=True, external_data=True)
            r["exporter"] = "dynamo opset 19"
        r["export_s"] = round(time.perf_counter() - t0, 1)
        r["size_mb"] = round(sum(f.stat().st_size for f in D.glob(f"{name}.onnx*")) / 2**20, 1)
    except Exception as e:
        r["export_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        traceback.print_exc(); return r
    feeds = {k: v.cpu().numpy() for k, v in zip(ins, args)}
    try:
        tc, oc = timed(path, feeds, ["CPUExecutionProvider"])
        r["cpu_s"] = round(tc, 3)
        r["parity_cpu"] = [float(np.nanmax(np.abs(a - b))) for a, b in zip(oc, ref)]
    except Exception as e:
        r["cpu_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"; return r
    try:
        td, od = timed(path, feeds, ["DmlExecutionProvider", "CPUExecutionProvider"])
        r["dml_s"] = round(td, 3)
        r["parity_dml"] = [float(np.nanmax(np.abs(a - b))) for a, b in zip(od, ref)]
        by = ep_profile(path, feeds)
        r["nodes"] = {p: sum(v.values()) for p, v in by.items()}
        r["cpu_ops"] = by.get("CPUExecutionProvider", {})
    except Exception as e:
        r["dml_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
    return r


if __name__ == "__main__":
    names = sys.argv[1:] or ["disk", "aliked", "lightglue", "roma1", "roma2"]
    pj = D / "probe.json"
    res = json.loads(pj.read_text()) if pj.exists() else {}
    for n in names:
        r = probe(n); res[n] = r; print(json.dumps(r), flush=True)
        pj.write_text(json.dumps(res, indent=1))
