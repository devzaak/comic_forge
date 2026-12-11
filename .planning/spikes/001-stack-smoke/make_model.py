# Generates tiny_sr.onnx: Resize x2 (cubic) + 6-layer 3x3 conv stack (SR-shaped compute, fixed random weights).
# argv[2]=="noresize" drops the Resize (DML has no cubic Resize; it falls back to CPU and dominates runtime).
# Throwaway tool: run with the venv under C:\dev\tmp\comics\_venv. Output path is argv[1].
import sys, numpy as np, onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh

rng = np.random.default_rng(1234)
nodes, inits = [], []
inits.append(nh.from_array(np.array([], np.float32), "roi"))
inits.append(nh.from_array(np.array([1, 1, 2, 2], np.float32), "scales"))
if len(sys.argv) > 2 and sys.argv[2] == "noresize":
    nodes.append(h.make_node("Identity", ["input"], ["up"]))
else:
    nodes.append(h.make_node("Resize", ["input", "roi", "scales"], ["up"], mode="cubic"))
chans = [3, 32, 32, 32, 32, 32, 3]
x = "up"
for i in range(6):
    w = (rng.standard_normal((chans[i+1], chans[i], 3, 3)) * np.sqrt(2 / (chans[i] * 9)) * 0.5).astype(np.float32)
    b = np.zeros(chans[i+1], np.float32)
    inits += [nh.from_array(w, f"w{i}"), nh.from_array(b, f"b{i}")]
    y = f"c{i}"
    nodes.append(h.make_node("Conv", [x, f"w{i}", f"b{i}"], [y], pads=[1, 1, 1, 1]))
    if i < 5:
        nodes.append(h.make_node("Relu", [y], [f"r{i}"])); y = f"r{i}"
    x = y
nodes.append(h.make_node("Add", [x, "up"], ["output"]))  # residual so output stays image-like
g = h.make_graph(nodes, "tiny_sr",
    [h.make_tensor_value_info("input", T.FLOAT, [1, 3, "H", "W"])],
    [h.make_tensor_value_info("output", T.FLOAT, [1, 3, "H2", "W2"])], inits)
m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], producer_name="comicforge-spike-001")
m.ir_version = 9
onnx.checker.check_model(m)
onnx.save(m, sys.argv[1])
print("saved", sys.argv[1])
