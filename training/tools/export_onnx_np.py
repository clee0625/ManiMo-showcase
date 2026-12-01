"""export_onnx_np.py (CJ 2026-11-25) - rsl_rl checkpoint (.pt) -> ONNX, without torch.

Takes SY's r6 export (SPRINT5/r6/exported/policy.onnx + .data: obs[1,35] -> Gemm/Elu/Gemm/Elu/Gemm -> actions[1,6], no
observation normaliser) as the graph template and swaps in the actor weights of another checkpoint of the same network.
Checks before writing:
  1. the template's weights equal r6's own checkpoint (SPRINT5/from_scc_1125/r6/model_final.pt), so the mapping is right
  2. the new file's output equals a numpy forward pass of the checkpoint (random observations)
Run (laptop VM or WSL, needs numpy + onnx + onnxruntime):
  python3 export_onnx_np.py CHECKPOINT.pt OUT_DIR
Writes OUT_DIR/policy.onnx + OUT_DIR/policy.onnx.data (same layout as SY's export). Stops if OUT_DIR/policy.onnx exists.
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from ptload import load_pt

HERE = os.path.dirname(os.path.abspath(__file__))
SPRINT5 = os.path.abspath(os.path.join(HERE, "..", ".."))
TEMPLATE = os.path.join(SPRINT5, "r6", "exported", "policy.onnx")
R6_PT = os.path.join(SPRINT5, "from_scc_1125", "r6", "model_final.pt")
NAMES = ["mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias"]


def actor(pt):
    sd = load_pt(pt)["actor_state_dict"]
    return {k: np.asarray(sd[k], dtype=np.float32) for k in NAMES}


def forward(w, x):
    elu = lambda v: np.where(v > 0, v, np.expm1(v))
    h = elu(x @ w["mlp.0.weight"].T + w["mlp.0.bias"])
    h = elu(h @ w["mlp.2.weight"].T + w["mlp.2.bias"])
    return h @ w["mlp.4.weight"].T + w["mlp.4.bias"]


def run_onnx(path, x):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"obs": x[i:i + 1]})[0] for i in range(len(x))])


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    pt, out = sys.argv[1], sys.argv[2]
    if os.path.exists(os.path.join(out, "policy.onnx")):
        sys.exit("exists, stop: " + os.path.join(out, "policy.onnx"))
    x = np.random.default_rng(0).normal(0.0, 1.0, (256, 35)).astype(np.float32)

    m = onnx.load(TEMPLATE)  # loads policy.onnx.data beside it
    inits = {t.name: t for t in m.graph.initializer}
    assert sorted(inits) == sorted(NAMES), sorted(inits)
    r6 = actor(R6_PT)
    d_tpl = max(float(np.abs(numpy_helper.to_array(inits[k]) - r6[k]).max()) for k in NAMES)
    d_r6 = float(np.abs(run_onnx(TEMPLATE, x) - forward(r6, x)).max())
    print(f"check 1: SY's r6 onnx weights vs r6 checkpoint max |diff| {d_tpl:.3g}; outputs vs numpy forward {d_r6:.3g}")
    assert d_tpl == 0.0 and d_r6 < 1e-4, "template does not match r6's checkpoint: stop"

    w = actor(pt)
    for k in NAMES:
        assert w[k].shape == r6[k].shape, (k, w[k].shape, r6[k].shape)
        inits[k].CopyFrom(numpy_helper.from_array(w[k], k))
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "policy.onnx")
    onnx.save_model(m, dst, save_as_external_data=True, all_tensors_to_one_file=True, location="policy.onnx.data", size_threshold=0)
    onnx.checker.check_model(dst)
    y = run_onnx(dst, x)
    d_new = float(np.abs(y - forward(w, x)).max())
    d_vs_r6 = float(np.abs(y - forward(r6, x)).max())
    print(f"check 2: new onnx vs numpy forward of {os.path.basename(pt)} max |diff| {d_new:.3g} (differs from r6 by {d_vs_r6:.3g})")
    assert d_new < 1e-4, "new onnx does not match its checkpoint: stop"
    print("wrote", dst, "+ policy.onnx.data")


if __name__ == "__main__":
    main()
