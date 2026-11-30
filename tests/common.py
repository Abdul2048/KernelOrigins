"""Helpers for tiny one-op ONNX graphs that call our custom kernels."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper

DOMAIN = "com.kernelorigins"
DLL = Path(__file__).resolve().parents[1] / "build" / "Release" / "kernelorigins.dll"


def run_custom_op(op_type, feeds, out_shape):
    """Build a 1-node float32 model, load kernelorigins.dll, run it.

    feeds: dict name -> numpy array
    out_shape: expected output shape (for the ONNX value_info)
    """
    if not DLL.is_file():
        raise SystemExit(f"missing {DLL}; build the DLL first")

    graph_inputs = []
    for name, arr in feeds.items():
        graph_inputs.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT, list(arr.shape))
        )

    graph_outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, list(out_shape))]
    node = helper.make_node(op_type, list(feeds.keys()), ["Y"], domain=DOMAIN)
    graph = helper.make_graph(
        nodes=[node], name="test", inputs=graph_inputs, outputs=graph_outputs
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(DOMAIN, 1),
        ],
        ir_version=9,
    )

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.register_custom_ops_library(str(DLL))
    sess = ort.InferenceSession(
        model.SerializeToString(),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    (y,) = sess.run(None, feeds)
    return y


def check(name, got, expected, tol=1e-5):
    diff = float(np.max(np.abs(got.astype(np.float64) - expected.astype(np.float64))))
    ok = got.shape == expected.shape and diff <= tol
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: shape={got.shape} max_abs_diff={diff:.6g}")
    if not ok:
        raise SystemExit(1)
