"""Compare original bert-tiny vs custom Add/MatMul kernels."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

SEQ_LEN = 128
HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "models" / "bert_tiny_static.onnx"
CUSTOM = HERE / "models" / "bert_tiny_custom.onnx"
DLL = HERE.parent / "build" / "Release" / "kernelorigins.dll"

# [CLS] hello world [SEP], padded to length 128
input_ids = np.zeros((1, SEQ_LEN), dtype=np.int64)
input_ids[0, :4] = (101, 7592, 2088, 102)
attention_mask = np.zeros((1, SEQ_LEN), dtype=np.int64)
attention_mask[0, :4] = 1
token_type_ids = np.zeros((1, SEQ_LEN), dtype=np.int64)
feeds = {
    "input_ids": input_ids,
    "attention_mask": attention_mask,
    "token_type_ids": token_type_ids,
}

# Original model
sess_base = ort.InferenceSession(str(ORIGINAL), providers=["CPUExecutionProvider"])
(y_base,) = sess_base.run(None, feeds)

# Custom model + our DLL
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
so.register_custom_ops_library(str(DLL))
sess_custom = ort.InferenceSession(str(CUSTOM), sess_options=so, providers=["CPUExecutionProvider"])
(y_custom,) = sess_custom.run(None, feeds)

diff = np.max(np.abs(y_base - y_custom))
print("shape:", y_custom.shape)
print("max abs diff:", float(diff))
