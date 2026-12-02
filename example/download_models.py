"""Download bert-tiny ONNX and freeze it to batch=1, sequence=128.

Needs: pip install onnx onnxruntime

    python example/download_models.py
"""

from pathlib import Path
import urllib.request

import onnx
from onnxruntime.tools.onnx_model_utils import fix_output_shapes, make_dim_param_fixed

URL = "https://huggingface.co/onnx-community/bert-tiny-ONNX/resolve/main/onnx/model.onnx"
MODELS = Path(__file__).resolve().parent / "models"
STATIC = MODELS / "bert_tiny_static.onnx"
TMP = MODELS / "_bert_tiny_download.onnx"

BATCH = 1
SEQ_LEN = 128


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)

    print(f"downloading {URL}")
    req = urllib.request.Request(URL, headers={"User-Agent": "KernelOrigins"})
    with urllib.request.urlopen(req) as response, open(TMP, "wb") as out:
        out.write(response.read())

    print(f"freezing shapes to batch={BATCH}, sequence={SEQ_LEN}")
    model = onnx.load(TMP)
    make_dim_param_fixed(model.graph, "batch_size", BATCH)
    make_dim_param_fixed(model.graph, "sequence_length", SEQ_LEN)
    fix_output_shapes(model)
    onnx.save(model, STATIC)
    TMP.unlink(missing_ok=True)

    print(f"wrote {STATIC}")
    print("next: python passes/apply.py example/models/bert_tiny_static.onnx example/models/bert_tiny_custom.onnx")


if __name__ == "__main__":
    main()
