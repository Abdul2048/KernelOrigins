"""Run the static bert-tiny model with ONNX Runtime.

The model is prajjwal1/bert-tiny (2 layers, hidden size 128), exported to ONNX
and fixed at batch 1, sequence 128. Inputs are int64; the output is the last
hidden state, float32 [1, 128, 128].
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

SEQ_LEN = 128
MODEL_PATH = Path(__file__).resolve().parent / "models" / "bert_tiny_static.onnx"


def main() -> None:
    # WordPiece ids for "[CLS] hello world [SEP]", padded with [PAD] (0).
    input_ids = np.zeros((1, SEQ_LEN), dtype=np.int64)
    input_ids[0, :4] = (101, 7592, 2088, 102)

    attention_mask = np.zeros((1, SEQ_LEN), dtype=np.int64)
    attention_mask[0, :4] = 1
    token_type_ids = np.zeros((1, SEQ_LEN), dtype=np.int64)

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    (hidden,) = session.run(
        None,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        },
    )

    print(f"model: {MODEL_PATH.name}")
    print(f"last_hidden_state: shape={hidden.shape} dtype={hidden.dtype}")
    print(f"cls[:8]: {np.array2string(hidden[0, 0, :8], precision=4)}")


if __name__ == "__main__":
    main()
