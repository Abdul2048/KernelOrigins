"""Latency benchmark for the static bert-tiny model.

Runs the same inputs as example/run_bert.py ten times and prints per-run latency.

    python example/run_bert_bench.py cpu
    python example/run_bert_bench.py nvidia
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

SEQ_LEN = 128
RUNS = 10
MODEL_PATH = Path(__file__).resolve().parent / "models" / "bert_tiny_static.onnx"


def providers_for(device: str) -> list[str]:
    if device == "cpu":
        return ["CPUExecutionProvider"]

    # CUDA and cuDNN from `pip install onnxruntime-gpu[cuda,cudnn]` are not on PATH.
    ort.preload_dlls(directory="")
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        raise SystemExit(
            "CUDAExecutionProvider is not available in this onnxruntime build. "
            "Install onnxruntime-gpu to run on an NVIDIA GPU."
        )
    return ["CUDAExecutionProvider"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark static bert-tiny on CPU or NVIDIA GPU.")
    parser.add_argument("device", choices=["cpu", "nvidia"], help="cpu or nvidia")
    args = parser.parse_args()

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

    session = ort.InferenceSession(str(MODEL_PATH), providers=providers_for(args.device))
    provider = session.get_providers()[0]
    if args.device == "nvidia" and provider != "CUDAExecutionProvider":
        raise SystemExit(f"Requested an NVIDIA GPU, but the session is using {provider}.")

    latencies_ms = []
    hidden = None
    for i in range(1, RUNS + 1):
        start = time.perf_counter()
        (hidden,) = session.run(None, feeds)
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)
        print(f"run {i:2d}: {elapsed_ms:8.3f} ms")

    print(f"model: {MODEL_PATH.name}")
    print(f"device: {args.device} ({provider})")
    print(f"last_hidden_state: shape={hidden.shape} dtype={hidden.dtype}")
    print(f"runs: {RUNS}")
    print(f"mean: {sum(latencies_ms) / len(latencies_ms):.3f} ms")
    print(f"min:  {min(latencies_ms):.3f} ms")
    print(f"max:  {max(latencies_ms):.3f} ms")


if __name__ == "__main__":
    main()
