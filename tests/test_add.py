"""Simple tests for the custom Add kernel."""

import numpy as np

from common import check, run_custom_op


def test_same_shape():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    y = run_custom_op("Add", {"A": a, "B": b}, out_shape=a.shape)
    check("Add same shape", y, a + b)


def test_bias():
    # 1D bias on the last dim, like a Linear bias in BERT
    x = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    bias = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    y = run_custom_op("Add", {"A": x, "B": bias}, out_shape=x.shape)
    check("Add bias", y, x + bias)


def test_scalar():
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    s = np.array(5.0, dtype=np.float32)  # shape ()
    y = run_custom_op("Add", {"A": x, "B": s}, out_shape=x.shape)
    check("Add scalar", y, x + s)


def test_mask_broadcast():
    # Attention-style: (1,1,2,3) + (1,1,1,3)
    scores = np.arange(6, dtype=np.float32).reshape(1, 1, 2, 3)
    mask = np.array([[[[1.0, 0.0, 1.0]]]], dtype=np.float32)
    y = run_custom_op("Add", {"A": scores, "B": mask}, out_shape=scores.shape)
    check("Add mask broadcast", y, scores + mask)


if __name__ == "__main__":
    test_same_shape()
    test_bias()
    test_scalar()
    test_mask_broadcast()
    print("all Add tests passed")
