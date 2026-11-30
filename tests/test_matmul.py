"""Simple tests for the custom MatMul kernel."""

import numpy as np

from common import check, run_custom_op


def test_linear_layer():
    # (batch, M, K) @ (K, N) -> (batch, M, N)
    a = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    b = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)
    y = run_custom_op("MatMul", {"A": a, "B": b}, out_shape=(2, 3, 5))
    check("MatMul (3,2)", y, np.matmul(a, b))


def test_attention():
    # (batch, heads, M, K) @ (batch, heads, K, N) -> (batch, heads, M, N)
    a = np.arange(1 * 2 * 3 * 4, dtype=np.float32).reshape(1, 2, 3, 4)
    b = np.arange(1 * 2 * 4 * 5, dtype=np.float32).reshape(1, 2, 4, 5)
    y = run_custom_op("MatMul", {"A": a, "B": b}, out_shape=(1, 2, 3, 5))
    check("MatMul (4,4)", y, np.matmul(a, b))


def test_small_numbers():
    a = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)  # (1,2,2)
    b = np.array([[0.5, 0.0], [1.5, 2.0]], dtype=np.float32)  # (2,2)
    y = run_custom_op("MatMul", {"A": a, "B": b}, out_shape=(1, 2, 2))
    check("MatMul small", y, np.matmul(a, b))


if __name__ == "__main__":
    test_linear_layer()
    test_attention()
    test_small_numbers()
    print("all MatMul tests passed")
