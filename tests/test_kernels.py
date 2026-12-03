import numpy as np
from minitensor import backend


def test_naive_matches_numpy():
    A = np.random.randn(37, 53).astype(np.float32)
    B = np.random.randn(53, 29).astype(np.float32)
    assert np.allclose(backend.matmul_naive(A, B), A @ B, atol=1e-3)


def test_tiled_matches_numpy():
    A = np.random.randn(100, 70).astype(np.float32)
    B = np.random.randn(70, 90).astype(np.float32)
    for block in (16, 32, 64):
        assert np.allclose(backend.matmul_tiled(A, B, block), A @ B, atol=1e-3)


def test_fused_linear_relu_matches_numpy():
    A = np.random.randn(20, 30).astype(np.float32)
    B = np.random.randn(30, 15).astype(np.float32)
    bias = np.random.randn(15).astype(np.float32)
    expected = np.maximum(A @ B + bias, 0)
    assert np.allclose(backend.fused_linear_relu(A, B, bias), expected, atol=1e-3)


def test_int8_matmul_matches_numpy():
    A = np.random.randint(-127, 128, size=(10, 12)).astype(np.int8)
    B = np.random.randint(-127, 128, size=(12, 8)).astype(np.int8)
    expected = A.astype(np.int32) @ B.astype(np.int32)
    assert np.array_equal(backend.matmul_int8(A, B), expected)