import numpy as np
from minitensor.quant import quantize_symmetric, dequantize, quantized_linear


def test_roundtrip_error_is_small():
    w = np.random.randn(64, 32).astype(np.float32)
    q, s = quantize_symmetric(w)
    assert q.dtype == np.int8
    assert np.abs(dequantize(q, s) - w).max() <= s / 2 + 1e-6


def test_memory_is_4x_smaller():
    w = np.random.randn(64, 32).astype(np.float32)
    q, _ = quantize_symmetric(w)
    assert w.nbytes == 4 * q.nbytes


def test_quantized_linear_close_to_float():
    x = np.random.randn(10, 64).astype(np.float32)
    w = np.random.randn(64, 16).astype(np.float32)
    q_w, s = quantize_symmetric(w)
    out = quantized_linear(x, q_w, s)
    ref = x @ w
    rel_err = np.linalg.norm(out - ref) / np.linalg.norm(ref)
    assert rel_err < 0.05