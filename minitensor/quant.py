"""Symmetric per-tensor INT8 post-training quantization."""
import numpy as np
from . import backend


def quantize_symmetric(w):
    """float -> (int8 array, scale). scale = max|w| / 127."""
    w = np.asarray(w, dtype=np.float32)
    scale = float(np.abs(w).max()) / 127.0
    if scale == 0.0:
        scale = 1.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, np.float32(scale)


def dequantize(q, scale):
    return q.astype(np.float32) * scale


def quantized_linear(x, q_w, w_scale, bias=None, relu=False):
    """x (float) @ quantized weights. Int8 matmul, int32 accumulate, then rescale."""
    q_x, x_scale = quantize_symmetric(x)
    acc = backend.matmul_int8(q_x, q_w)               # int32 result
    out = acc.astype(np.float32) * (x_scale * w_scale)  # back to float
    if bias is not None:
        out = out + bias
    if relu:
        out = np.maximum(out, 0)
    return out