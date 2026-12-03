"""ctypes bridge: loads the compiled C++ kernels and exposes them to Python."""
import ctypes
import os
import sys
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_csrc = os.path.join(_here, "..", "csrc")
_ext = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
_path = os.path.join(_csrc, f"kernels.{_ext}")

if not os.path.exists(_path):
    raise FileNotFoundError(
        f"{_path} not found. Compile first:\n"
        f"g++ -O3 -march=native -shared -o csrc/kernels.{_ext} csrc/kernels.cpp"
    )

# On Windows, the DLL may depend on MinGW runtime libraries
if sys.platform == "win32":
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "libstdc++-6.dll")):
            os.add_dll_directory(d)
            break

_lib = ctypes.CDLL(_path)

_f = ctypes.POINTER(ctypes.c_float)
_i8 = ctypes.POINTER(ctypes.c_int8)
_i32 = ctypes.POINTER(ctypes.c_int32)
_int = ctypes.c_int

_lib.matmul_naive.argtypes = [_f, _f, _f, _int, _int, _int]
_lib.matmul_tiled.argtypes = [_f, _f, _f, _int, _int, _int, _int]
_lib.fused_linear_relu.argtypes = [_f, _f, _f, _f, _int, _int, _int, _int]
_lib.matmul_int8.argtypes = [_i8, _i8, _i32, _int, _int, _int]
for fn in (_lib.matmul_naive, _lib.matmul_tiled, _lib.fused_linear_relu, _lib.matmul_int8):
    fn.restype = None


def _c(a, dtype):
    """Make sure the array is contiguous and has the right dtype."""
    return np.ascontiguousarray(a, dtype=dtype)


def _ptr(a, ctype):
    return a.ctypes.data_as(ctype)


def matmul_naive(A, B):
    A, B = _c(A, np.float32), _c(B, np.float32)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, "inner dimensions must match"
    C = np.empty((M, N), dtype=np.float32)
    _lib.matmul_naive(_ptr(A, _f), _ptr(B, _f), _ptr(C, _f), M, K, N)
    return C


def matmul_tiled(A, B, block=64):
    A, B = _c(A, np.float32), _c(B, np.float32)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, "inner dimensions must match"
    C = np.empty((M, N), dtype=np.float32)
    _lib.matmul_tiled(_ptr(A, _f), _ptr(B, _f), _ptr(C, _f), M, K, N, block)
    return C


def fused_linear_relu(A, B, bias, block=64):
    A, B, bias = _c(A, np.float32), _c(B, np.float32), _c(bias, np.float32)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and bias.shape == (N,)
    C = np.empty((M, N), dtype=np.float32)
    _lib.fused_linear_relu(_ptr(A, _f), _ptr(B, _f), _ptr(bias, _f), _ptr(C, _f), M, K, N, block)
    return C


def matmul_int8(A, B):
    A, B = _c(A, np.int8), _c(B, np.int8)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, "inner dimensions must match"
    C = np.empty((M, N), dtype=np.int32)
    _lib.matmul_int8(_ptr(A, _i8), _ptr(B, _i8), _ptr(C, _i32), M, K, N)
    return C