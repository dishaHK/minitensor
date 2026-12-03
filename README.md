# MiniTensor

A tiny AI compiler stack built from scratch in Python and C++: graph IR, reverse-mode autodiff, optimization passes, custom C++ kernels, and INT8 quantization.

## Features

- **Graph IR and interpreter:** computations are recorded as a graph of ops, then evaluated with NumPy as a reference.
- **Reverse-mode autodiff:** gradient nodes are emitted into the same graph and verified against numerical gradient checking (finite differences).
- **Compiler passes:** dead code elimination, constant folding, and operator fusion (`matmul + add + relu` becomes `fused_linear_relu`).
- **C++ kernels:** naive matmul, cache-tiled matmul (i-k-j order), fused linear+relu, and INT8 matmul, called from Python via `ctypes`.
- **INT8 quantization:** symmetric per-tensor post-training quantization with int32 accumulation.
- **End-to-end demo:** an MLP trained on sklearn digits using only this engine's autodiff.

## Architecture

```
Python ops --> Graph IR --> Autodiff (backward graph)
                  |
                  v
        Passes: DCE -> Const fold -> Fusion
                  |
                  v
     Executor --> C++ kernels (via ctypes)
                  |
                  v
          INT8 quantized inference
```

## Project structure

```
minitensor/   ir.py, autodiff.py, passes.py, backend.py, quant.py
csrc/         kernels.cpp
tests/        17 tests (IR, gradient checks, passes, kernels, quantization)
examples/     train_mlp.py, show_passes.py
benchmarks/   bench.py
```

## How to run

```bash
pip install -r requirements.txt
g++ -O3 -march=native -shared -o csrc/kernels.dll csrc/kernels.cpp   # Linux: kernels.so with -fPIC, Mac: kernels.dylib with -fPIC
python -m pytest tests -v
python -m benchmarks.bench
python -m examples.train_mlp
```

## Results

### Matmul benchmark (float32, ms, best of 5)

```
  size |     NumPy |  naive C++ |  tiled C++ | tiled vs naive
--------------------------------------------------------------
   256 |      0.37 |      13.76 |       1.90 |          7.26x
   512 |      1.45 |     121.98 |      13.55 |          9.00x
  1024 |      9.74 |    4050.47 |     102.14 |         39.66x
```

Tiling keeps small blocks in cache and reads memory sequentially (i-k-j order), so the gap grows as matrices outgrow the cache. NumPy remains about 10x faster than my tiled kernel because it uses an optimized BLAS library with SIMD and multithreading. Closing that gap (vectorization, threading, register blocking) is future work.

### Fusion

```
(1024, 512, 512)  : unfused 26.44 ms | fused 27.06 ms | 0.98x
(2048, 512, 1024) : unfused 110.10 ms | fused 113.22 ms | 0.97x
```

The fused kernel matches NumPy's output (tested), but gives no speedup at these sizes because matmul dominates runtime. Fusion matters more when elementwise work is a larger share of the total.

### MLP on sklearn digits (64 -> 128 -> 10)

| Metric | Result |
|---|---|
| FP32 test accuracy | 96.39% |
| INT8 test accuracy | 96.39% (0.00 point drop on 360 test images) |
| Weight memory | 37,888 B -> 9,472 B (4x smaller) |

### IR before and after fusion

```
--- Original ---                    --- After fusion ---
%5 = matmul(%0, %1)                 %3 = fused_linear_relu(%0, %1, %2)
%6 = add(%5, %2)
%7 = relu(%6)
```

## Limitations and future work

- CPU only; a CUDA backend is the next step.
- Matmul is single-threaded and not hand-vectorized.
- Only dense layers, relu, and softmax cross-entropy are supported.
- Quantization is per-tensor, post-training only (no per-channel or quantization-aware training).
- No graph memory planning or buffer reuse yet.