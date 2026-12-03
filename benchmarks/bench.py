"""Benchmark: NumPy vs naive C++ vs tiled C++ matmul, and fused vs unfused linear+relu."""
import time
import numpy as np
from minitensor import backend


def timeit(fn, repeats=5):
    fn()  # warm-up run
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000  # milliseconds


def bench_matmul():
    print("MATMUL (ms, best of 5)")
    print(f"{'size':>6} | {'NumPy':>9} | {'naive C++':>10} | {'tiled C++':>10} | {'tiled vs naive':>14}")
    print("-" * 62)
    for n in (256, 512, 1024):
        A = np.random.randn(n, n).astype(np.float32)
        B = np.random.randn(n, n).astype(np.float32)
        t_np = timeit(lambda: A @ B)
        t_naive = timeit(lambda: backend.matmul_naive(A, B), repeats=3)
        t_tiled = timeit(lambda: backend.matmul_tiled(A, B, 64))
        print(f"{n:>6} | {t_np:>9.2f} | {t_naive:>10.2f} | {t_tiled:>10.2f} | {t_naive / t_tiled:>13.2f}x")
    print()


def bench_fusion():
    print("FUSION: relu(x @ w + b), ms, best of 5")
    print(f"{'shape':>16} | {'unfused':>9} | {'fused':>9} | {'speedup':>8}")
    print("-" * 52)
    for batch, d_in, d_out in ((1024, 512, 512), (2048, 512, 1024)):
        X = np.random.randn(batch, d_in).astype(np.float32)
        W = np.random.randn(d_in, d_out).astype(np.float32)
        b = np.random.randn(d_out).astype(np.float32)

        def unfused():
            h = backend.matmul_tiled(X, W, 64)   # kernel 1: matmul
            h = h + b                            # kernel 2: add
            return np.maximum(h, 0)              # kernel 3: relu

        t_un = timeit(unfused)
        t_fu = timeit(lambda: backend.fused_linear_relu(X, W, b, 64))
        print(f"{str((batch, d_in, d_out)):>16} | {t_un:>9.2f} | {t_fu:>9.2f} | {t_un / t_fu:>7.2f}x")
    print()


if __name__ == "__main__":
    bench_matmul()
    bench_fusion()