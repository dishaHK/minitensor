#include <algorithm>
#include <cstdint>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// All matrices are row-major. C (M x N) = A (M x K) @ B (K x N)

// 1) Naive: i-j-k order. B is read down a column (cache-unfriendly).
EXPORT void matmul_naive(const float* A, const float* B, float* C,
                         int M, int K, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// 2) Tiled: work on small blocks and use i-k-j order.
EXPORT void matmul_tiled(const float* A, const float* B, float* C,
                         int M, int K, int N, int block) {
    std::fill(C, C + (long long)M * N, 0.0f);
    for (int ii = 0; ii < M; ii += block) {
        for (int kk = 0; kk < K; kk += block) {
            for (int jj = 0; jj < N; jj += block) {
                int i_end = std::min(ii + block, M);
                int k_end = std::min(kk + block, K);
                int j_end = std::min(jj + block, N);
                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        float a = A[i * K + k];
                        for (int j = jj; j < j_end; j++) {
                            C[i * N + j] += a * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

// 3) Fused: C = relu(A @ B + bias), bias has length N.
EXPORT void fused_linear_relu(const float* A, const float* B, const float* bias,
                              float* C, int M, int K, int N, int block) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            C[i * N + j] = bias[j];              // start from the bias
    for (int ii = 0; ii < M; ii += block) {
        for (int kk = 0; kk < K; kk += block) {
            for (int jj = 0; jj < N; jj += block) {
                int i_end = std::min(ii + block, M);
                int k_end = std::min(kk + block, K);
                int j_end = std::min(jj + block, N);
                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        float a = A[i * K + k];
                        for (int j = jj; j < j_end; j++) {
                            C[i * N + j] += a * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
    for (long long t = 0; t < (long long)M * N; t++)
        if (C[t] < 0.0f) C[t] = 0.0f;            // relu
}

// 4) INT8 matmul with int32 accumulation (used in the quantization step).
EXPORT void matmul_int8(const int8_t* A, const int8_t* B, int32_t* C,
                        int M, int K, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) C[i * N + j] = 0;
        for (int k = 0; k < K; k++) {
            int32_t a = A[i * K + k];
            for (int j = 0; j < N; j++) {
                C[i * N + j] += a * (int32_t)B[k * N + j];
            }
        }
    }
}