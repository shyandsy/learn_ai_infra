#include <cuda_runtime.h>

__global__ void mm_naive(
    const float* A, const float* B, float* C, int M, int N, int K) {
    size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    float value = 0;

    if (row >= M || col >= K) {
        return;
    }

    for (int p = 0; p < N; p++) {
        value += A[row * N + p] * B[p * K + col];
    }
    C[row * K + col] = value;
}

extern "C" void solve(
    const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((K + 15) / 16, (M + 15) / 16);
    mm_naive<<<grid, block>>>(A, B, C, M, N, K);  // 启动你这个文件里的 kernel
    cudaDeviceSynchronize();
}