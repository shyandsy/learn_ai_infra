
#include <cuda_runtime.h>

#define TILE 16

__global__ void mm_shared_memory(
    const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    float value = 0;
    int as_col;
    int bs_row;

    for (int block = 0; block < (N + TILE - 1) / TILE; block++) {
        as_col = block * TILE + threadIdx.x;
        bs_row = block * TILE + threadIdx.y;

        if (row < M and as_col < N) {
            As[threadIdx.y][threadIdx.x] = A[row * N + as_col];
        } else {
            As[threadIdx.y][threadIdx.x] = 0;
        }

        if (bs_row < N && col < K) {
            Bs[threadIdx.y][threadIdx.x] = B[bs_row * K + col];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0;
        }

        __syncthreads();
        if (row < M && col < K) {
            for (int p = 0; p < TILE; p++) {
                {
                    value += As[threadIdx.y][p] * Bs[p][threadIdx.x];
                }
            }
        }
        __syncthreads();
    }

    if (row < M && col < K) {
        C[row * K + col] = value;
    }
}

extern "C" void solve(
    const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((K + 15) / 16, (M + 15) / 16);
    mm_shared_memory<<<grid, block>>>(
        A, B, C, M, N, K);  // 启动你这个文件里的 kernel
    cudaDeviceSynchronize();
}