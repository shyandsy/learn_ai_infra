#include <cublas_v2.h>
#include <cuda_profiler_api.h>

#include <cstdio>
#include <vector>

#include "../common/bench.h"

extern "C" void solve(
    const float*, const float*, float*, int, int, int);  // 变体提供

static void matmul_cublas(const std::vector<float>& A,
    const std::vector<float>& B, std::vector<float>& C, int M, int N, int K) {
    DeviceBuffer dA(A.size()), dB(B.size()), dC(C.size());
    dA.from_host(A);
    dB.from_host(B);

    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.f, beta = 0.f;
    // 行主序 C(M×K)=A(M×N)·B(N×K),列主序 cuBLAS 交换技巧:
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, dB, K, dA, N,
        &beta, dC, K);
    cudaDeviceSynchronize();
    cublasDestroy(handle);

    dC.to_host(C);
}

static void test(int M, int N, int K) {
    std::vector<float> hA((size_t)M * N), hB((size_t)N * K), hC((size_t)M * K),
        hRef((size_t)M * K);
    fill_random(hA, 1);
    fill_random(hB, 2);  // 不同 seed,别让 A==B

    DeviceBuffer dA(hA.size()), dB(hB.size()), dC(hC.size());
    dA.from_host(hA);
    dB.from_host(hB);

    cudaProfilerStart();
    float ms = time_ms([&] { solve(dA, dB, dC, M, N, K); }, /*warmup=*/1,
        /*iters=*/3);
    dC.to_host(hC);
    cudaProfilerStop();

    matmul_cublas(hA, hB, hRef, M, N, K);
    float err = max_abs_err(hC, hRef);

    double gflops = 2.0 * M * N * K / (ms * 1e6);
    std::printf("M=%d N=%d K=%d | %.3f ms | %.1f GFLOP/s | err %.2e\n", M, N, K,
        ms, gflops, err);
}

int main() {
    test(8192 * 2, 8192 * 2, 8192 * 2);
}