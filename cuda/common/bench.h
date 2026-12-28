#pragma once

#include <cuda_runtime.h>

#include <algorithm>  // std::min
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

// 1) 错误检查
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(err_));                                     \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// 2) 通用计时:接收任意 callable(lambda),warmup 后跑 iters 次取最小值(ms)
//    —— 签名无关就靠这个 F,所以任何题的 solve 都能塞进来计时
template <class F>
float time_ms(F launch, int warmup = 2, int iters = 10) {
    for (int i = 0; i < warmup; ++i) launch();  // 预热:滤掉首次启动开销
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    float best = 1e30f;
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        best = std::min(best, ms);  // 取最小值,代表稳定峰值
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return best;
}

// 3) 非模板原语:声明在此,实现放 bench.cu
void fill_random(std::vector<float>& v, unsigned seed = 42);
float max_abs_err(const std::vector<float>& a, const std::vector<float>& b);

// 4) 可选:device 内存 RAII,省掉每题重复的 cudaMalloc/cudaMemcpy/cudaFree
struct DeviceBuffer {
    float* ptr = nullptr;
    size_t n = 0;
    explicit DeviceBuffer(size_t count) : n(count) {
        CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(float)));
    }
    ~DeviceBuffer() {
        cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;  // 禁拷贝,避免重复 free
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void from_host(const std::vector<float>& h) {
        CUDA_CHECK(cudaMemcpy(
            ptr, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    }
    void to_host(std::vector<float>& h) const {
        CUDA_CHECK(cudaMemcpy(
            h.data(), ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    operator float*() const {
        return ptr;
    }  // 直接当 float* 传给 solve
};