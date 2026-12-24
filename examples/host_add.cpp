// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "driver.hpp"
#include <cstdint>
#include <iostream>
#include <string>

namespace {
void check(int result, const char* what) {
    if (result != 0) {
        std::cerr << what << " failed\n";
        throw result;
    }
}
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: cuda_host KERNEL.ptx\n";
        return 2;
    }
    try {
        CUdevice device = 0;
        CUcontext context = nullptr;
        void* pointer = nullptr;
        void* scratch = nullptr;
        check(cuInit(0), "cuInit");
        int count = 0;
        check(cuDeviceGetCount(&count), "cuDeviceGetCount");
        check(cuDeviceGet(&device, 0), "cuDeviceGet");
        check(cuCtxCreate(&context, 0, device), "cuCtxCreate");
        check(cudaMalloc(&pointer, 8), "cudaMalloc");
        check(cudaMalloc(&scratch, 8), "cudaMalloc");
        check(cudaMemset(scratch, 0, 8), "cudaMemset");
        int devices = 0;
        int current = -1;
        check(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
        check(cudaSetDevice(0), "cudaSetDevice");
        check(cudaGetDevice(&current), "cudaGetDevice");
        auto scratch_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(scratch));
        check(cuMemsetD32(scratch_address, 0x2a, 2), "cuMemsetD32");
        std::uint32_t filled[2] = {};
        check(cudaMemcpy(filled, scratch, sizeof(filled), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaGetLastError(), "cudaGetLastError");
        if (devices != 1 || current != 0 || filled[0] != 0x2a || filled[1] != 0x2a) {
            std::cerr << "device query mismatch\n";
            return 1;
        }
        cudaDeviceProp properties{};
        int warp = 0;
        int sms = 0;
        char name[32] = {};
        std::size_t total = 0;
        check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
        check(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, 0), "cudaDeviceGetAttribute");
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "cudaDeviceGetAttribute");
        check(cuDeviceGetName(name, sizeof(name), 0), "cuDeviceGetName");
        check(cuDeviceTotalMem(&total, 0), "cuDeviceTotalMem");
        if (properties.warpSize != 32 || properties.multiProcessorCount != 2 ||
            properties.clockRate != 1000000 || properties.maxThreadsPerBlock != 1024 ||
            properties.totalGlobalMem != (1ull << 30) || warp != 32 || sms != 2 ||
            total != (1ull << 30) || std::string(name) != "tf-gpgpu-sim" ||
            std::string(properties.name) != "tf-gpgpu-sim") {
            std::cerr << "device property mismatch\n";
            return 1;
        }
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
        if (total_bytes != (1ull << 30) || free_bytes != total_bytes - 16) {
            std::cerr << "memory info mismatch\n";
            return 1;
        }
        void* too_big = nullptr;
        if (cudaMalloc(&too_big, total_bytes) == cudaSuccess) {
            std::cerr << "oversized allocation succeeded\n";
            return 1;
        }
        void* pinned = nullptr;
        check(cudaMallocHost(&pinned, 8), "cudaMallocHost");
        auto* pinned_words = static_cast<std::uint32_t*>(pinned);
        pinned_words[0] = 3;
        pinned_words[1] = 5;
        check(cudaMemcpy(scratch, pinned, 8, cudaMemcpyHostToDevice), "cudaMemcpy");
        pinned_words[0] = 0;
        pinned_words[1] = 0;
        check(cudaMemcpy(pinned, scratch, 8, cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (pinned_words[0] != 3 || pinned_words[1] != 5) {
            std::cerr << "pinned host mismatch\n";
            return 1;
        }
        check(cudaFreeHost(pinned), "cudaFreeHost");
        void* host_alloc = nullptr;
        check(cudaHostAlloc(&host_alloc, 4, 0), "cudaHostAlloc");
        check(cudaFreeHost(host_alloc), "cudaFreeHost");
        void* driver_host = nullptr;
        check(cuMemAllocHost(&driver_host, 4), "cuMemAllocHost");
        check(cuMemFreeHost(driver_host), "cuMemFreeHost");
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        check(cudaStreamCreate(&stream), "cudaStreamCreate");
        check(cudaEventCreateWithFlags(&start, 0), "cudaEventCreateWithFlags");
        check(cudaEventCreate(&stop), "cudaEventCreate");
        if (cudaEventQuery(start) != cudaErrorNotReady) {
            std::cerr << "unrecorded event query mismatch\n";
            return 1;
        }
        std::uint32_t input[2] = {7, 9};
        check(cudaMemcpyAsync(pointer, input, sizeof(input), cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");
        check(cudaMemcpy(scratch, pointer, 8, cudaMemcpyDeviceToDevice), "cudaMemcpy");
        check(cudaMemcpy(pointer, scratch, 8, cudaMemcpyDeviceToDevice), "cudaMemcpy");
        void** fatbin = __cudaRegisterFatBinary(argv[1]);
        static char addone;
        __cudaRegisterFunction(fatbin, &addone, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        std::uint32_t threads = 2;
        auto address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(pointer));
        void* params[2] = {&address, &threads};
        check(cudaEventRecord(start, stream), "cudaEventRecord");
        check(cudaLaunchKernel(&addone, dim3(1), dim3(2), params, 0, stream), "cudaLaunchKernel");
        check(cudaEventRecord(stop, stream), "cudaEventRecord");
        check(cudaEventQuery(stop), "cudaEventQuery");
        check(cudaStreamWaitEvent(stream, stop, 0), "cudaStreamWaitEvent");
        check(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float elapsed = -1.0f;
        check(cudaEventElapsedTime(&elapsed, start, stop), "cudaEventElapsedTime");
        check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        std::uint32_t output[2] = {};
        check(cudaMemcpyAsync(output, pointer, sizeof(output), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
        check(cudaEventDestroy(start), "cudaEventDestroy");
        check(cudaEventDestroy(stop), "cudaEventDestroy");
        check(cudaStreamDestroy(stream), "cudaStreamDestroy");
        check(cudaFree(pointer), "cudaFree");
        check(cudaFree(scratch), "cudaFree");
        __cudaUnregisterFatBinary(fatbin);
        if (output[0] != 8 || output[1] != 10 || elapsed <= 0.0f) {
            std::cerr << "host result mismatch\n";
            return 1;
        }
        std::cout << "host_ok\n";
        return 0;
    } catch (int) {
        return 1;
    }
}
