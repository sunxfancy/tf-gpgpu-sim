// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "driver.hpp"
#include <cstdint>
#include <iostream>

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
        CUmodule module = nullptr;
        CUfunction function = nullptr;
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
        std::uint32_t input[2] = {7, 9};
        check(cudaMemcpy(pointer, input, sizeof(input), cudaMemcpyHostToDevice), "cudaMemcpy");
        check(cudaMemcpy(scratch, pointer, 8, cudaMemcpyDeviceToDevice), "cudaMemcpy");
        check(cudaMemcpy(pointer, scratch, 8, cudaMemcpyDeviceToDevice), "cudaMemcpy");
        check(cuModuleLoad(&module, argv[1]), "cuModuleLoad");
        check(cuModuleGetFunction(&function, module, "addone"), "cuModuleGetFunction");
        std::uint32_t threads = 2;
        auto address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(pointer));
        void* params[2] = {&address, &threads};
        check(cuLaunchKernel(function, 1, 1, 1, 2, 1, 1, 0, nullptr, params, nullptr), "cuLaunchKernel");
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        std::uint32_t output[2] = {};
        check(cudaMemcpy(output, pointer, sizeof(output), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(pointer), "cudaFree");
        check(cudaFree(scratch), "cudaFree");
        check(cuModuleUnload(module), "cuModuleUnload");
        if (output[0] != 8 || output[1] != 10) {
            std::cerr << "host result mismatch\n";
            return 1;
        }
        std::cout << "host_ok\n";
        return 0;
    } catch (int) {
        return 1;
    }
}
