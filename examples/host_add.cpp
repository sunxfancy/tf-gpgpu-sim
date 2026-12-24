// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "driver.hpp"
#include <cstdint>
#include <iostream>

namespace {
void check(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS) {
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
        CUdeviceptr pointer = 0;
        check(cuInit(0), "cuInit");
        int count = 0;
        check(cuDeviceGetCount(&count), "cuDeviceGetCount");
        check(cuDeviceGet(&device, 0), "cuDeviceGet");
        check(cuCtxCreate(&context, 0, device), "cuCtxCreate");
        check(cuMemAlloc(&pointer, 8), "cuMemAlloc");
        std::uint32_t input[2] = {7, 9};
        check(cuMemcpyHtoD(pointer, input, sizeof(input)), "cuMemcpyHtoD");
        check(cuModuleLoad(&module, argv[1]), "cuModuleLoad");
        check(cuModuleGetFunction(&function, module, "addone"), "cuModuleGetFunction");
        std::uint32_t threads = 2;
        void* params[2] = {&pointer, &threads};
        check(cuLaunchKernel(function, 1, 1, 1, 2, 1, 1, 0, nullptr, params, nullptr), "cuLaunchKernel");
        check(cuCtxSynchronize(), "cuCtxSynchronize");
        std::uint32_t output[2] = {};
        check(cuMemcpyDtoH(output, pointer, sizeof(output)), "cuMemcpyDtoH");
        check(cuMemFree(pointer), "cuMemFree");
        check(cuModuleUnload(module), "cuModuleUnload");
        if (output[0] != 8 || output[1] != 10) {
            std::cerr << "host result mismatch\n";
            return 1;
        }
        std::cout << "host_ok\n";
        return 0;
    } catch (CUresult) {
        return 1;
    }
}
