// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "driver.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <iterator>
#include <string>
#include <vector>
#include <zlib.h>
#include <zstd.h>

namespace {
void check(int result, const char* what) {
    if (result != 0) {
        std::cerr << what << " failed\n";
        throw result;
    }
}
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: cuda_host KERNEL.ptx GLOBAL.ptx\n";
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
        CUmodule global_module = nullptr;
        CUfunction bump = nullptr;
        check(cuModuleLoad(&global_module, argv[2]), "cuModuleLoad");
        check(cuModuleGetFunction(&bump, global_module, "bump"), "cuModuleGetFunction");
        CUdeviceptr counter = 0;
        std::size_t counter_bytes = 0;
        check(cuModuleGetGlobal(&counter, &counter_bytes, global_module, "counter"), "cuModuleGetGlobal");
        if (cuModuleGetGlobal(&counter, &counter_bytes, global_module, "missing") != CUDA_ERROR_NOT_FOUND) {
            std::cerr << "missing global lookup mismatch\n";
            return 1;
        }
        std::uint32_t start_value = 4;
        check(cuMemcpyHtoD(counter, &start_value, sizeof(start_value)), "cuMemcpyHtoD");
        check(cuLaunchKernel(bump, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, nullptr), "cuLaunchKernel");
        std::uint32_t bumped = 0;
        check(cuMemcpyDtoH(&bumped, counter, sizeof(bumped)), "cuMemcpyDtoH");
        CUdeviceptr copied = 0;
        check(cuMemAlloc(&copied, 4), "cuMemAlloc");
        check(cuMemcpyDtoD(copied, counter, 4), "cuMemcpyDtoD");
        std::uint32_t copied_value = 0;
        check(cuMemcpyDtoH(&copied_value, copied, sizeof(copied_value)), "cuMemcpyDtoH");
        check(cuMemFree(copied), "cuMemFree");
        check(cuModuleUnload(global_module), "cuModuleUnload");
        if (counter_bytes != 4 || bumped != 7 || copied_value != 7) {
            std::cerr << "module global mismatch\n";
            return 1;
        }
        void** global_fatbin = __cudaRegisterFatBinary(argv[2]);
        static char bump_host;
        static char counter_host;
        __cudaRegisterFunction(global_fatbin, &bump_host, const_cast<char*>("bump"), "bump",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        __cudaRegisterVar(global_fatbin, &counter_host, &counter_host, "counter", 0, 4, 0, 1);
        std::uint32_t symbol_value = 4;
        check(cudaMemcpyToSymbol(&counter_host, &symbol_value, sizeof(symbol_value)), "cudaMemcpyToSymbol");
        void* symbol_address = nullptr;
        check(cudaGetSymbolAddress(&symbol_address, &counter_host), "cudaGetSymbolAddress");
        check(cudaLaunchKernel(&bump_host, dim3(1), dim3(1), nullptr, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t symbol_result = 0;
        check(cudaMemcpyFromSymbol(&symbol_result, &counter_host, sizeof(symbol_result)), "cudaMemcpyFromSymbol");
        __cudaUnregisterFatBinary(global_fatbin);
        if (!symbol_address || symbol_result != 7) {
            std::cerr << "symbol copy mismatch\n";
            return 1;
        }
        void* managed = nullptr;
        check(cudaMallocManaged(&managed, 8), "cudaMallocManaged");
        auto* managed_words = static_cast<std::uint32_t*>(managed);
        managed_words[0] = 5;
        managed_words[1] = 9;
        cudaPointerAttributes managed_attr{};
        check(cudaPointerGetAttributes(&managed_attr, managed), "cudaPointerGetAttributes");
        unsigned memory_type = 0;
        CUdeviceptr managed_device = 0;
        void* managed_host = nullptr;
        check(cuPointerGetAttribute(&memory_type, 2, managed_attr.devicePointer
                                    ? static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(managed_attr.devicePointer))
                                    : 0), "cuPointerGetAttribute");
        check(cuPointerGetAttribute(&managed_device, 3, static_cast<CUdeviceptr>(
                                        reinterpret_cast<std::uintptr_t>(managed_attr.devicePointer))),
              "cuPointerGetAttribute");
        check(cuPointerGetAttribute(&managed_host, 4, managed_device), "cuPointerGetAttribute");
        void** add_fatbin = __cudaRegisterFatBinary(argv[1]);
        static char add_host;
        __cudaRegisterFunction(add_fatbin, &add_host, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        std::uint32_t managed_threads = 2;
        void* managed_params[2] = {&managed_device, &managed_threads};
        check(cudaLaunchKernel(&add_host, dim3(1), dim3(2), managed_params, 0, nullptr), "cudaLaunchKernel");
        __cudaUnregisterFatBinary(add_fatbin);
        cudaPointerAttributes device_attr{};
        check(cudaPointerGetAttributes(&device_attr, managed_attr.devicePointer), "cudaPointerGetAttributes");
        if (managed_attr.type != cudaMemoryTypeManaged || managed_attr.hostPointer != managed ||
            managed_host != managed || memory_type != 2 || managed_words[0] != 6 || managed_words[1] != 10 ||
            device_attr.type != cudaMemoryTypeDevice) {
            std::cerr << "managed memory mismatch\n";
            return 1;
        }
        std::uint32_t uploaded[2] = {11, 13};
        check(cudaMemcpy(managed, uploaded, sizeof(uploaded), cudaMemcpyHostToDevice), "cudaMemcpy");
        if (managed_words[0] != 11 || managed_words[1] != 13) {
            std::cerr << "managed upload mismatch\n";
            return 1;
        }
        managed_words[0] = 1;
        check(cudaMemPrefetchAsync(managed, 8, 0), "cudaMemPrefetchAsync");
        managed_words[0] = 0;
        check(cudaMemPrefetchAsync(managed, 8, cudaCpuDeviceId), "cudaMemPrefetchAsync");
        std::uint32_t downloaded[2] = {};
        check(cudaMemcpy(downloaded, managed, sizeof(downloaded), cudaMemcpyDefault), "cudaMemcpy");
        check(cudaFree(managed), "cudaFree");
        if (downloaded[0] != 1 || downloaded[1] != 13) {
            std::cerr << "managed prefetch mismatch\n";
            return 1;
        }
        CUcontext current_context = nullptr;
        check(cuCtxGetCurrent(&current_context), "cuCtxGetCurrent");
        if (current_context != context) {
            std::cerr << "current context mismatch\n";
            return 1;
        }
        std::ifstream image_file(argv[1]);
        std::string image((std::istreambuf_iterator<char>(image_file)), std::istreambuf_iterator<char>());
        CUmodule image_module = nullptr;
        CUfunction image_function = nullptr;
        check(cuModuleLoadData(&image_module, image.c_str()), "cuModuleLoadData");
        check(cuModuleGetFunction(&image_function, image_module, "addone"), "cuModuleGetFunction");
        int regs = 0;
        int max_threads = 0;
        int shared = -1;
        check(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, image_function), "cuFuncGetAttribute");
        check(cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, image_function), "cuFuncGetAttribute");
        check(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, image_function), "cuFuncGetAttribute");
        void* loaded = nullptr;
        check(cudaMalloc(&loaded, 8), "cudaMalloc");
        std::uint32_t seed[2] = {4, 8};
        check(cudaMemcpy(loaded, seed, sizeof(seed), cudaMemcpyHostToDevice), "cudaMemcpy");
        auto loaded_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(loaded));
        std::uint32_t loaded_count = 2;
        void* loaded_params[2] = {&loaded_address, &loaded_count};
        check(cuLaunchKernel(image_function, 1, 1, 1, 2, 1, 1, 0, nullptr, loaded_params, nullptr), "cuLaunchKernel");
        std::uint32_t loaded_words[2] = {};
        check(cudaMemcpy(loaded_words, loaded, sizeof(loaded_words), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(loaded), "cudaFree");
        check(cuModuleUnload(image_module), "cuModuleUnload");
        void** attr_fatbin = __cudaRegisterFatBinary(argv[1]);
        static char attr_host;
        __cudaRegisterFunction(attr_fatbin, &attr_host, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        cudaFuncAttributes attributes{};
        check(cudaFuncGetAttributes(&attributes, &attr_host), "cudaFuncGetAttributes");
        int active_blocks = 0;
        int min_grid = 0;
        int suggested = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, &attr_host, 32, 0), "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        check(cudaOccupancyMaxPotentialBlockSize(&min_grid, &suggested, &attr_host, 0, 0), "cudaOccupancyMaxPotentialBlockSize");
        __cudaUnregisterFatBinary(attr_fatbin);
        CUcontext primary = nullptr;
        check(cuDevicePrimaryCtxRetain(&primary, 0), "cuDevicePrimaryCtxRetain");
        check(cuCtxPushCurrent(primary), "cuCtxPushCurrent");
        CUcontext popped = nullptr;
        check(cuCtxPopCurrent(&popped), "cuCtxPopCurrent");
        check(cuDevicePrimaryCtxRelease(0), "cuDevicePrimaryCtxRelease");
        if (regs != 11 || max_threads != 1024 || shared != 0 || loaded_words[0] != 5 || loaded_words[1] != 9 ||
            attributes.numRegs != 11 || attributes.maxThreadsPerBlock != 1024 || attributes.sharedSizeBytes != 0 ||
            active_blocks != 1 || min_grid != 2 || suggested != 1024 ||
            popped != primary) {
            std::cerr << "function attribute mismatch\n";
            return 1;
        }
        std::ifstream fat_source(argv[1]);
        std::string fat_ptx((std::istreambuf_iterator<char>(fat_source)), std::istreambuf_iterator<char>());
        std::size_t padded = (fat_ptx.size() + 1 + 7) & ~std::size_t(7);
        std::vector<unsigned char> fatbin_bytes(16 + 80 + padded, 0);
        auto put16 = [&](std::size_t at, std::uint16_t value) {
            fatbin_bytes[at] = static_cast<unsigned char>(value);
            fatbin_bytes[at + 1] = static_cast<unsigned char>(value >> 8);
        };
        auto put32 = [&](std::size_t at, std::uint32_t value) {
            for (int i = 0; i < 4; ++i) fatbin_bytes[at + i] = static_cast<unsigned char>(value >> (8 * i));
        };
        auto put64 = [&](std::size_t at, std::uint64_t value) {
            put32(at, static_cast<std::uint32_t>(value));
            put32(at + 4, static_cast<std::uint32_t>(value >> 32));
        };
        put32(0, 0xBA55ED50u);
        put16(4, 1);
        put16(6, 16);
        put64(8, 80 + padded);
        put16(16, 1);
        put16(18, 0x0101);
        put32(20, 80);
        put64(24, padded);
        put32(36, 64);
        put32(80, 72);
        std::copy(fat_ptx.begin(), fat_ptx.end(), fatbin_bytes.begin() + 96);
        void** packed_fatbin = __cudaRegisterFatBinary(fatbin_bytes.data());
        static char packed_host;
        __cudaRegisterFunction(packed_fatbin, &packed_host, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* packed = nullptr;
        check(cudaMalloc(&packed, 8), "cudaMalloc");
        std::uint32_t packed_seed[2] = {1, 2};
        check(cudaMemcpy(packed, packed_seed, sizeof(packed_seed), cudaMemcpyHostToDevice), "cudaMemcpy");
        std::uint32_t packed_count = 2;
        void* packed_params[2] = {&packed, &packed_count};
        check(cudaLaunchKernel(&packed_host, dim3(1), dim3(2), packed_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t packed_words[2] = {};
        check(cudaMemcpy(packed_words, packed, sizeof(packed_words), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(packed), "cudaFree");
        __cudaUnregisterFatBinary(packed_fatbin);
        if (packed_words[0] != 2 || packed_words[1] != 3) {
            std::cerr << "fatbin launch mismatch\n";
            return 1;
        }
        std::vector<unsigned char> zstd_bytes(16 + 80 + ZSTD_compressBound(fat_ptx.size()), 0);
        std::size_t zstd_size = ZSTD_compress(zstd_bytes.data() + 96, zstd_bytes.size() - 96, fat_ptx.data(), fat_ptx.size(), 1);
        if (ZSTD_isError(zstd_size)) {
            std::cerr << "fatbin compress failed\n";
            return 1;
        }
        zstd_bytes.resize(16 + 80 + zstd_size);
        auto zput16 = [&](std::size_t at, std::uint16_t value) {
            zstd_bytes[at] = static_cast<unsigned char>(value);
            zstd_bytes[at + 1] = static_cast<unsigned char>(value >> 8);
        };
        auto zput32 = [&](std::size_t at, std::uint32_t value) {
            for (int i = 0; i < 4; ++i) zstd_bytes[at + i] = static_cast<unsigned char>(value >> (8 * i));
        };
        auto zput64 = [&](std::size_t at, std::uint64_t value) {
            zput32(at, static_cast<std::uint32_t>(value));
            zput32(at + 4, static_cast<std::uint32_t>(value >> 32));
        };
        zput32(0, 0xBA55ED50u);
        zput16(4, 1);
        zput16(6, 16);
        zput64(8, 80 + zstd_size);
        zput16(16, 1);
        zput16(18, 0x0101);
        zput32(20, 80);
        zput64(24, zstd_size);
        zput32(32, static_cast<std::uint32_t>(zstd_size));
        zput32(36, 64);
        zput64(56, 0x8000u);
        zput64(72, fat_ptx.size());
        zput32(80, 72);
        void** zstd_fatbin = __cudaRegisterFatBinary(zstd_bytes.data());
        static char zstd_host;
        __cudaRegisterFunction(zstd_fatbin, &zstd_host, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* zstd_pointer = nullptr;
        check(cudaMalloc(&zstd_pointer, 8), "cudaMalloc");
        std::uint32_t zstd_seed[2] = {4, 6};
        check(cudaMemcpy(zstd_pointer, zstd_seed, sizeof(zstd_seed), cudaMemcpyHostToDevice), "cudaMemcpy");
        std::uint32_t zstd_count = 2;
        void* zstd_params[2] = {&zstd_pointer, &zstd_count};
        check(cudaLaunchKernel(&zstd_host, dim3(1), dim3(2), zstd_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t zstd_words[2] = {};
        check(cudaMemcpy(zstd_words, zstd_pointer, sizeof(zstd_words), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(zstd_pointer), "cudaFree");
        __cudaUnregisterFatBinary(zstd_fatbin);
        if (zstd_words[0] != 5 || zstd_words[1] != 7) {
            std::cerr << "compressed fatbin launch mismatch\n";
            return 1;
        }
        std::vector<unsigned char> lz4;
        auto write_length = [&](std::size_t length) {
            while (length >= 255) {
                lz4.push_back(255);
                length -= 255;
            }
            lz4.push_back(static_cast<unsigned char>(length));
        };
        std::size_t match_at = std::string::npos;
        std::size_t match_from = 0;
        for (std::size_t i = 4; i + 16 < fat_ptx.size() && match_at == std::string::npos; ++i) {
            for (std::size_t j = 0; j + 4 <= i; ++j) {
                if (fat_ptx.compare(j, 4, fat_ptx, i, 4) == 0 && i - j <= 65535) {
                    match_at = i;
                    match_from = j;
                    break;
                }
            }
        }
        if (match_at == std::string::npos) {
            std::size_t literal = fat_ptx.size();
            lz4.push_back(static_cast<unsigned char>((literal < 15 ? literal : 15) << 4));
            if (literal >= 15) write_length(literal - 15);
            lz4.insert(lz4.end(), fat_ptx.begin(), fat_ptx.end());
        } else {
            std::size_t literal = match_at;
            lz4.push_back(static_cast<unsigned char>((literal < 15 ? literal : 15) << 4));
            if (literal >= 15) write_length(literal - 15);
            lz4.insert(lz4.end(), fat_ptx.begin(), fat_ptx.begin() + static_cast<std::ptrdiff_t>(match_at));
            std::uint16_t distance = static_cast<std::uint16_t>(match_at - match_from);
            lz4.push_back(static_cast<unsigned char>(distance));
            lz4.push_back(static_cast<unsigned char>(distance >> 8));
            std::size_t rest = fat_ptx.size() - (match_at + 4);
            lz4.push_back(static_cast<unsigned char>((rest < 15 ? rest : 15) << 4));
            if (rest >= 15) write_length(rest - 15);
            lz4.insert(lz4.end(), fat_ptx.begin() + static_cast<std::ptrdiff_t>(match_at + 4), fat_ptx.end());
        }
        std::vector<unsigned char> lz4_bytes(16 + 80 + lz4.size(), 0);
        auto lput16 = [&](std::size_t at, std::uint16_t value) {
            lz4_bytes[at] = static_cast<unsigned char>(value);
            lz4_bytes[at + 1] = static_cast<unsigned char>(value >> 8);
        };
        auto lput32 = [&](std::size_t at, std::uint32_t value) {
            for (int i = 0; i < 4; ++i) lz4_bytes[at + i] = static_cast<unsigned char>(value >> (8 * i));
        };
        auto lput64 = [&](std::size_t at, std::uint64_t value) {
            lput32(at, static_cast<std::uint32_t>(value));
            lput32(at + 4, static_cast<std::uint32_t>(value >> 32));
        };
        lput32(0, 0xBA55ED50u);
        lput16(4, 1);
        lput16(6, 16);
        lput64(8, 80 + lz4.size());
        lput16(16, 1);
        lput16(18, 0x0101);
        lput32(20, 80);
        lput64(24, lz4.size());
        lput32(32, static_cast<std::uint32_t>(lz4.size()));
        lput32(36, 64);
        lput64(56, 0x2000u);
        lput64(72, fat_ptx.size());
        lput32(80, 72);
        std::copy(lz4.begin(), lz4.end(), lz4_bytes.begin() + 96);
        void** lz4_fatbin = __cudaRegisterFatBinary(lz4_bytes.data());
        static char lz4_host;
        __cudaRegisterFunction(lz4_fatbin, &lz4_host, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* lz4_pointer = nullptr;
        check(cudaMalloc(&lz4_pointer, 8), "cudaMalloc");
        std::uint32_t lz4_seed[2] = {8, 10};
        check(cudaMemcpy(lz4_pointer, lz4_seed, sizeof(lz4_seed), cudaMemcpyHostToDevice), "cudaMemcpy");
        std::uint32_t lz4_count = 2;
        void* lz4_params[2] = {&lz4_pointer, &lz4_count};
        check(cudaLaunchKernel(&lz4_host, dim3(1), dim3(2), lz4_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t lz4_words[2] = {};
        check(cudaMemcpy(lz4_words, lz4_pointer, sizeof(lz4_words), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(lz4_pointer), "cudaFree");
        __cudaUnregisterFatBinary(lz4_fatbin);
        if (lz4_words[0] != 9 || lz4_words[1] != 11) {
            std::cerr << "lz4 fatbin launch mismatch\n";
            return 1;
        }
        std::vector<unsigned char> zlib_payload(compressBound(static_cast<uLong>(fat_ptx.size())));
        uLongf zlib_size = static_cast<uLongf>(zlib_payload.size());
        if (compress(zlib_payload.data(), &zlib_size, reinterpret_cast<const Bytef*>(fat_ptx.data()),
                     static_cast<uLong>(fat_ptx.size())) != Z_OK) {
            std::cerr << "fatbin zlib compress failed\n";
            return 1;
        }
        zlib_payload.resize(zlib_size);
        std::vector<unsigned char> zlib_bytes(16 + 80 + zlib_payload.size(), 0);
        auto zlip16 = [&](std::size_t at, std::uint16_t value) {
            zlib_bytes[at] = static_cast<unsigned char>(value);
            zlib_bytes[at + 1] = static_cast<unsigned char>(value >> 8);
        };
        auto zlip32 = [&](std::size_t at, std::uint32_t value) {
            for (int i = 0; i < 4; ++i) zlib_bytes[at + i] = static_cast<unsigned char>(value >> (8 * i));
        };
        auto zlip64 = [&](std::size_t at, std::uint64_t value) {
            zlip32(at, static_cast<std::uint32_t>(value));
            zlip32(at + 4, static_cast<std::uint32_t>(value >> 32));
        };
        zlip32(0, 0xBA55ED50u);
        zlip16(4, 1);
        zlip16(6, 16);
        zlip64(8, 80 + zlib_payload.size());
        zlip16(16, 1);
        zlip16(18, 0x0101);
        zlip32(20, 80);
        zlip64(24, zlib_payload.size());
        zlip32(32, static_cast<std::uint32_t>(zlib_payload.size()));
        zlip32(36, 64);
        zlip64(56, 0x1000u);
        zlip64(72, fat_ptx.size());
        zlip32(80, 72);
        std::copy(zlib_payload.begin(), zlib_payload.end(), zlib_bytes.begin() + 96);
        void** zlib_fatbin = __cudaRegisterFatBinary(zlib_bytes.data());
        static char zlib_host;
        __cudaRegisterFunction(zlib_fatbin, &zlib_host, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* zlib_pointer = nullptr;
        check(cudaMalloc(&zlib_pointer, 8), "cudaMalloc");
        std::uint32_t zlib_seed[2] = {12, 14};
        check(cudaMemcpy(zlib_pointer, zlib_seed, sizeof(zlib_seed), cudaMemcpyHostToDevice), "cudaMemcpy");
        std::uint32_t zlib_count = 2;
        void* zlib_params[2] = {&zlib_pointer, &zlib_count};
        check(cudaLaunchKernel(&zlib_host, dim3(1), dim3(2), zlib_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t zlib_words[2] = {};
        check(cudaMemcpy(zlib_words, zlib_pointer, sizeof(zlib_words), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(zlib_pointer), "cudaFree");
        __cudaUnregisterFatBinary(zlib_fatbin);
        if (zlib_words[0] != 13 || zlib_words[1] != 15) {
            std::cerr << "zlib fatbin launch mismatch\n";
            return 1;
        }
        struct FatbinWrapper {
            std::uint32_t magic;
            std::uint32_t version;
            const void* data;
            const void* unused;
        } wrapper{0x466243B1u, 1, fatbin_bytes.data(), nullptr};
        void** wrapped_fatbin = __cudaRegisterFatBinary(&wrapper);
        static char wrapped_host;
        __cudaRegisterFunction(wrapped_fatbin, &wrapped_host, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* wrapped_pointer = nullptr;
        check(cudaMalloc(&wrapped_pointer, 8), "cudaMalloc");
        std::uint32_t wrapped_seed[2] = {16, 18};
        check(cudaMemcpy(wrapped_pointer, wrapped_seed, sizeof(wrapped_seed), cudaMemcpyHostToDevice), "cudaMemcpy");
        std::uint32_t wrapped_count = 2;
        void* wrapped_params[2] = {&wrapped_pointer, &wrapped_count};
        check(cudaLaunchKernel(&wrapped_host, dim3(1), dim3(2), wrapped_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t wrapped_words[2] = {};
        check(cudaMemcpy(wrapped_words, wrapped_pointer, sizeof(wrapped_words), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(wrapped_pointer), "cudaFree");
        __cudaUnregisterFatBinary(wrapped_fatbin);
        if (wrapped_words[0] != 17 || wrapped_words[1] != 19) {
            std::cerr << "fatbin wrapper launch mismatch\n";
            return 1;
        }
        std::vector<unsigned char> cubin_bytes(16 + 64 + 8, 0);
        auto cput16 = [&](std::size_t at, std::uint16_t value) {
            cubin_bytes[at] = static_cast<unsigned char>(value);
            cubin_bytes[at + 1] = static_cast<unsigned char>(value >> 8);
        };
        auto cput32 = [&](std::size_t at, std::uint32_t value) {
            for (int i = 0; i < 4; ++i) cubin_bytes[at + i] = static_cast<unsigned char>(value >> (8 * i));
        };
        auto cput64 = [&](std::size_t at, std::uint64_t value) {
            cput32(at, static_cast<std::uint32_t>(value));
            cput32(at + 4, static_cast<std::uint32_t>(value >> 32));
        };
        cput32(0, 0xBA55ED50u);
        cput16(4, 1);
        cput16(6, 16);
        cput64(8, 64 + 8);
        cput16(16, 2);
        cput32(20, 64);
        cput64(24, 8);
        cubin_bytes.insert(cubin_bytes.end(), zlib_bytes.begin(), zlib_bytes.end());
        void** joined_fatbin = __cudaRegisterFatBinary(cubin_bytes.data());
        static char joined_host;
        __cudaRegisterFunction(joined_fatbin, &joined_host, const_cast<char*>("addone"), "addone",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* joined_pointer = nullptr;
        check(cudaMalloc(&joined_pointer, 8), "cudaMalloc");
        std::uint32_t joined_seed[2] = {20, 22};
        check(cudaMemcpy(joined_pointer, joined_seed, sizeof(joined_seed), cudaMemcpyHostToDevice), "cudaMemcpy");
        std::uint32_t joined_count = 2;
        void* joined_params[2] = {&joined_pointer, &joined_count};
        check(cudaLaunchKernel(&joined_host, dim3(1), dim3(2), joined_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t joined_words[2] = {};
        check(cudaMemcpy(joined_words, joined_pointer, sizeof(joined_words), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(joined_pointer), "cudaFree");
        __cudaUnregisterFatBinary(joined_fatbin);
        if (joined_words[0] != 21 || joined_words[1] != 23) {
            std::cerr << "concatenated fatbin launch mismatch\n";
            return 1;
        }
        int driver_version = 0;
        int runtime_version = 0;
        check(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
        check(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
        if (driver_version != 11020 || runtime_version != 11020) {
            std::cerr << "cuda version mismatch\n";
            return 1;
        }
        const char* error_label = nullptr;
        check(cuGetErrorName(CUDA_ERROR_INVALID_VALUE, &error_label), "cuGetErrorName");
        if (!error_label || std::string(error_label) != "CUDA_ERROR_INVALID_VALUE") {
            std::cerr << "error name mismatch\n";
            return 1;
        }
        CUdevice current_device = -1;
        check(cuCtxGetDevice(&current_device), "cuCtxGetDevice");
        if (current_device != 0) {
            std::cerr << "context device mismatch\n";
            return 1;
        }
        void* pitched = nullptr;
        std::size_t pitch = 0;
        check(cudaMallocPitch(&pitched, &pitch, 6, 2), "cudaMallocPitch");
        if (pitch < 6) {
            std::cerr << "pitch mismatch\n";
            return 1;
        }
        unsigned char tile[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        check(cudaMemcpy2D(pitched, pitch, tile, 6, 6, 2, cudaMemcpyHostToDevice), "cudaMemcpy2D");
        unsigned char tile_back[12] = {};
        check(cudaMemcpy2D(tile_back, 6, pitched, pitch, 6, 2, cudaMemcpyDeviceToHost), "cudaMemcpy2D");
        for (int i = 0; i < 12; ++i) {
            if (tile_back[i] != tile[i]) {
                std::cerr << "pitched copy mismatch\n";
                return 1;
            }
        }
        CUdeviceptr pitched_device = reinterpret_cast<CUdeviceptr>(pitched);
        check(cuMemsetD16(pitched_device, 0x0201, 1), "cuMemsetD16");
        unsigned char first[2] = {};
        check(cuMemcpyDtoH(first, pitched_device, 2), "cuMemcpyDtoH");
        if (first[0] != 1 || first[1] != 2) {
            std::cerr << "memset16 mismatch\n";
            return 1;
        }
        check(cudaFree(pitched), "cudaFree");
        void* mapped_host = nullptr;
        check(cudaMallocHost(&mapped_host, 16), "cudaMallocHost");
        void* mapped_device = nullptr;
        check(cudaHostGetDevicePointer(&mapped_device, mapped_host, 0), "cudaHostGetDevicePointer");
        if (mapped_device != mapped_host) {
            std::cerr << "mapped host pointer mismatch\n";
            return 1;
        }
        check(cudaFreeHost(mapped_host), "cudaFreeHost");
        if (cudaMalloc(nullptr, 8) == cudaSuccess || cudaPeekAtLastError() == cudaSuccess ||
            cudaPeekAtLastError() == cudaSuccess || cudaGetLastError() == cudaSuccess ||
            cudaGetLastError() != cudaSuccess) {
            std::cerr << "last error mismatch\n";
            return 1;
        }
        unsigned flags = 99;
        check(cuCtxGetFlags(&flags), "cuCtxGetFlags");
        int cache = -1;
        check(cuCtxSetCacheConfig(1), "cuCtxSetCacheConfig");
        check(cuCtxGetCacheConfig(&cache), "cuCtxGetCacheConfig");
        if (cache != 1) {
            std::cerr << "cache config mismatch\n";
            return 1;
        }
        std::size_t stack = 0;
        check(cudaDeviceSetLimit(0, 2048), "cudaDeviceSetLimit");
        check(cudaDeviceGetLimit(&stack, 0), "cudaDeviceGetLimit");
        if (stack != 2048) {
            std::cerr << "stack limit mismatch\n";
            return 1;
        }
        char bus[32] = {};
        check(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0), "cudaDeviceGetPCIBusId");
        if (std::string(bus) != "0000:00:00.0") {
            std::cerr << "pci bus mismatch\n";
            return 1;
        }
        int chosen = -1;
        cudaDeviceProp wanted{};
        check(cudaChooseDevice(&chosen, &wanted), "cudaChooseDevice");
        if (chosen != 0) {
            std::cerr << "choose device mismatch\n";
            return 1;
        }
        std::size_t symbol_bytes = 0;
        check(cudaGetSymbolSize(&symbol_bytes, &counter_host), "cudaGetSymbolSize");
        if (symbol_bytes != sizeof(std::uint32_t)) {
            std::cerr << "symbol size mismatch\n";
            return 1;
        }
        void* filled_rows = nullptr;
        check(cudaMalloc(&filled_rows, 8), "cudaMalloc");
        check(cudaMemset2D(filled_rows, 4, 0x5a, 4, 2), "cudaMemset2D");
        unsigned char filled_back[8] = {};
        check(cudaMemcpy(filled_back, filled_rows, sizeof(filled_back), cudaMemcpyDeviceToHost), "cudaMemcpy");
        for (unsigned char byte : filled_back) {
            if (byte != 0x5a) {
                std::cerr << "memset2d mismatch\n";
                return 1;
            }
        }
        check(cudaFree(filled_rows), "cudaFree");
        cudaStream_t queried = nullptr;
        check(cudaStreamCreateWithPriority(&queried, 0, 0), "cudaStreamCreateWithPriority");
        check(cudaStreamQuery(queried), "cudaStreamQuery");
        int priority = 7;
        check(cudaStreamGetPriority(queried, &priority), "cudaStreamGetPriority");
        if (priority != 0) {
            std::cerr << "stream priority mismatch\n";
            return 1;
        }
        check(cudaStreamDestroy(queried), "cudaStreamDestroy");
        check(cudaThreadSynchronize(), "cudaThreadSynchronize");
        std::string tex_path = std::filesystem::path(argv[1]).parent_path().string() + "/texbind.ptx";
        CUmodule tex_module = nullptr;
        CUfunction tex_function = nullptr;
        check(cuModuleLoad(&tex_module, tex_path.c_str()), "cuModuleLoad");
        check(cuModuleGetFunction(&tex_function, tex_module, "texbind"), "cuModuleGetFunction");
        void* tex_out = nullptr;
        check(cudaMalloc(&tex_out, 4), "cudaMalloc");
        void* tex_src = nullptr;
        check(cudaMalloc(&tex_src, 8), "cudaMalloc");
        std::uint32_t tex_words[2] = {11, 13};
        check(cudaMemcpy(tex_src, tex_words, sizeof(tex_words), cudaMemcpyHostToDevice), "cudaMemcpy");
        cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, 0, 0, 0, 0);
        std::size_t tex_offset = 99;
        static char texref;
        check(cudaBindTexture(&tex_offset, &texref, tex_src, &desc, sizeof(tex_words)), "cudaBindTexture");
        if (tex_offset != 0) {
            std::cerr << "texture offset mismatch\n";
            return 1;
        }
        auto tex_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(tex_out));
        void* tex_params[1] = {&tex_address};
        check(cuLaunchKernel(tex_function, 1, 1, 1, 1, 1, 1, 0, nullptr, tex_params, nullptr), "cuLaunchKernel");
        std::uint32_t tex_value = 0;
        check(cudaMemcpy(&tex_value, tex_out, sizeof(tex_value), cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (tex_value != 13) {
            std::cerr << "linear texture mismatch\n";
            return 1;
        }
        cudaArray_t tex_array = nullptr;
        check(cudaMallocArray(&tex_array, &desc, 2, 1), "cudaMallocArray");
        check(cudaMemcpyToArray(tex_array, 0, 0, tex_words, sizeof(tex_words), cudaMemcpyHostToDevice), "cudaMemcpyToArray");
        std::uint32_t array_back[2] = {};
        check(cudaMemcpyFromArray(array_back, tex_array, 0, 0, sizeof(array_back), cudaMemcpyDeviceToHost), "cudaMemcpyFromArray");
        if (array_back[0] != 11 || array_back[1] != 13) {
            std::cerr << "array copy mismatch\n";
            return 1;
        }
        check(cudaBindTextureToArray(&texref, tex_array, &desc), "cudaBindTextureToArray");
        check(cuLaunchKernel(tex_function, 1, 1, 1, 1, 1, 1, 0, nullptr, tex_params, nullptr), "cuLaunchKernel");
        check(cudaMemcpy(&tex_value, tex_out, sizeof(tex_value), cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (tex_value != 13) {
            std::cerr << "array texture mismatch\n";
            return 1;
        }
        check(cudaUnbindTexture(&texref), "cudaUnbindTexture");
        check(cudaFreeArray(tex_array), "cudaFreeArray");
        check(cudaFree(tex_src), "cudaFree");
        check(cudaFree(tex_out), "cudaFree");
        check(cuModuleUnload(tex_module), "cuModuleUnload");
        CUDA_ARRAY_DESCRIPTOR array_desc{};
        array_desc.Width = 2;
        array_desc.Height = 1;
        array_desc.Format = 3;
        array_desc.NumChannels = 1;
        CUarray driver_array = nullptr;
        check(cuArrayCreate(&driver_array, &array_desc), "cuArrayCreate");
        check(cuMemcpyHtoA(driver_array, 0, tex_words, sizeof(tex_words)), "cuMemcpyHtoA");
        CUtexref driver_tex = nullptr;
        check(cuTexRefCreate(&driver_tex), "cuTexRefCreate");
        check(cuTexRefSetArray(driver_tex, driver_array, 0), "cuTexRefSetArray");
        CUmodule tex_module_again = nullptr;
        CUfunction tex_function_again = nullptr;
        check(cuModuleLoad(&tex_module_again, tex_path.c_str()), "cuModuleLoad");
        check(cuModuleGetFunction(&tex_function_again, tex_module_again, "texbind"), "cuModuleGetFunction");
        void* driver_out = nullptr;
        check(cudaMalloc(&driver_out, 4), "cudaMalloc");
        auto driver_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(driver_out));
        void* driver_params[1] = {&driver_address};
        check(cuLaunchKernel(tex_function_again, 1, 1, 1, 1, 1, 1, 0, nullptr, driver_params, nullptr), "cuLaunchKernel");
        check(cudaMemcpy(&tex_value, driver_out, sizeof(tex_value), cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (tex_value != 13) {
            std::cerr << "driver texture mismatch\n";
            return 1;
        }
        std::string surf_path = std::filesystem::path(argv[1]).parent_path().string() + "/surfbind.ptx";
        CUmodule surf_module = nullptr;
        CUfunction surf_function = nullptr;
        CUsurfref surf_ref = nullptr;
        check(cuModuleLoad(&surf_module, surf_path.c_str()), "cuModuleLoad");
        check(cuModuleGetFunction(&surf_function, surf_module, "surfbind"), "cuModuleGetFunction");
        check(cuModuleGetSurfRef(&surf_ref, surf_module, "surf"), "cuModuleGetSurfRef");
        check(cuSurfRefSetArray(surf_ref, driver_array, 0), "cuSurfRefSetArray");
        check(cuLaunchKernel(surf_function, 1, 1, 1, 1, 1, 1, 0, nullptr, driver_params, nullptr), "cuLaunchKernel");
        check(cudaMemcpy(&tex_value, driver_out, sizeof(tex_value), cudaMemcpyDeviceToHost), "cudaMemcpy");
        std::uint32_t surf_back[2] = {};
        check(cuMemcpyAtoH(surf_back, driver_array, 0, sizeof(surf_back)), "cuMemcpyAtoH");
        if (tex_value != 14 || surf_back[1] != 14) {
            std::cerr << "surface bind mismatch\n";
            return 1;
        }
        check(cudaFree(driver_out), "cudaFree");
        check(cuModuleUnload(tex_module_again), "cuModuleUnload");
        check(cuModuleUnload(surf_module), "cuModuleUnload");
        check(cuTexRefDestroy(driver_tex), "cuTexRefDestroy");
        check(cuArrayDestroy(driver_array), "cuArrayDestroy");
        unsigned char host_tile[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        check(cudaHostRegister(host_tile, sizeof(host_tile), 0), "cudaHostRegister");
        void* copy_dst = nullptr;
        check(cudaMalloc(&copy_dst, 8), "cudaMalloc");
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = host_tile;
        copy.srcPitch = 4;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(copy_dst));
        copy.dstPitch = 4;
        copy.WidthInBytes = 4;
        copy.Height = 2;
        check(cuMemcpy2D(&copy), "cuMemcpy2D");
        unsigned char host_back[8] = {};
        CUDA_MEMCPY2D copy_back{};
        copy_back.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy_back.srcDevice = copy.dstDevice;
        copy_back.srcPitch = 4;
        copy_back.dstMemoryType = CU_MEMORYTYPE_HOST;
        copy_back.dstHost = host_back;
        copy_back.dstPitch = 4;
        copy_back.WidthInBytes = 4;
        copy_back.Height = 2;
        check(cuMemcpy2D(&copy_back), "cuMemcpy2D");
        for (int i = 0; i < 8; ++i) {
            if (host_back[i] != host_tile[i]) {
                std::cerr << "memcpy2d mismatch\n";
                return 1;
            }
        }
        check(cudaFree(copy_dst), "cudaFree");
        check(cudaHostUnregister(host_tile), "cudaHostUnregister");
        CUtexref attr_tex = nullptr;
        check(cuTexRefCreate(&attr_tex), "cuTexRefCreate");
        check(cuTexRefSetFilterMode(attr_tex, 1), "cuTexRefSetFilterMode");
        unsigned filter = 0;
        check(cuTexRefGetFilterMode(&filter, attr_tex), "cuTexRefGetFilterMode");
        if (filter != 1) {
            std::cerr << "texture filter mismatch\n";
            return 1;
        }
        check(cuTexRefDestroy(attr_tex), "cuTexRefDestroy");
        cudaStream_t callback_stream = nullptr;
        check(cudaStreamCreate(&callback_stream), "cudaStreamCreate");
        int callback_seen = 0;
        check(cuStreamAddCallback(callback_stream, [](CUstream, CUresult, void* user) {
            *static_cast<int*>(user) = 1;
        }, &callback_seen, 0), "cuStreamAddCallback");
        if (callback_seen != 1) {
            std::cerr << "stream callback mismatch\n";
            return 1;
        }
        check(cudaStreamDestroy(callback_stream), "cudaStreamDestroy");
        CUDA_ARRAY3D_DESCRIPTOR volume{};
        volume.Width = 2;
        volume.Height = 2;
        volume.Depth = 2;
        volume.Format = 3;
        volume.NumChannels = 1;
        CUarray volume_array = nullptr;
        check(cuArray3DCreate(&volume_array, &volume), "cuArray3DCreate");
        std::uint32_t volume_words[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        CUDA_MEMCPY3D volume_copy{};
        volume_copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        volume_copy.srcHost = volume_words;
        volume_copy.srcPitch = 8;
        volume_copy.srcHeight = 2;
        volume_copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        volume_copy.dstArray = volume_array;
        volume_copy.WidthInBytes = 8;
        volume_copy.Height = 2;
        volume_copy.Depth = 2;
        check(cuMemcpy3D(&volume_copy), "cuMemcpy3D");
        std::uint32_t volume_back[8] = {};
        CUDA_MEMCPY3D volume_read = volume_copy;
        volume_read.srcMemoryType = CU_MEMORYTYPE_ARRAY;
        volume_read.srcArray = volume_array;
        volume_read.srcHost = nullptr;
        volume_read.dstMemoryType = CU_MEMORYTYPE_HOST;
        volume_read.dstHost = volume_back;
        volume_read.dstArray = nullptr;
        volume_read.dstPitch = 8;
        volume_read.dstHeight = 2;
        check(cuMemcpy3D(&volume_read), "cuMemcpy3D");
        for (int i = 0; i < 8; ++i) {
            if (volume_back[i] != volume_words[i]) {
                std::cerr << "memcpy3d mismatch\n";
                return 1;
            }
        }
        CUDA_ARRAY3D_DESCRIPTOR volume_desc{};
        check(cuArray3DGetDescriptor(&volume_desc, volume_array), "cuArray3DGetDescriptor");
        if (volume_desc.Width != 2 || volume_desc.Height != 2 || volume_desc.Depth != 2) {
            std::cerr << "array3d descriptor mismatch\n";
            return 1;
        }
        check(cuArrayDestroy(volume_array), "cuArrayDestroy");
        int can_peer = 1;
        check(cuDeviceCanAccessPeer(&can_peer, 0, 0), "cuDeviceCanAccessPeer");
        if (can_peer != 0) {
            std::cerr << "peer access mismatch\n";
            return 1;
        }
        CUdeviceptr rows16 = 0;
        check(cuMemAlloc(&rows16, 16), "cuMemAlloc");
        check(cuMemsetD2D16(rows16, 8, 0x1234, 2, 2), "cuMemsetD2D16");
        std::uint16_t row_words[4] = {};
        check(cuMemcpyDtoH(row_words, rows16, 4), "cuMemcpyDtoH");
        check(cuMemcpyDtoH(row_words + 2, rows16 + 8, 4), "cuMemcpyDtoH");
        if (row_words[0] != 0x1234 || row_words[1] != 0x1234 ||
            row_words[2] != 0x1234 || row_words[3] != 0x1234) {
            std::cerr << "memset d2d16 mismatch\n";
            return 1;
        }
        unsigned memory_kind = 0;
        CUdeviceptr device_again = 0;
        int pointer_attrs[2] = {2, 3};
        void* attribute_data[2] = {&memory_kind, &device_again};
        check(cuPointerGetAttributes(2, pointer_attrs, attribute_data, rows16), "cuPointerGetAttributes");
        if (memory_kind != 2 || device_again != rows16) {
            std::cerr << "pointer attributes mismatch\n";
            return 1;
        }
        check(cuMemFree(rows16), "cuMemFree");
        CUcontext attached = nullptr;
        check(cuCtxAttach(&attached, 0), "cuCtxAttach");
        check(cuCtxDetach(attached), "cuCtxDetach");
        std::size_t tex_align = 1;
        check(cudaGetTextureAlignmentOffset(&tex_align, &texref), "cudaGetTextureAlignmentOffset");
        if (tex_align != 0) {
            std::cerr << "texture alignment mismatch\n";
            return 1;
        }
        CUDA_ARRAY3D_DESCRIPTOR mip_desc{};
        mip_desc.Width = 4;
        mip_desc.Height = 1;
        mip_desc.Depth = 0;
        mip_desc.Format = 3;
        mip_desc.NumChannels = 1;
        CUmipmappedArray mipmap = nullptr;
        check(cuMipmappedArrayCreate(&mipmap, &mip_desc, 3), "cuMipmappedArrayCreate");
        CUarray mip_level = nullptr;
        check(cuMipmappedArrayGetLevel(&mip_level, mipmap, 0), "cuMipmappedArrayGetLevel");
        std::uint32_t mip_words[4] = {11, 13, 17, 19};
        check(cuMemcpyHtoA(mip_level, 0, mip_words, sizeof(mip_words)), "cuMemcpyHtoA");
        CUDA_ARRAY3D_DESCRIPTOR mip_level_desc{};
        check(cuArray3DGetDescriptor(&mip_level_desc, mip_level), "cuArray3DGetDescriptor");
        if (mip_level_desc.Width != 4) {
            std::cerr << "mipmap level mismatch\n";
            return 1;
        }
        CUDA_RESOURCE_DESC tex_resource{};
        tex_resource.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
        tex_resource.res.mipmap.hMipmappedArray = mipmap;
        CUDA_TEXTURE_DESC tex_desc{};
        tex_desc.filterMode = 0;
        tex_desc.maxAnisotropy = 1;
        CUtexObject tex_object = 0;
        check(cuTexObjectCreate(&tex_object, &tex_resource, &tex_desc, nullptr), "cuTexObjectCreate");
        CUDA_RESOURCE_DESC tex_resource_back{};
        check(cuTexObjectGetResourceDesc(&tex_resource_back, tex_object), "cuTexObjectGetResourceDesc");
        if (tex_resource_back.resType != CU_RESOURCE_TYPE_MIPMAPPED_ARRAY ||
            tex_resource_back.res.mipmap.hMipmappedArray != mipmap) {
            std::cerr << "texture object resource mismatch\n";
            return 1;
        }
        CUmodule mip_module = nullptr;
        CUfunction mip_function = nullptr;
        check(cuModuleLoad(&mip_module, tex_path.c_str()), "cuModuleLoad");
        check(cuModuleGetFunction(&mip_function, mip_module, "texbind"), "cuModuleGetFunction");
        void* mip_out = nullptr;
        check(cudaMalloc(&mip_out, 4), "cudaMalloc");
        auto mip_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(mip_out));
        void* mip_params[1] = {&mip_address};
        check(cuLaunchKernel(mip_function, 1, 1, 1, 1, 1, 1, 0, nullptr, mip_params, nullptr), "cuLaunchKernel");
        std::uint32_t mip_value = 0;
        check(cudaMemcpy(&mip_value, mip_out, sizeof(mip_value), cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (mip_value != 13) {
            std::cerr << "mipmap texture mismatch\n";
            return 1;
        }
        check(cudaFree(mip_out), "cudaFree");
        check(cuModuleUnload(mip_module), "cuModuleUnload");
        check(cuTexObjectDestroy(tex_object), "cuTexObjectDestroy");
        check(cuMipmappedArrayDestroy(mipmap), "cuMipmappedArrayDestroy");
        CUtexref mip_tex = nullptr;
        check(cuTexRefCreate(&mip_tex), "cuTexRefCreate");
        check(cuTexRefSetMipmapFilterMode(mip_tex, 1), "cuTexRefSetMipmapFilterMode");
        check(cuTexRefSetMipmapLevelBias(mip_tex, 0.5f), "cuTexRefSetMipmapLevelBias");
        check(cuTexRefSetMipmapLevelClamp(mip_tex, 0.f, 2.f), "cuTexRefSetMipmapLevelClamp");
        check(cuTexRefSetMaxAnisotropy(mip_tex, 4), "cuTexRefSetMaxAnisotropy");
        float border[4] = {0.25f, 0.5f, 0.75f, 1.f};
        check(cuTexRefSetBorderColor(mip_tex, border), "cuTexRefSetBorderColor");
        unsigned mip_filter = 0;
        float mip_bias = 0;
        float mip_min = 0;
        float mip_max = 0;
        int anisotropy = 0;
        float border_back[4] = {};
        check(cuTexRefGetMipmapFilterMode(&mip_filter, mip_tex), "cuTexRefGetMipmapFilterMode");
        check(cuTexRefGetMipmapLevelBias(&mip_bias, mip_tex), "cuTexRefGetMipmapLevelBias");
        check(cuTexRefGetMipmapLevelClamp(&mip_min, &mip_max, mip_tex), "cuTexRefGetMipmapLevelClamp");
        check(cuTexRefGetMaxAnisotropy(&anisotropy, mip_tex), "cuTexRefGetMaxAnisotropy");
        check(cuTexRefGetBorderColor(border_back, mip_tex), "cuTexRefGetBorderColor");
        if (mip_filter != 1 || mip_bias != 0.5f || mip_min != 0.f || mip_max != 2.f ||
            anisotropy != 4 || border_back[0] != 0.25f || border_back[3] != 1.f) {
            std::cerr << "texture mipmap attribute mismatch\n";
            return 1;
        }
        check(cuTexRefDestroy(mip_tex), "cuTexRefDestroy");
        void* mapped_words = nullptr;
        check(cuMemHostAlloc(&mapped_words, 16, 2), "cuMemHostAlloc");
        auto* mapped_values = static_cast<std::uint32_t*>(mapped_words);
        mapped_values[0] = 4;
        mapped_values[1] = 6;
        mapped_values[2] = 8;
        mapped_values[3] = 10;
        CUdeviceptr mapped_address = 0;
        check(cuMemHostGetDevicePointer(&mapped_address, mapped_words, 0), "cuMemHostGetDevicePointer");
        CUmodule add_module = nullptr;
        CUfunction add_function = nullptr;
        check(cuModuleLoad(&add_module, argv[1]), "cuModuleLoad");
        check(cuModuleGetFunction(&add_function, add_module, "addone"), "cuModuleGetFunction");
        std::uint32_t mapped_count = 4;
        void* mapped_params[2] = {&mapped_address, &mapped_count};
        check(cuLaunchKernel(add_function, 1, 1, 1, 4, 1, 1, 0, nullptr, mapped_params, nullptr), "cuLaunchKernel");
        if (mapped_values[0] != 5 || mapped_values[1] != 7 || mapped_values[2] != 9 || mapped_values[3] != 11) {
            std::cerr << "mapped host mismatch\n";
            return 1;
        }
        check(cuFuncSetBlockShape(add_function, 4, 1, 1), "cuFuncSetBlockShape");
        check(cuFuncSetSharedSize(add_function, 0), "cuFuncSetSharedSize");
        check(cuParamSetSize(add_function, 16), "cuParamSetSize");
        check(cuParamSetv(add_function, 0, &mapped_address, 8), "cuParamSetv");
        check(cuParamSeti(add_function, 8, mapped_count), "cuParamSeti");
        check(cuLaunchGrid(add_function, 1, 1), "cuLaunchGrid");
        if (mapped_values[0] != 6 || mapped_values[3] != 12) {
            std::cerr << "classic launch mismatch\n";
            return 1;
        }
        check(cuMemFreeHost(mapped_words), "cuMemFreeHost");
        check(cuModuleUnload(add_module), "cuModuleUnload");
        CUDA_ARRAY_DESCRIPTOR surf_desc{};
        surf_desc.Width = 2;
        surf_desc.Height = 1;
        surf_desc.Format = 3;
        surf_desc.NumChannels = 1;
        CUarray surf_object_array = nullptr;
        check(cuArrayCreate(&surf_object_array, &surf_desc), "cuArrayCreate");
        std::uint32_t surf_words[2] = {11, 13};
        check(cuMemcpyHtoA(surf_object_array, 0, surf_words, sizeof(surf_words)), "cuMemcpyHtoA");
        CUDA_RESOURCE_DESC surf_resource{};
        surf_resource.resType = CU_RESOURCE_TYPE_ARRAY;
        surf_resource.res.array.hArray = surf_object_array;
        CUsurfObject surf_object = 0;
        check(cuSurfObjectCreate(&surf_object, &surf_resource), "cuSurfObjectCreate");
        CUDA_RESOURCE_DESC surf_resource_back{};
        check(cuSurfObjectGetResourceDesc(&surf_resource_back, surf_object), "cuSurfObjectGetResourceDesc");
        if (surf_resource_back.res.array.hArray != surf_object_array) {
            std::cerr << "surface object mismatch\n";
            return 1;
        }
        std::string surf_object_path = std::filesystem::path(argv[1]).parent_path().string() + "/surfbind.ptx";
        CUmodule surf_object_module = nullptr;
        CUfunction surf_object_function = nullptr;
        check(cuModuleLoad(&surf_object_module, surf_object_path.c_str()), "cuModuleLoad");
        check(cuModuleGetFunction(&surf_object_function, surf_object_module, "surfbind"), "cuModuleGetFunction");
        void* surf_object_out = nullptr;
        check(cudaMalloc(&surf_object_out, 4), "cudaMalloc");
        auto surf_object_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(surf_object_out));
        void* surf_object_params[1] = {&surf_object_address};
        check(cuLaunchKernel(surf_object_function, 1, 1, 1, 1, 1, 1, 0, nullptr, surf_object_params, nullptr), "cuLaunchKernel");
        std::uint32_t surf_object_value = 0;
        check(cudaMemcpy(&surf_object_value, surf_object_out, sizeof(surf_object_value), cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (surf_object_value != 14) {
            std::cerr << "surface object launch mismatch\n";
            return 1;
        }
        check(cudaFree(surf_object_out), "cudaFree");
        check(cuModuleUnload(surf_object_module), "cuModuleUnload");
        check(cuSurfObjectDestroy(surf_object), "cuSurfObjectDestroy");
        check(cuArrayDestroy(surf_object_array), "cuArrayDestroy");
        CUdeviceptr stream_word = 0;
        check(cuMemAlloc(&stream_word, 4), "cuMemAlloc");
        check(cuStreamWriteValue32(nullptr, stream_word, 7, 0), "cuStreamWriteValue32");
        check(cuStreamWaitValue32(nullptr, stream_word, 7, 1), "cuStreamWaitValue32");
        std::uint32_t stream_back = 0;
        check(cuMemcpyDtoH(&stream_back, stream_word, 4), "cuMemcpyDtoH");
        if (stream_back != 7) {
            std::cerr << "stream value mismatch\n";
            return 1;
        }
        check(cuMemFree(stream_word), "cuMemFree");
        const char* error_name = nullptr;
        check(cudaGetErrorName(cudaSuccess, &error_name), "cudaGetErrorName");
        if (std::string(error_name) != "cudaSuccess") {
            std::cerr << "error name mismatch\n";
            return 1;
        }
        int least_priority = 1;
        int greatest_priority = 1;
        check(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority), "cudaDeviceGetStreamPriorityRange");
        if (least_priority != 0 || greatest_priority != 0) {
            std::cerr << "stream priority range mismatch\n";
            return 1;
        }
        check(cudaProfilerStart(), "cudaProfilerStart");
        check(cudaProfilerStop(), "cudaProfilerStop");
        std::ifstream add_file(argv[1]);
        std::string add_ptx((std::istreambuf_iterator<char>(add_file)), std::istreambuf_iterator<char>());
        CUlinkState link = nullptr;
        check(cuLinkCreate(0, nullptr, nullptr, &link), "cuLinkCreate");
        check(cuLinkAddData(link, CU_JIT_INPUT_PTX, add_ptx.data(), add_ptx.size(), "addone", 0, nullptr, nullptr),
              "cuLinkAddData");
        void* linked = nullptr;
        std::size_t linked_bytes = 0;
        check(cuLinkComplete(link, &linked, &linked_bytes), "cuLinkComplete");
        CUmodule linked_module = nullptr;
        check(cuModuleLoadData(&linked_module, linked), "cuModuleLoadData");
        CUfunction linked_function = nullptr;
        check(cuModuleGetFunction(&linked_function, linked_module, "addone"), "cuModuleGetFunction");
        int linked_grid = 0;
        int linked_block = 0;
        check(cuOccupancyMaxPotentialBlockSize(&linked_grid, &linked_block, linked_function, 0, 0),
              "cuOccupancyMaxPotentialBlockSize");
        if (linked_grid <= 0 || linked_block <= 0) {
            std::cerr << "occupancy mismatch\n";
            return 1;
        }
        check(cuModuleUnload(linked_module), "cuModuleUnload");
        check(cuLinkDestroy(link), "cuLinkDestroy");
        void** fat = __cudaRegisterFatBinary(const_cast<char*>(add_ptx.c_str()));
        static char host_fun;
        __cudaRegisterFunction(fat, &host_fun, nullptr, const_cast<char*>("addone"), 0, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* launch_out = nullptr;
        check(cudaMalloc(&launch_out, 8), "cudaMalloc");
        std::uint32_t launch_words[2] = {7, 9};
        check(cudaMemcpy(launch_out, launch_words, sizeof(launch_words), cudaMemcpyHostToDevice), "cudaMemcpy");
        auto launch_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(launch_out));
        std::uint32_t launch_count = 2;
        check(cudaConfigureCall(dim3(1), dim3(2), 0, nullptr), "cudaConfigureCall");
        check(cudaSetupArgument(&launch_address, sizeof(launch_address), 0), "cudaSetupArgument");
        check(cudaSetupArgument(&launch_count, sizeof(launch_count), 8), "cudaSetupArgument");
        check(cudaLaunch(&host_fun), "cudaLaunch");
        check(cudaMemcpy(launch_words, launch_out, sizeof(launch_words), cudaMemcpyDeviceToHost), "cudaMemcpy");
        if (launch_words[0] != 8 || launch_words[1] != 10) {
            std::cerr << "runtime launch mismatch\n";
            return 1;
        }
        check(cudaFree(launch_out), "cudaFree");
        __cudaUnregisterFatBinary(fat);
        CUDA_ARRAY_DESCRIPTOR copy_desc{};
        copy_desc.Width = 2;
        copy_desc.Height = 1;
        copy_desc.Format = 3;
        copy_desc.NumChannels = 1;
        CUarray copy_array = nullptr;
        CUarray copy_array_again = nullptr;
        check(cuArrayCreate(&copy_array, &copy_desc), "cuArrayCreate");
        check(cuArrayCreate(&copy_array_again, &copy_desc), "cuArrayCreate");
        std::uint32_t copy_words[2] = {21, 23};
        CUdeviceptr copy_device = 0;
        check(cuMemAlloc(&copy_device, 8), "cuMemAlloc");
        check(cuMemcpyHtoD(copy_device, copy_words, sizeof(copy_words)), "cuMemcpyHtoD");
        check(cuMemcpyDtoA(copy_array, 0, copy_device, sizeof(copy_words)), "cuMemcpyDtoA");
        check(cuMemcpyAtoA(copy_array_again, 0, copy_array, 0, sizeof(copy_words)), "cuMemcpyAtoA");
        std::uint32_t array_words[2] = {};
        check(cuMemcpyAtoD(copy_device, copy_array_again, 0, sizeof(array_words)), "cuMemcpyAtoD");
        check(cuMemcpyDtoH(array_words, copy_device, sizeof(array_words)), "cuMemcpyDtoH");
        if (array_words[0] != 21 || array_words[1] != 23) {
            std::cerr << "array device copy mismatch\n";
            return 1;
        }
        std::uint32_t tile_words[2] = {31, 33};
        check(cudaMemcpy2DToArray(copy_array, 0, 0, tile_words, 8, 8, 1, cudaMemcpyHostToDevice), "cudaMemcpy2DToArray");
        std::uint32_t tile_words_back[2] = {};
        check(cudaMemcpy2DFromArray(tile_words_back, 8, copy_array, 0, 0, 8, 1, cudaMemcpyDeviceToHost), "cudaMemcpy2DFromArray");
        if (tile_words_back[0] != 31 || tile_words_back[1] != 33) {
            std::cerr << "array 2d copy mismatch\n";
            return 1;
        }
        check(cuMemFree(copy_device), "cuMemFree");
        check(cuArrayDestroy(copy_array), "cuArrayDestroy");
        check(cuArrayDestroy(copy_array_again), "cuArrayDestroy");
        CUdeviceptr ipc_device = 0;
        check(cuMemAlloc(&ipc_device, 4), "cuMemAlloc");
        std::uint32_t ipc_word = 41;
        check(cuMemcpyHtoD(ipc_device, &ipc_word, 4), "cuMemcpyHtoD");
        CUipcMemHandle ipc_handle{};
        check(cuIpcGetMemHandle(&ipc_handle, ipc_device), "cuIpcGetMemHandle");
        CUdeviceptr ipc_opened = 0;
        check(cuIpcOpenMemHandle(&ipc_opened, ipc_handle, 1), "cuIpcOpenMemHandle");
        std::uint32_t ipc_back = 0;
        check(cuMemcpyDtoH(&ipc_back, ipc_opened, 4), "cuMemcpyDtoH");
        if (ipc_opened != ipc_device || ipc_back != 41) {
            std::cerr << "ipc handle mismatch\n";
            return 1;
        }
        check(cuIpcCloseMemHandle(ipc_opened), "cuIpcCloseMemHandle");
        check(cuMemFree(ipc_device), "cuMemFree");
        CUdeviceptr managed_range = 0;
        check(cuMemAllocManaged(&managed_range, 8, 0), "cuMemAllocManaged");
        check(cuMemAdvise(managed_range, 8, 1, 0), "cuMemAdvise");
        check(cuMemPrefetchAsync(managed_range, 8, 0, nullptr), "cuMemPrefetchAsync");
        int read_mostly = 0;
        int last_prefetch = -2;
        check(cuMemRangeGetAttribute(&read_mostly, 4, CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, managed_range, 8),
              "cuMemRangeGetAttribute");
        check(cuMemRangeGetAttribute(&last_prefetch, 4, CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION, managed_range, 8),
              "cuMemRangeGetAttribute");
        if (read_mostly != 1 || last_prefetch != 0) {
            std::cerr << "managed range mismatch\n";
            return 1;
        }
        check(cuMemFree(managed_range), "cuMemFree");
        CUdeviceptr batch_word = 0;
        check(cuMemAlloc(&batch_word, 4), "cuMemAlloc");
        CUstreamBatchMemOpParams batch[2]{};
        batch[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        batch[0].writeValue.address = batch_word;
        batch[0].writeValue.value = 19;
        batch[1].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
        batch[1].waitValue.address = batch_word;
        batch[1].waitValue.value = 19;
        batch[1].waitValue.flags = 1;
        check(cuStreamBatchMemOp(nullptr, 2, batch, 0), "cuStreamBatchMemOp");
        std::uint32_t batch_back = 0;
        check(cuMemcpyDtoH(&batch_back, batch_word, 4), "cuMemcpyDtoH");
        if (batch_back != 19) {
            std::cerr << "batch stream op mismatch\n";
            return 1;
        }
        check(cuMemFree(batch_word), "cuMemFree");
        CUdevprop legacy_props{};
        check(cuDeviceGetProperties(&legacy_props, 0), "cuDeviceGetProperties");
        if (legacy_props.maxThreadsPerBlock != 1024 || legacy_props.SIMDWidth != 32 ||
            legacy_props.sharedMemPerBlock != 48 * 1024) {
            std::cerr << "device properties mismatch\n";
            return 1;
        }
        CUgraphicsResource graphics_resource = nullptr;
        check(cuGraphicsGLRegisterBuffer(&graphics_resource, 7, 0), "cuGraphicsGLRegisterBuffer");
        check(cuGraphicsMapResources(1, &graphics_resource, nullptr), "cuGraphicsMapResources");
        CUdeviceptr graphics_pointer = 0;
        std::size_t graphics_bytes = 0;
        check(cuGraphicsResourceGetMappedPointer(&graphics_pointer, &graphics_bytes, graphics_resource),
              "cuGraphicsResourceGetMappedPointer");
        std::uint32_t graphics_word = 29;
        check(cuMemcpyHtoD(graphics_pointer, &graphics_word, 4), "cuMemcpyHtoD");
        std::uint32_t graphics_back = 0;
        check(cuMemcpyDtoH(&graphics_back, graphics_pointer, 4), "cuMemcpyDtoH");
        if (graphics_bytes != 4096 || graphics_back != 29) {
            std::cerr << "graphics mapping mismatch\n";
            return 1;
        }
        check(cuGraphicsUnmapResources(1, &graphics_resource, nullptr), "cuGraphicsUnmapResources");
        check(cuGraphicsUnregisterResource(graphics_resource), "cuGraphicsUnregisterResource");
        check(cudaGLRegisterBufferObject(3), "cudaGLRegisterBufferObject");
        void* gl_pointer = nullptr;
        check(cudaGLMapBufferObject(&gl_pointer, 3), "cudaGLMapBufferObject");
        check(cudaGLUnmapBufferObject(3), "cudaGLUnmapBufferObject");
        check(cudaGLUnregisterBufferObject(3), "cudaGLUnregisterBufferObject");
        check(cuProfilerStart(), "cuProfilerStart");
        check(cuProfilerStop(), "cuProfilerStop");
        const void* export_table = nullptr;
        CUuuid export_id{};
        check(cuGetExportTable(&export_table, &export_id), "cuGetExportTable");
        check(cudaGetExportTable(&export_table, &export_id), "cudaGetExportTable");
        if (!export_table) {
            std::cerr << "export table mismatch\n";
            return 1;
        }
        int valid_devices[1] = {0};
        check(cudaSetValidDevices(valid_devices, 1), "cudaSetValidDevices");
        check(cuProfilerInitialize("config", "output", 0), "cuProfilerInitialize");
        int flagged_grid = 0;
        int flagged_block = 0;
        check(cudaOccupancyMaxPotentialBlockSizeWithFlags(&flagged_grid, &flagged_block, &attr_host, 0, 0, 0),
              "cudaOccupancyMaxPotentialBlockSizeWithFlags");
        if (flagged_block <= 0) {
            std::cerr << "occupancy flags mismatch\n";
            return 1;
        }
        CUdeviceptr alias_word = 0;
        check(cuMemAlloc(&alias_word, 4), "cuMemAlloc");
        std::uint32_t alias_value = 31;
        check(cuMemcpyHtoD_v2(alias_word, &alias_value, 4), "cuMemcpyHtoD_v2");
        check(cuMemsetD32_v2(alias_word, 31, 1), "cuMemsetD32_v2");
        std::uint32_t alias_back = 0;
        check(cuMemcpyDtoH_v2(&alias_back, alias_word, 4), "cuMemcpyDtoH_v2");
        std::uint32_t alias_async = 37;
        check(cuMemcpyHtoDAsync_v2(alias_word, &alias_async, 4, nullptr), "cuMemcpyHtoDAsync_v2");
        check(cuStreamSynchronize_ptsz(nullptr), "cuStreamSynchronize_ptsz");
        std::uint32_t alias_async_back = 0;
        check(cuMemcpyDtoH_v2_ptds(&alias_async_back, alias_word, 4), "cuMemcpyDtoH_v2_ptds");
        if (alias_async_back != 37) {
            std::cerr << "driver alias mismatch\n";
            return 1;
        }
        if (__cudaSynchronizeThreads(nullptr, nullptr) != 0) {
            std::cerr << "cuda synchronize threads mismatch\n";
            return 1;
        }
        CUdeviceptr peer_src = 0;
        CUdeviceptr peer_dst = 0;
        check(cuMemAlloc(&peer_src, 4), "cuMemAlloc");
        check(cuMemAlloc(&peer_dst, 4), "cuMemAlloc");
        std::uint32_t peer_value = 41;
        check(cuMemcpyHtoD(peer_src, &peer_value, 4), "cuMemcpyHtoD");
        CUDA_MEMCPY3D_PEER peer{};
        peer.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        peer.srcDevice = peer_src;
        peer.srcPitch = 4;
        peer.srcHeight = 1;
        peer.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        peer.dstDevice = peer_dst;
        peer.dstPitch = 4;
        peer.dstHeight = 1;
        peer.WidthInBytes = 4;
        peer.Height = 1;
        peer.Depth = 1;
        check(cuMemcpy3DPeer(&peer), "cuMemcpy3DPeer");
        std::uint32_t peer_back = 0;
        check(cuMemcpyDtoH(&peer_back, peer_dst, 4), "cuMemcpyDtoH");
        if (peer_back != 41) {
            std::cerr << "peer copy mismatch\n";
            return 1;
        }
        check(cuMemFree(peer_src), "cuMemFree");
        check(cuMemFree(peer_dst), "cuMemFree");
        if (alias_back != 31) {
            std::cerr << "memcpy v2 mismatch\n";
            return 1;
        }
        check(cuMemFree(alias_word), "cuMemFree");
        {
        const char* regtex_ptx =
            ".version 6.4\n.target sm_50\n.address_size 64\n"
            ".visible .entry regtex(.param .u64 out)\n{\n"
            ".reg .f32 %f<3>;\n.reg .u64 %rd<2>;\n"
            "ld.param.u64 %rd1, [out];\n"
            "mov.f32 %f1, 0f3F000000;\n"
            "tex.1d.v4.f32.f32 {%f2, _, _, _}, regtex, {%f1};\n"
            "st.global.f32 [%rd1], %f2;\n"
            "exit;\n}\n";
        void** reg_fatbin = __cudaRegisterFatBinary(const_cast<char*>(regtex_ptx));
        __cudaRegisterFatBinaryEnd(reg_fatbin);
        static char regtex_host;
        static char regtex_ref;
        __cudaRegisterFunction(reg_fatbin, &regtex_host, const_cast<char*>("regtex"), "regtex",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        __cudaRegisterTexture(reg_fatbin, &regtex_ref, nullptr, "regtex", 1, 1, 0);
        __cudaRegisterShared(reg_fatbin, nullptr);
        __cudaRegisterSharedVar(reg_fatbin, nullptr, 0, 0, 0);
        void* tex_words = nullptr;
        void* tex_out = nullptr;
        check(cudaMalloc(&tex_words, 8), "cudaMalloc");
        check(cudaMalloc(&tex_out, 4), "cudaMalloc");
        std::uint32_t tex_input[2] = {11, 13};
        check(cudaMemcpy(tex_words, tex_input, sizeof(tex_input), cudaMemcpyHostToDevice), "cudaMemcpy");
        cudaChannelFormatDesc tex_channel = cudaCreateChannelDesc(32, 0, 0, 0, 0);
        std::size_t tex_offset = 1;
        check(cudaBindTexture(&tex_offset, &regtex_ref, tex_words, &tex_channel, 8), "cudaBindTexture");
        auto tex_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(tex_out));
        void* tex_params[1] = {&tex_address};
        dim3 pushed_grid;
        dim3 pushed_block;
        std::size_t pushed_shared = 99;
        cudaStream_t pushed_stream = reinterpret_cast<cudaStream_t>(1);
        if (__cudaPushCallConfiguration(dim3(1), dim3(1), 0, nullptr) != 0) {
            std::cerr << "push configuration failed\n";
            return 1;
        }
        check(__cudaPopCallConfiguration(&pushed_grid, &pushed_block, &pushed_shared, &pushed_stream),
              "__cudaPopCallConfiguration");
        if (pushed_grid.x != 1 || pushed_block.x != 1 || pushed_shared != 0 || pushed_stream != nullptr) {
            std::cerr << "popped configuration mismatch\n";
            return 1;
        }
        check(cudaLaunchKernel(&regtex_host, pushed_grid, pushed_block, tex_params, pushed_shared, pushed_stream),
              "cudaLaunchKernel");
        float registered_tex = 0;
        check(cudaMemcpy(&registered_tex, tex_out, sizeof(registered_tex), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaUnbindTexture(&regtex_ref), "cudaUnbindTexture");
        int flagged_blocks = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&flagged_blocks, &regtex_host, 32, 0, 0),
              "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
        int peer_access = -1;
        check(cudaDeviceCanAccessPeer(&peer_access, 0, 0), "cudaDeviceCanAccessPeer");
        check(cudaFree(tex_words), "cudaFree");
        check(cudaFree(tex_out), "cudaFree");
        __cudaUnregisterFatBinary(reg_fatbin);
        if (tex_offset != 0 || registered_tex != 13.0f || flagged_blocks != 1 || peer_access != 0) {
            std::cerr << "registered texture mismatch\n";
            return 1;
        }
        }
        {
        const char* twotex_ptx =
            ".version 6.4\n.target sm_50\n.address_size 64\n"
            ".visible .entry twotex(.param .u64 out)\n{\n"
            ".reg .u32 %r<4>;\n.reg .u64 %rd<3>;\n"
            "ld.param.u64 %rd1, [out];\n"
            "cvta.to.global.u64 %rd2, %rd1;\n"
            "mov.u32 %r1, 0;\n"
            "tex.1d.u32 %r2, texA, %r1;\n"
            "tex.1d.u32 %r3, texB, %r1;\n"
            "st.global.u32 [%rd2], %r2;\n"
            "add.u64 %rd2, %rd2, 4;\n"
            "st.global.u32 [%rd2], %r3;\n"
            "exit;\n}\n";
        void** two_fatbin = __cudaRegisterFatBinary(const_cast<char*>(twotex_ptx));
        static char twotex_host;
        static char tex_a;
        static char tex_b;
        __cudaRegisterFunction(two_fatbin, &twotex_host, const_cast<char*>("twotex"), "twotex",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        __cudaRegisterTexture(two_fatbin, &tex_a, nullptr, "texA", 1, 0, 0);
        __cudaRegisterTexture(two_fatbin, &tex_b, nullptr, "texB", 1, 0, 0);
        void* words_a = nullptr;
        void* words_b = nullptr;
        void* two_out = nullptr;
        check(cudaMalloc(&words_a, 4), "cudaMalloc");
        check(cudaMalloc(&words_b, 4), "cudaMalloc");
        check(cudaMalloc(&two_out, 8), "cudaMalloc");
        std::uint32_t value_a = 11;
        std::uint32_t value_b = 17;
        check(cudaMemcpy(words_a, &value_a, 4, cudaMemcpyHostToDevice), "cudaMemcpy");
        check(cudaMemcpy(words_b, &value_b, 4, cudaMemcpyHostToDevice), "cudaMemcpy");
        cudaChannelFormatDesc two_channel = cudaCreateChannelDesc(32, 0, 0, 0, 0);
        check(cudaBindTexture(nullptr, &tex_a, words_a, &two_channel, 4), "cudaBindTexture");
        check(cudaBindTexture(nullptr, &tex_b, words_b, &two_channel, 4), "cudaBindTexture");
        auto two_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(two_out));
        void* two_params[1] = {&two_address};
        check(cudaLaunchKernel(&twotex_host, dim3(1), dim3(1), two_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t two_values[2] = {};
        check(cudaMemcpy(two_values, two_out, sizeof(two_values), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(words_a), "cudaFree");
        check(cudaFree(words_b), "cudaFree");
        check(cudaFree(two_out), "cudaFree");
        __cudaUnregisterFatBinary(two_fatbin);
        if (two_values[0] != 11 || two_values[1] != 17) {
            std::cerr << "named texture mismatch\n";
            return 1;
        }
        }
        {
        const char* const_ptx =
            ".version 6.4\n.target sm_50\n.address_size 64\n"
            ".const .align 4 .u32 ctab[2];\n"
            ".visible .entry constsym(.param .u64 out)\n{\n"
            ".reg .u32 %r<3>;\n.reg .u64 %rd<3>;\n"
            "ld.param.u64 %rd1, [out];\n"
            "cvta.to.global.u64 %rd2, %rd1;\n"
            "ld.const.u32 %r1, [ctab];\n"
            "ld.const.u32 %r2, [ctab+4];\n"
            "st.global.u32 [%rd2], %r1;\n"
            "add.u64 %rd2, %rd2, 4;\n"
            "st.global.u32 [%rd2], %r2;\n"
            "exit;\n}\n";
        void** const_fatbin = __cudaRegisterFatBinary(const_cast<char*>(const_ptx));
        static char const_host;
        static char const_symbol;
        __cudaRegisterFunction(const_fatbin, &const_host, const_cast<char*>("constsym"), "constsym",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        __cudaRegisterVar(const_fatbin, &const_symbol, &const_symbol, "ctab", 0, 8, 1, 0);
        std::uint32_t written[2] = {5, 9};
        check(cudaMemcpyToSymbol(&const_symbol, written, sizeof(written), 0, cudaMemcpyHostToDevice),
              "cudaMemcpyToSymbol");
        std::uint32_t read_back[2] = {};
        check(cudaMemcpyFromSymbol(read_back, &const_symbol, sizeof(read_back), 0, cudaMemcpyDeviceToHost),
              "cudaMemcpyFromSymbol");
        void* const_out = nullptr;
        check(cudaMalloc(&const_out, 8), "cudaMalloc");
        auto const_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(const_out));
        void* const_params[1] = {&const_address};
        check(cudaLaunchKernel(&const_host, dim3(1), dim3(1), const_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t const_values[2] = {};
        check(cudaMemcpy(const_values, const_out, sizeof(const_values), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(const_out), "cudaFree");
        __cudaUnregisterFatBinary(const_fatbin);
        if (read_back[0] != 5 || read_back[1] != 9 || const_values[0] != 5 || const_values[1] != 9) {
            std::cerr << "constant symbol mismatch\n";
            return 1;
        }
        }
        {
        const char* dyn_ptx =
            ".version 6.4\n.target sm_50\n.address_size 64\n"
            ".extern .shared .align 4 .b8 dyn[];\n"
            ".visible .entry dynhost(.param .u64 out)\n{\n"
            ".reg .u32 %r<3>;\n.reg .u64 %rd<3>;\n"
            "ld.param.u64 %rd1, [out];\n"
            "mov.u64 %rd2, dyn;\n"
            "mov.u32 %r1, %dynamic_smem_size;\n"
            "st.shared.u32 [%rd2], %r1;\n"
            "ld.shared.u32 %r2, [%rd2];\n"
            "st.global.u32 [%rd1], %r2;\n"
            "exit;\n}\n";
        void** dyn_fatbin = __cudaRegisterFatBinary(const_cast<char*>(dyn_ptx));
        static char dyn_host;
        __cudaRegisterFunction(dyn_fatbin, &dyn_host, const_cast<char*>("dynhost"), "dynhost",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* dyn_out = nullptr;
        check(cudaMalloc(&dyn_out, 4), "cudaMalloc");
        auto dyn_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(dyn_out));
        void* dyn_params[1] = {&dyn_address};
        check(cudaLaunchKernel(&dyn_host, dim3(1), dim3(1), dyn_params, 8, nullptr), "cudaLaunchKernel");
        std::uint32_t dyn_value = 0;
        check(cudaMemcpy(&dyn_value, dyn_out, sizeof(dyn_value), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(dyn_out), "cudaFree");
        __cudaUnregisterFatBinary(dyn_fatbin);
        if (dyn_value != 8) {
            std::cerr << "dynamic shared mismatch\n";
            return 1;
        }
        }
        const char* bytes_ptx =
            ".version 6.4\n"
            ".target sm_50\n"
            ".address_size 64\n"
            ".visible .entry parambytes(\n"
            "    .param .align 4 .b8 args[8],\n"
            "    .param .u64 out\n"
            ")\n"
            "{\n"
            "    .reg .u32 %r<3>;\n"
            "    .reg .u64 %rd<2>;\n"
            "    ld.param.v2.u32 {%r1, %r2}, [args];\n"
            "    add.u32 %r1, %r1, %r2;\n"
            "    ld.param.u64 %rd1, [out];\n"
            "    st.global.u32 [%rd1], %r1;\n"
            "    exit;\n"
            "}\n";
        void** bytes_fatbin = __cudaRegisterFatBinary(const_cast<char*>(bytes_ptx));
        static char bytes_host;
        __cudaRegisterFunction(bytes_fatbin, &bytes_host, const_cast<char*>("parambytes"), "parambytes",
                               -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        void* bytes_out = nullptr;
        check(cudaMalloc(&bytes_out, 4), "cudaMalloc");
        auto bytes_address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(bytes_out));
        std::uint32_t bytes_args[2] = {3, 4};
        void* bytes_params[2] = {bytes_args, &bytes_address};
        check(cudaLaunchKernel(&bytes_host, dim3(1), dim3(1), bytes_params, 0, nullptr), "cudaLaunchKernel");
        std::uint32_t bytes_value = 0;
        check(cudaMemcpy(&bytes_value, bytes_out, sizeof(bytes_value), cudaMemcpyDeviceToHost), "cudaMemcpy");
        check(cudaFree(bytes_out), "cudaFree");
        __cudaUnregisterFatBinary(bytes_fatbin);
        if (bytes_value != 7) {
            std::cerr << "parameter bytes mismatch\n";
            return 1;
        }
        check(cudaDeviceReset(), "cudaDeviceReset");
        CUcontext after_reset = reinterpret_cast<CUcontext>(1);
        check(cuCtxGetCurrent(&after_reset), "cuCtxGetCurrent");
        if (after_reset != nullptr) {
            std::cerr << "reset context mismatch\n";
            return 1;
        }
        std::cout << "host_ok\n";
        return 0;
    } catch (int) {
        return 1;
    }
}
