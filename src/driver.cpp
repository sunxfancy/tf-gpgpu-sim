// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "driver.hpp"
#include "ptx.hpp"
#include "sim.hpp"
#include <stdexcept>
#include <unordered_map>

namespace {
PtxMemory memory;
std::unordered_map<std::uint64_t, std::size_t> allocations;
std::uint64_t next_address = 0x10000;
bool initialized = false;

void require_range(std::uint64_t device, std::size_t bytes) {
    for (const auto& item : allocations) {
        if (device >= item.first && device + bytes >= device && device + bytes <= item.first + item.second)
            return;
    }
    throw std::runtime_error("CUDA driver access is outside allocated device memory");
}
}

void gpusimCuInit() {
    initialized = true;
}

std::uint64_t gpusimCuMemAlloc(std::size_t bytes) {
    if (!initialized) throw std::runtime_error("CUDA driver is not initialized");
    if (!bytes) throw std::runtime_error("invalid CUDA allocation");
    auto address = next_address;
    allocations[address] = bytes;
    next_address += (bytes + 255) & ~std::uint64_t(255);
    return address;
}

void gpusimCuMemFree(std::uint64_t device) {
    auto found = allocations.find(device);
    if (found == allocations.end()) throw std::runtime_error("invalid CUDA free");
    for (std::size_t i = 0; i < found->second; ++i) memory.global.erase(device + i);
    allocations.erase(found);
}

void gpusimCuMemcpyHtoD(std::uint64_t device, const void* host, std::size_t bytes) {
    require_range(device, bytes);
    auto* source = static_cast<const std::uint8_t*>(host);
    for (std::size_t i = 0; i < bytes; ++i) memory.global[device + i] = source[i];
}

void gpusimCuMemcpyDtoH(void* host, std::uint64_t device, std::size_t bytes) {
    require_range(device, bytes);
    auto* dest = static_cast<std::uint8_t*>(host);
    for (std::size_t i = 0; i < bytes; ++i) {
        auto found = memory.global.find(device + i);
        if (found == memory.global.end()) throw std::runtime_error("CUDA copy from uninitialized device memory");
        dest[i] = found->second;
    }
}

int gpusimCuLaunch(const char* ptx, const char* entry, unsigned grid, unsigned block,
                   const char* const* names, const std::uint64_t* values, int count, bool verify) {
    if (!initialized) throw std::runtime_error("CUDA driver is not initialized");
    if (!grid || !block || count < 0) throw std::runtime_error("invalid CUDA launch");
    PtxLaunch launch;
    launch.memory = &memory;
    launch.entry = entry;
    launch.set_threads = true;
    launch.set_grid = true;
    launch.threads[0] = block;
    launch.grid[0] = grid;
    for (int i = 0; i < count; ++i) launch.params[names[i]] = values[i];
    auto warps = run_ptx(ptx, &launch);
    int cycles = simulate_warps(warps, verify, false, SimConfig{});
    if (launch.memory) memory.global = std::move(launch.memory->global);
    return cycles;
}
