// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <cstddef>
#include <cstdint>

// CUDA driver subset used by host programs. Device pointers are simulator
// addresses. A launch loads PTX, executes it, and runs the cycle model.
void gpusimCuInit();
std::uint64_t gpusimCuMemAlloc(std::size_t bytes);
void gpusimCuMemFree(std::uint64_t device);
void gpusimCuMemcpyHtoD(std::uint64_t device, const void* host, std::size_t bytes);
void gpusimCuMemcpyDtoH(void* host, std::uint64_t device, std::size_t bytes);
int gpusimCuLaunch(const char* ptx, const char* entry, unsigned grid, unsigned block,
                   const char* const* names, const std::uint64_t* values, int count, bool verify);
