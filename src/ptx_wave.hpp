// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "ptx.hpp"
#include "ptx_support.hpp"
#include <string>
#include <unordered_map>
#include <vector>

// Execute an integer kernel as a masked TensorFlow wave over every thread.
// Divergent warps follow the interpreter order: the lowest live PC runs first.
// Returns false when the kernel needs the general interpreter.
bool run_ptx_wave(const std::vector<std::string>& program,
                  const std::unordered_map<std::string, std::size_t>& labels,
                  std::size_t start_pc,
                  const std::unordered_map<std::string, std::uint64_t>& params,
                  const std::unordered_map<std::string, std::uint64_t>& symbols,
                  ptx::ByteSpace& memory,
                  unsigned ntid_x, unsigned ntid_y, unsigned ntid_z,
                  unsigned grid_x, unsigned grid_y, unsigned grid_z,
                  std::vector<WarpTrace>& warps);
