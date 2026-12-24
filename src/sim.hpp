// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "config.hpp"
#include "trace.hpp"
#include <vector>

// Run the cycle model for one kernel's warp traces and return the cycle count.
int simulate_warps(const std::vector<WarpTrace>& warps, bool verify, bool dump, const SimConfig& config);
