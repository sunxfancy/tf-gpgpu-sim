// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "config.hpp"
#include "trace.hpp"
#include <string>
#include <vector>

// Execute a host launch script and return one warp trace per kernel launch.
// The script allocates and frees device memory, copies bytes, fills memory,
// launches PTX, and checks values read back from device memory.
std::vector<std::vector<WarpTrace>> execute_launch(const std::string& path, const SimConfig& config = {});
