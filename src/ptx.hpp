// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "trace.hpp"
#include <string>
#include <vector>

// Execute the documented PTX subset and return the dynamic warp trace.
// Supported instructions: mov.u32, mul.wide.u32, add.u64, add.u32,
// ld.global.u32, st.global.u32, exit. %tid.x is the only special register.
std::vector<WarpTrace> run_ptx(const std::string& path);
