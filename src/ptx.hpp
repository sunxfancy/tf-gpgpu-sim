// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "trace.hpp"
#include <string>
#include <vector>

// Execute the documented PTX subset and return the dynamic warp trace.
// Supported instructions: mov.u32, mul.wide.u32, add.u64, add.u32, sub.u64,
// and.b32, xor.b32, setp.ge.u32, setp.lt.u32, setp.eq.u32, bra, ld.global.u32,
// st.global.u32, ld.shared.u32, st.shared.u32, bar.sync, exit.
// A divergent branch runs the lower PC first, then the other path.
// %tid.x is the only special register.
std::vector<WarpTrace> run_ptx(const std::string& path);
