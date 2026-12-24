// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "trace.hpp"
#include <string>
#include <vector>

// Execute the documented PTX subset and return the dynamic warp trace.
// Supported instructions: mov.u32, mov.u64, cvta.to.global.u64, ld.param.u32,
// ld.param.u64, mul.wide.u32, mul.lo.u32, add.u64, add.u32, sub.u64, sub.u32,
// and.b32, xor.b32, shl.b32, shr.u32, setp.ge.u32, setp.lt.u32, setp.eq.u32,
// bra, ld.global.u32, st.global.u32, ld.shared.u32, st.shared.u32,
// atom.global.add.u32, atom.shared.add.u32, bar.sync, exit.
// A divergent branch runs the lower PC first, then the other path.
// Special registers: %tid.x, %ntid.x, %ctaid.x, %nctaid.x.
std::vector<WarpTrace> run_ptx(const std::string& path);
