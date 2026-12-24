// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "trace.hpp"
#include <string>
#include <vector>

// Execute the documented PTX subset and return the dynamic warp trace.
// Supported instructions: mov.u32, mov.u64, mov.f32, cvt.f32.u32, cvt.u32.f32,
// cvta.to.global.u64, ld.param.u32, ld.param.u64, mul.wide.u32, mul.lo.u32,
// add.u64, add.u32, sub.u64, sub.u32, add.f32, sub.f32, mul.f32, div.f32,
// and.b32, xor.b32, shl.b32, shr.u32, setp.ge.u32, setp.lt.u32, setp.eq.u32,
// setp.ge.f32, setp.lt.f32, setp.eq.f32, bra, ld.global.u32, ld.global.f32,
// st.global.u32, st.global.f32, ld.shared.u32, st.shared.u32, ld.const.u32,
// ld.const.f32, ld.local.u32, st.local.u32,
// atom add, exch, cas, min, max, and, or, and xor on global and shared u32 or b32,
// vote.ballot.b32, vote.any.pred, vote.all.pred, shfl.idx.b32, shfl.up.b32,
// shfl.down.b32, shfl.bfly.b32 and the matching shfl.sync forms, bar.sync, exit.
// A divergent branch runs the lower PC first, then the other path.
// Special registers: %tid.x, %ntid.x, %ctaid.x, %nctaid.x.
std::vector<WarpTrace> run_ptx(const std::string& path);
