// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "config.hpp"
#include "trace.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// One module-scope `.global` declaration.
struct PtxGlobal {
    std::string name;
    unsigned align = 1;
    std::size_t bytes = 0;
    unsigned width = 4;
    std::vector<std::uint64_t> init;
};

// One bound texture, kept under the name the kernel uses to fetch it.
struct PtxTexture {
    std::unordered_map<std::uint64_t, std::uint64_t> texels;
    unsigned width = 0;
    unsigned height = 0;
    bool sampler = false;
    unsigned filter = 0;
    unsigned flags = 0;
    unsigned address[3] = {0, 0, 0};
    float border[4] = {};
};

// Device memory that survives across kernel launches.
struct PtxMemory {
    std::unordered_map<std::uint64_t, std::uint8_t> global;
    std::unordered_map<std::string, std::uint64_t> symbol;
    std::uint64_t symbol_next = 0;
    std::unordered_map<std::uint64_t, std::uint64_t> texture;
    std::unordered_map<std::string, PtxTexture> textures;
    unsigned tex_width = 0;
    unsigned tex_height = 0;
    bool texture_bound = false;
    bool tex_sampler = false;
    unsigned tex_filter = 0;
    unsigned tex_flags = 0;
    unsigned tex_address[3] = {0, 0, 0};
    float tex_border[4] = {};
    std::unordered_map<std::uint64_t, std::uint64_t> surface;
    unsigned surf_width = 0;
    unsigned surf_height = 0;
    bool surface_bound = false;
    // Kernel entry addresses and parameter buffers used by a device-side launch.
    std::unordered_map<std::string, std::uint64_t> kernel_address;
    std::uint64_t kernel_next = 0;
    std::uint64_t param_next = 0;
    std::unordered_map<std::uint64_t, std::string> device_entry;
    std::unordered_map<std::uint64_t, unsigned> device_grid_x, device_grid_y, device_grid_z;
    std::unordered_map<std::uint64_t, unsigned> device_block_x, device_block_y, device_block_z;
    std::unordered_map<std::uint64_t, std::size_t> device_shared;
    std::unordered_map<std::uint64_t, std::size_t> device_bytes;
    std::uint64_t device_stream_next = 0;
};

// Optional launch overrides. A missing field keeps the value from the PTX file.
struct PtxLaunch {
    bool set_threads = false;
    bool set_grid = false;
    unsigned threads[3] = {1, 1, 1};
    unsigned grid[3] = {1, 1, 1};
    std::unordered_map<std::string, std::uint64_t> params;
    PtxMemory* memory = nullptr;
    std::string entry;
    std::unordered_map<std::string, std::uint64_t> globals;
    std::unordered_map<std::string, std::vector<std::uint8_t>> constants;
    bool set_dynamic_shared = false;
    std::size_t dynamic_shared = 0;
    // A grid launched from the device keeps the caller's memory and skips the file checks.
    bool device_child = false;
};

// Execute the documented PTX subset and return the dynamic warp trace.
// Supported instructions: mov.u32, mov.u64, mov.f32, cvt.f32.u32, cvt.u32.f32,
// cvta.to.global.u64, ld.param.u32, ld.param.u64, mul.wide.u32, mul.lo.u32,
// add.u64, add.u32, sub.u64, sub.u32, add.f32, sub.f32, mul.f32, div.f32,
// mad.lo.u32, mad.f32, min, max, abs, rem.u32,
// and.b32, or.b32, xor.b32, not.b32, shl.b32, shr.u32, shr.s32, mul.hi.u32,
// neg.s32, neg.f32, selp, setp.ge/gt/lt/le/eq/ne for u32, s32, and f32,
// add.s32, sub.s32, mul.lo.s32, mul.hi.s32, mad.lo.s32, min.s32, max.s32,
// div.s32, div.u32, rem.s32,
// and.pred, or.pred, xor.pred, not.pred, bra, bra.uni,
// 8-bit, 16-bit, 32-bit, and 64-bit loads and stores,
// including signed loads and v2/v4 forms,
// in global, shared, local, and constant memory,
// atom add, exch, cas, min, max, and, or, and xor on global and shared u32 or b32,
// vote.ballot.b32, vote.any.pred, vote.all.pred, shfl.idx.b32, shfl.up.b32,
// shfl.down.b32, shfl.bfly.b32 and the matching shfl.sync forms,
// mov.f64, add.f64, sub.f64, mul.f64, div.f64, cvt.f64.f32, cvt.f32.f64,
// tex.1d.u32, tex.2d.u32, membar.cta, membar.gl, membar.sys,
// call, call.uni, ret, bar.sync, exit.
// A divergent branch runs the lower PC first, then the other path.
// Special registers: %tid, %ntid, %ctaid, %nctaid, %laneid, %warpid, %nwarpid,
// %smid, %nsmid, %clock, %clock64, %clock_hi, %gridid, %envreg, %pm,
// %globaltimer, shared-memory size, cluster registers, WARP_SZ,
// and %lanemask_eq/lt/le/gt/ge.
// Integer conversions: cvt.u64.u32, cvt.s64.s32, cvt.u32.u64, cvt.s32.s64.
std::vector<WarpTrace> run_ptx(const std::string& path, PtxLaunch* launch = nullptr,
                              const SimConfig* config = nullptr);
// Read module-scope `.global` declarations from a PTX file.
std::vector<PtxGlobal> ptx_module_globals(const std::string& path);
