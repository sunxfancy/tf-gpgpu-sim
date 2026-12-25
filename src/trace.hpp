// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct Instruction {
    char kind = 'A';
    bool grouped = false;
    unsigned line = 0;
    std::uint64_t pc = 0;
    std::uint32_t mask = 0;
    std::string opcode;
    std::vector<unsigned> dest;
    std::vector<unsigned> src;
    unsigned width = 0;
    unsigned barrier = 0;
    std::vector<std::uint64_t> addresses;
};

struct WarpTrace {
    unsigned block_x = 0, block_y = 0, block_z = 0;
    unsigned warp = 0;
    std::vector<Instruction> insts;
};

// 读取 .trace 或 .traceg，返回按文件顺序排列的 warp 及其逐指令字段。
// 失败时抛出 std::runtime_error。
std::vector<WarpTrace> load_trace(const std::string& path);

// 每个 warp 的指令类别串，只包含字符 'A' 或 'M'。
std::vector<std::string> warp_kinds(const std::vector<WarpTrace>& warps);

// 读取 .trace 或 .traceg，返回按文件顺序排列的 warp 指令串。
// 每个非空结果元素只包含字符 'A' 或 'M'。
// 失败时抛出 std::runtime_error。
std::vector<std::string> load_warps(const std::string& path);
