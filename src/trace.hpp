// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <string>
#include <vector>

// 读取 .trace 或 .traceg，返回按文件顺序排列的 warp 指令串。
// 每个非空结果元素只包含字符 'A' 或 'M'。
// 失败时抛出 std::runtime_error。
std::vector<std::string> load_warps(const std::string& path);
