// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "config.hpp"
#include <cstdint>
#include <string>
#include <vector>

enum class CommandKind { MemcpyHtoD, Kernel };

struct TraceCommand {
    CommandKind kind = CommandKind::Kernel;
    std::string path;
    std::uint64_t address = 0;
    std::uint64_t bytes = 0;
};

// Read an Accel-Sim kernelslist. Kernel paths are relative to the list directory.
// MemcpyDtoH lines are ignored, matching the v1.3.0 command-list parser.
std::vector<TraceCommand> read_command_list(const std::string& path);

// Time a host-to-device copy as one DRAM write per touched 128-byte line.
int memcpy_cycles(std::uint64_t address, std::uint64_t bytes, const SimConfig& config);
