// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "command.hpp"
#include "dram.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {
std::string trim(std::string line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    auto first = line.find_first_not_of(" \t");
    if (first == std::string::npos) return {};
    auto last = line.find_last_not_of(" \t");
    return line.substr(first, last - first + 1);
}

std::uint64_t parse_u64(const std::string& text, int base, const char* what) {
    std::size_t index = 0;
    auto value = std::stoull(text, &index, base);
    if (index != text.size()) throw std::runtime_error(std::string("invalid ") + what);
    return value;
}
}

std::vector<TraceCommand> read_command_list(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open command list");
    const auto directory = std::filesystem::path(path).parent_path();
    std::vector<TraceCommand> commands;
    bool kernel = false;
    for (std::string line; std::getline(file, line);) {
        line = trim(line);
        if (line.empty()) continue;
        if (line.rfind("MemcpyDtoH", 0) == 0) continue;
        if (line.rfind("MemcpyHtoD", 0) == 0) {
            std::vector<std::string> parts;
            std::stringstream in(line);
            std::string part;
            while (std::getline(in, part, ',')) parts.push_back(part);
            if (parts.size() != 3 || parts[0] != "MemcpyHtoD")
                throw std::runtime_error("invalid MemcpyHtoD command");
            TraceCommand command;
            command.kind = CommandKind::MemcpyHtoD;
            command.address = parse_u64(parts[1], 16, "MemcpyHtoD address");
            command.bytes = parse_u64(parts[2], 10, "MemcpyHtoD size");
            if (!command.bytes) throw std::runtime_error("MemcpyHtoD size must be positive");
            commands.push_back(command);
        } else if (line.rfind("kernel", 0) == 0) {
            TraceCommand command;
            command.kind = CommandKind::Kernel;
            command.path = (directory / line).string();
            commands.push_back(command);
            kernel = true;
        } else {
            throw std::runtime_error("unknown command-list line");
        }
    }
    if (!kernel) throw std::runtime_error("command list has no kernel");
    return commands;
}

int memcpy_cycles(std::uint64_t address, std::uint64_t bytes, const SimConfig& config) {
    if (!bytes || address + bytes < address) throw std::runtime_error("invalid MemcpyHtoD range");
    Dram dram(config.dram_banks, config.dram_channels);
    const auto first = address / 128;
    const auto last = (address + bytes - 1) / 128;
    int cycle = 0;
    for (auto line = first; line <= last; ++line) {
        dram.begin_cycle(cycle);
        const int latency = dram.latency(line);
        dram.access(line);
        cycle += latency;
    }
    return cycle;
}
