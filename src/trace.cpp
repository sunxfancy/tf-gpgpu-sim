// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "trace.hpp"
#include "traceg.hpp"
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

std::vector<WarpTrace> load_trace(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open trace");
    std::vector<WarpTrace> warps;
    if (std::filesystem::path(path).extension() == ".tracez") {
        file.close();
        warps = read_tracez(path);
    } else if (std::filesystem::path(path).extension() == ".xz") {
        file.close();
        warps = read_tracexz(path);
    } else if (std::filesystem::path(path).extension() == ".traceg") {
        warps = read_traceg(file);
    } else {
        size_t total = 0;
        for (std::string line; std::getline(file, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line.find_first_not_of("AM") != std::string::npos)
                throw std::runtime_error("Expected A or M on trace line");
            total += line.size();
            if (total > (std::numeric_limits<int>::max()-3)/3)
                throw std::runtime_error("Trace exceeds supported cycle range");
            WarpTrace warp;
            warp.warp = static_cast<unsigned>(warps.size());
            warp.insts.reserve(line.size());
            for (char kind : line) {
                Instruction inst;
                inst.kind = kind;
                warp.insts.push_back(inst);
            }
            warps.push_back(std::move(warp));
        }
    }
    if (warps.empty()) throw std::runtime_error("Empty trace");
    return warps;
}

std::vector<std::string> warp_kinds(const std::vector<WarpTrace>& warps) {
    std::vector<std::string> kinds;
    kinds.reserve(warps.size());
    for (const auto& warp : warps) {
        std::string line;
        line.reserve(warp.insts.size());
        for (const auto& inst : warp.insts) line.push_back(inst.kind);
        kinds.push_back(std::move(line));
    }
    return kinds;
}

std::vector<std::string> load_warps(const std::string& path) {
    return warp_kinds(load_trace(path));
}
