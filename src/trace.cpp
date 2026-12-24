// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "trace.hpp"
#include "traceg.hpp"
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

std::vector<std::string> load_warps(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open trace");
    std::vector<std::string> trace;
    if (std::filesystem::path(path).extension() == ".traceg") {
        trace = read_traceg(file);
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
            trace.push_back(line);
        }
    }
    if (trace.empty()) throw std::runtime_error("Empty trace");
    return trace;
}
