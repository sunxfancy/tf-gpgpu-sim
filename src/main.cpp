// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "graph.hpp"
#include "traceg.hpp"
#include <filesystem>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
Step reference(int cycle, const std::vector<int>& opcode, const std::vector<int>& ready, int free) {
    Step result{std::vector<int>(opcode.size()), ready, free};
    for (size_t i = 0; i < opcode.size(); ++i) {
        if (cycle < ready[i] || opcode[i] == 0) continue;
        int latency = 1;
        if (opcode[i] == 2) {
            if (cycle < result.memory_free) continue;
            latency = 3;
            result.memory_free = cycle + latency;
        }
        result.issued[i] = 1;
        result.ready[i] = cycle + latency;
    }
    return result;
}

int simulate(const char* path, bool verify) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open trace");
    std::vector<std::string> trace;
    size_t total = 0;
    if (std::filesystem::path(path).extension() == ".traceg") {
        trace = read_traceg(file);
        for (const auto& warp : trace) total += warp.size();
    } else for (std::string line; std::getline(file,line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.find_first_not_of("AM") != std::string::npos)
            throw std::runtime_error("Expected A or M on trace line");
        total += line.size();
        if (total > (std::numeric_limits<int>::max()-3)/3)
            throw std::runtime_error("Trace exceeds supported cycle range");
        trace.push_back(line);
    }
    if (trace.empty()) throw std::runtime_error("Empty trace");
    const int n = static_cast<int>(trace.size());
    CycleGraph graph(n);
    std::vector<int> pc(n), ready(n), opcode(n);
    int cycle = 0, free = 0;
    size_t issued = 0;
    while (issued < total) {
        for (int i = 0; i < n; ++i) {
            opcode[i] = 0;
            if (static_cast<size_t>(pc[i]) < trace[i].size())
                opcode[i] = trace[i][pc[i]] == 'A' ? 1 : 2;
        }
        auto step = graph.run(cycle,opcode,ready,free);
        if (verify) {
            auto expected = reference(cycle,opcode,ready,free);
            if (step.ready != expected.ready || step.issued != expected.issued ||
                step.memory_free != expected.memory_free)
                throw std::runtime_error("Graph mismatch at cycle " + std::to_string(cycle));
        }
        for (int i = 0; i < n; ++i) {
            pc[i] += step.issued[i];
            issued += step.issued[i];
        }
        ready = std::move(step.ready);
        free = step.memory_free;
        ++cycle;
    }
    std::cout << "cycles=" << *std::max_element(ready.begin(),ready.end())
              << " issued=" << issued << " warps=" << n << '\n';
    return 0;
}
}
int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--verify")) {
        std::cerr << "Usage: gpusim TRACE [--verify]\n";
        return 2;
    }
    try { return simulate(argv[1],argc == 3); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}


