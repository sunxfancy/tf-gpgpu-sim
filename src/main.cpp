// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "graph.hpp"
#include "model.hpp"
#include "trace.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int simulate(const char* path, bool verify) {
    const auto trace = load_warps(path);
    size_t total = 0;
    for (const auto& warp : trace) total += warp.size();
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
        auto step = graph.run(cycle, opcode, ready, free);
        if (verify) {
            auto expected = scalar_step(cycle, opcode, ready, free);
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
    std::cout << "cycles=" << *std::max_element(ready.begin(), ready.end())
              << " issued=" << issued << " warps=" << n << '\n';
    return 0;
}
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--verify")) {
        std::cerr << "Usage: gpusim TRACE [--verify]\n";
        return 2;
    }
    try { return simulate(argv[1], argc == 3); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
