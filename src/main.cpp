// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "graph.hpp"
#include "model.hpp"
#include "trace.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void dump_trace(const std::vector<WarpTrace>& warps) {
    size_t total = 0;
    for (const auto& warp : warps) total += warp.insts.size();
    std::cout << "warps=" << warps.size() << " insts=" << total << '\n';
    for (size_t i = 0; i < warps.size(); ++i) {
        const auto& warp = warps[i];
        std::cout << "warp=" << i << " block=" << warp.block_x << ',' << warp.block_y << ','
                  << warp.block_z << " id=" << warp.warp << " order=";
        for (const auto& inst : warp.insts) std::cout << inst.kind;
        std::cout << '\n';
        if (warp.insts.empty() || !warp.insts.front().grouped) continue;
        for (const auto& inst : warp.insts) {
            std::cout << "  pc=" << std::hex << inst.pc << " mask=" << inst.mask << std::dec
                      << " op=" << inst.opcode << " width=" << inst.width << " addr=";
            for (size_t a = 0; a < inst.addresses.size(); ++a) {
                if (a) std::cout << ',';
                std::cout << std::hex << inst.addresses[a] << std::dec;
            }
            std::cout << '\n';
        }
    }
}

int simulate(const char* path, bool verify, bool dump) {
    const auto warps = load_trace(path);
    const auto trace = warp_kinds(warps);
    if (dump) dump_trace(warps);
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
                opcode[i] = opcode_from_kind(trace[i][pc[i]]);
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
    if (argc < 2) {
        std::cerr << "Usage: gpusim TRACE [--verify] [--dump]\n";
        return 2;
    }
    bool verify = false, dump = false;
    for (int i = 2; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--verify") verify = true;
        else if (flag == "--dump") dump = true;
        else {
            std::cerr << "Usage: gpusim TRACE [--verify] [--dump]\n";
            return 2;
        }
    }
    try { return simulate(argv[1], verify, dump); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
