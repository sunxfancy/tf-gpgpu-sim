// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "cache.hpp"
#include "dram.hpp"
#include "graph.hpp"
#include "model.hpp"
#include "ptx.hpp"
#include "shared.hpp"
#include "trace.hpp"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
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

int register_ready(const Instruction& inst, const std::unordered_map<unsigned, int>& board) {
    int ready = 0;
    auto consider = [&](unsigned reg) {
        auto it = board.find(reg);
        if (it != board.end()) ready = std::max(ready, it->second);
    };
    for (unsigned reg : inst.src) consider(reg);
    for (unsigned reg : inst.dest) consider(reg);
    return ready;
}

int memory_latency(const Instruction& inst, const L1Cache& cache, const Dram& dram) {
    if (inst.kind == 'S') return shared_latency(inst);
    if (inst.kind == 'B') return 1;
    return cache.latency(inst, dram);
}

bool same_cta(const WarpTrace& left, const WarpTrace& right) {
    return left.block_x == right.block_x && left.block_y == right.block_y &&
           left.block_z == right.block_z;
}

bool waiting_at_barrier(const WarpTrace& warp, int pc) {
    return static_cast<size_t>(pc) < warp.insts.size() && warp.insts[pc].kind == 'B';
}

bool barrier_released(const std::vector<WarpTrace>& warps, const std::vector<int>& pc, int warp) {
    if (!waiting_at_barrier(warps[warp], pc[warp])) return true;
    unsigned id = warps[warp].insts[pc[warp]].barrier;
    for (size_t other = 0; other < warps.size(); ++other) {
        if (!same_cta(warps[warp], warps[other])) continue;
        if (static_cast<size_t>(pc[other]) >= warps[other].insts.size()) continue;
        if (!waiting_at_barrier(warps[other], pc[other]) ||
            warps[other].insts[pc[other]].barrier != id)
            return false;
    }
    return true;
}

int simulate(const char* path, bool verify, bool dump) {
    const auto warps = std::filesystem::path(path).extension() == ".ptx" ? run_ptx(path) : load_trace(path);
    const auto trace = warp_kinds(warps);
    if (dump) dump_trace(warps);
    size_t total = 0;
    for (const auto& warp : trace) total += warp.size();
    const int n = static_cast<int>(trace.size());
    CycleGraph graph(n);
    std::vector<int> pc(n), ready(n), opcode(n), done(n), mem_latency(n, 3);
    std::vector<std::unordered_map<unsigned, int>> board(n);
    L1Cache cache;
    Dram dram;
    int cycle = 0, free = 0, last_issued = n - 1;
    size_t issued = 0;
    const bool grouped = !warps.empty() && !warps.front().insts.empty() && warps.front().insts.front().grouped;
    while (issued < total) {
        for (int i = 0; i < n; ++i) {
            opcode[i] = 0;
            if (static_cast<size_t>(pc[i]) >= warps[i].insts.size()) continue;
            const auto& inst = warps[i].insts[pc[i]];
            opcode[i] = opcode_from_kind(inst.kind);
            // A warp stays at bar.sync until every unfinished warp in its CTA
            // has reached the same barrier.
            if (!barrier_released(warps, pc, i)) opcode[i] = 0;
            // Grouped traces stall on register dependencies. Plain traces keep
            // the previous rule that a warp waits for its last instruction.
            if (inst.grouped) ready[i] = register_ready(inst, board[i]);
            mem_latency[i] = memory_latency(inst, cache, dram);
        }
        // One SM scheduler issues at most one ready warp per cycle, round-robin.
        // Plain traces keep the earlier rule that every ready warp may issue.
        if (grouped) {
            int chosen = -1;
            for (int step = 1; step <= n; ++step) {
                int i = (last_issued + step) % n;
                if (!opcode[i] || cycle < ready[i]) continue;
                if (opcode[i] == 2 && cycle < free) continue;
                chosen = i;
                break;
            }
            for (int i = 0; i < n; ++i)
                if (i != chosen) opcode[i] = 0;
            if (chosen >= 0) last_issued = chosen;
        }
        auto step = graph.run(cycle, opcode, ready, free, mem_latency);
        if (verify) {
            auto expected = scalar_step(cycle, opcode, ready, free, mem_latency);
            if (step.ready != expected.ready || step.issued != expected.issued ||
                step.memory_free != expected.memory_free)
                throw std::runtime_error("Graph mismatch at cycle " + std::to_string(cycle));
        }
        for (int i = 0; i < n; ++i) {
            if (!step.issued[i]) continue;
            const auto& inst = warps[i].insts[pc[i]];
            int latency = memory_latency(inst, cache, dram);
            done[i] = std::max(done[i], cycle + latency);
            cache.install(inst, dram);
            if (inst.grouped)
                for (unsigned reg : inst.dest) board[i][reg] = cycle + latency;
            pc[i] += 1;
            issued += 1;
        }
        if (warps.empty() || warps.front().insts.empty() || !warps.front().insts.front().grouped)
            ready = step.ready;
        free = step.memory_free;
        ++cycle;
        if (cycle > 10000000) throw std::runtime_error("simulation exceeded cycle limit");
    }
    const auto& finish = (!warps.empty() && !warps.front().insts.empty() &&
                          warps.front().insts.front().grouped) ? done : ready;
    std::cout << "cycles=" << *std::max_element(finish.begin(), finish.end())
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
